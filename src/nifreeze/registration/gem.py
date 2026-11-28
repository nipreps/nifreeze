# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
r"""
A global, physics-based model of the eddy-current fields of a DWI (nipreps/nifreeze#745).

A field of eddy currents linear in position moves points only along the
phase-encoding direction :math:`u`: :math:`E = I - u s^T`, with three slopes :math:`s`
(see :func:`~nifreeze.registration.utils.split_phase_encoding`). The field comes from
the diffusion gradient, so its slopes follow it. In volume :math:`v`, with the unit
b-vector :math:`g_v` and the b-value :math:`b_v`,

.. math::

    s_v = \left(\frac{b_v}{b_\text{ref}}\right)^p C g_v,

where the tensor :math:`C`, which maps the gradient's direction to the field's
slopes, and the exponent :math:`p` are the same for every volume
(:class:`EddyTensor`). The exponent is 1/2 when the field follows the gradient's
strength at a fixed timing, and 1 when it follows the b-value, as in the phantoms that
TRXScan makes (PennLINC/TRXScan#27). Alternatively, each segment of b-values has its own
tensor, with the exponent held (:class:`SegmentedEddyTensor`). The model can also be
fitted on the volumes of a range of b-values only, and give every volume its field
(``fit_range`` of :class:`GEM`). A stretch that every
volume shares has no parameter to go into, as long as the b-vectors average out; fitted
on images, where volumes weigh a little differently in the metric, a small part of it
still reaches the fields.

The fields are zero at one point, by default the centre of the field of view
(:func:`field_of_view_centre`). Only the tensor and the exponent are estimated: each
volume's slopes follow from them, and so does its shift along phase encoding, the
field's displacement away from that point. The shift is head motion by the convention of
:func:`~nifreeze.registration.utils.split_phase_encoding`; each volume keeps the rest of
the head motion it is given.

Estimating the model is one registration of all the volumes at once, with one set of
parameters, in which each volume moves by its own field. ITK's transforms map a point
without knowing which volume it belongs to, so :class:`GEM` evaluates each volume's
similarity and its derivative itself (:class:`~nifreeze.registration.metrics.ImageMetrics`),
and scipy estimates the parameters. The similarity's value is ITK's, Mattes mutual
information or correlation; its derivative is the value's own, whereas ITK's takes the
moving image's slope by central differences, which misleads the fit near the minimum
(nipreps/nifreeze#790). Each volume is compared where it was acquired (a forward model):
the volume as acquired is the metric's fixed image, read at its voxels, and the target is
read through the inverse of the volume's mapping, the field's inverse and then the head
motion's.

FSL eddy's second-level model (``--slm linear``) is the antecedent: it replaces each
volume's estimated field coefficients by their least-squares fit on
:math:`(b_v / 1000)\, g_v`, which is this model with :math:`p = 1`, fitted to the
estimates of the volumes registered one by one (:meth:`EddyTensor.from_slopes` does the
same, with the exponent free). Here, the model is fitted on the images, compared in the
space each volume was acquired in, as eddy compares them; the zero point is given,
whereas eddy regresses the field's offset on the gradients; and each segment of b-values
may have its own tensor.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import nullcontext
from os import PathLike
from time import perf_counter
from typing import Any
from warnings import warn

import attrs
import numpy as np

from nifreeze.data.dmri.utils import format_phase_encoding
from nifreeze.data.filtering import ClippingValueError, robust_window
from nifreeze.registration.base import AFFINE, CLIPPING, load_config
from nifreeze.registration.itk_backend import (
    METRICS,
    SAMPLINGS,
    _frame,
    _matched,
    _prepare,
    _threads,
    _voxel_image,
)
from nifreeze.registration.metrics import ImageMetrics, NoRangeError
from nifreeze.registration.utils import phase_encoding_vector, split_phase_encoding

# Every volume's metric: their values and derivatives, from their matrices and translations
_Evaluate = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]

SETTINGS_KEYS = {
    "winsorize_lower_quantile",
    "winsorize_upper_quantile",
    "use_histogram_matching",
    "stages",
}
"""The settings GEM reads (see :func:`get_settings`)."""
STAGE_KEYS = {
    "metric",
    "bins",
    "sampling",
    "sampling_percentage",
    "samples",
    "shrink_factor",
}
"""The settings of one of GEM's stages."""
BSPLINE_KERNEL = np.array([1.0, 4.0, 1.0]) / 6.0
"""The cubic B-spline at the voxels: GEM smooths each sample with it along each axis."""
MASK_DILATION = 2
"""How far (voxels) the union of the moved masks is dilated before the points are drawn."""
DEFAULT_EXPONENT = 0.5
"""The exponent of a field that follows the gradient's strength at a fixed timing."""
EXPONENT_BOUNDS = (0.0, 2.0)
"""The range the exponent is estimated in."""
GRADIENT_TOLERANCE = 1e-6
"""How large, per volume, the cost's projected derivative may be at a converged stage, in
the units of the parameters (:math:`C` times the mask's radius, then the exponent)."""
MAX_ITERATIONS = 100
"""How many iterations a stage may run before it is capped, with a warning."""
STAGE_OUTCOMES = ("converged", "stalled", "capped")
"""How a stage can end: its derivative within the tolerance; no lower cost found along
the derivative (its line search failed, or a step lowered nothing); or the cap reached."""
CAPPED_WARN_MSG = (
    "GEM's stage {stage} reached its cap of {cap} iterations ({evaluations} evaluations, "
    "{seconds:.0f} s) with a derivative of {gradient:.2g} per volume (tolerance "
    "{tolerance:.2g}): {message}"
)
"""A stage capped before it converged or stalled warning message."""
TABLE_ERROR_MSG = "The gradient table must be (N, 4): a b-vector, then the b-value."
"""Malformed gradient table error message."""
BVALUE_ERROR_MSG = "Every b-value must be positive: the field of a b=0 volume is not modelled."
"""A b-value that is not positive error message."""
SPAN_ERROR_MSG = "The b-vectors do not span three dimensions, so the matrix C is not determined."
"""B-vectors in a plane error message."""
SLOPES_ERROR_MSG = "The slopes must be (N, 3), one row per volume of the gradient table."
"""Malformed slopes error message."""
MATRIX_ERROR_MSG = "The matrix C must be 3 x 3."
"""Malformed matrix error message."""
B_REF_ERROR_MSG = "The reference b-value must be positive."
"""A reference b-value that is not positive error message."""
ONE_BVALUE_WARN_MSG = (
    "Every volume has the same b-value, so the exponent is not determined: "
    "it is held at {exponent:g}."
)
"""A single b-value warning message."""
EDGES_ERROR_MSG = "The b-values that split the segments must be positive and increasing."
"""Malformed segment edges error message."""
PARTS_ERROR_MSG = (
    "A segmented tensor needs one tensor for each segment: {parts} for {edges} edges."
)
"""A segmented tensor with the wrong number of tensors error message."""
EMPTY_SEGMENT_ERROR_MSG = "No volume has a b-value in segment {segment} of the edges {edges}."
"""A segment without volumes error message."""
EDGES_B_REF_ERROR_MSG = (
    "b_ref applies to one model for all volumes: with edges, each segment's reference "
    "is the geometric mean of its b-values."
)
"""A reference b-value given with segments error message."""
FIT_RANGE_ERROR_MSG = "fit_range must be two b-values, low then high, with 0 <= low < high."
"""Malformed range of b-values error message."""
FIT_RANGE_EDGES_ERROR_MSG = (
    "fit_range fits one model on some of the volumes, and edges one model for each "
    "segment: give one of them."
)
"""A range of b-values given with segments error message."""
EMPTY_RANGE_ERROR_MSG = "No volume added has a b-value in the fit range [{low:g}, {high:g})."
"""A range of b-values without volumes error message."""
NO_PHASE_ENCODING_ERROR_MSG = (
    "The eddy-current field moves points along phase encoding, whose direction is unknown: "
    "give the fit phase_encoding (the dataset's, as BIDS writes it)."
)
"""Unknown phase-encoding direction error message."""
GRID_ERROR_MSG = "Volume {index} is not on the grid and mask of the volumes added before it."
"""A volume on another grid error message."""
NOTHING_ADDED_ERROR_MSG = "No volume was added to the fit."
"""A fit without volumes error message."""
NOT_FITTED_ERROR_MSG = "The tensor is not fitted yet: call fit() first."
"""Mappings before the fit error message."""
TABLE_LENGTH_ERROR_MSG = "The gradient table has {rows} rows, but volume {index} was added."
"""A gradient table without a row for every volume error message."""
NO_RANGE_ERROR_MSG = (
    "Volume {index}'s {image} has one intensity in stage {stage}, at its points, so Mattes "
    "mutual information has no bins."
)
"""A stage image without an intensity range error message."""
UNKNOWN_SETTINGS_ERROR_MSG = "Unknown GEM settings: {keys}"
"""Settings GEM does not read error message."""
NO_STAGES_ERROR_MSG = "GEM's settings need at least one stage"
"""Settings without stages error message."""
UNKNOWN_VALUE_ERROR_MSG = "Unknown GEM {key} {value!r}: expected one of {values}"
"""A setting with a value GEM does not know error message."""
BOTH_SAMPLINGS_ERROR_MSG = "A GEM stage takes sampling_percentage or samples, not both"
"""A stage with both a share and a number of samples error message."""


def get_settings(align_config: Mapping[str, Any] | str | PathLike | None = None) -> dict:
    """
    Read and validate GEM's settings.

    GEM's stages are ITK's metrics, summed over the volumes and minimized by L-BFGS-B:
    each takes a metric, its histogram bins, a sampling and a shrink factor. No stage
    smooths the images (each sample is smoothed once, see :class:`GEM`), and ITK's
    optimizer, with its iterations and step settings, does not run (each stage runs until
    it converges, see :class:`GEM`).

    Parameters
    ----------
    align_config : :obj:`~collections.abc.Mapping` or :obj:`os.pathlike`, optional
        The settings, or a file with a ``gem`` section (default:
        :data:`~nifreeze.registration.base.AFFINE`).

    Returns
    -------
    :obj:`dict`
        A copy of the settings, validated.

    Examples
    --------
    >>> [stage["metric"] for stage in get_settings()["stages"]]
    ['mattes', 'correlation']

    >>> get_settings({"stages": [{"metric": "mattes", "smoothing_sigma": 1.0}]})
    Traceback (most recent call last):
    ValueError: Unknown GEM settings: ['smoothing_sigma']

    >>> from nifreeze.registration.base import RIGID
    >>> get_settings(RIGID)
    Traceback (most recent call last):
    ValueError: .../rigid.yaml has no settings for gem (it has: ants, elastix).

    """
    loaded = load_config(AFFINE if align_config is None else align_config, "gem")
    if not loaded.get("stages"):
        raise ValueError(NO_STAGES_ERROR_MSG)
    unknown = set(loaded) - SETTINGS_KEYS
    for stage in loaded["stages"]:
        unknown |= set(stage) - STAGE_KEYS
    if unknown:
        raise ValueError(UNKNOWN_SETTINGS_ERROR_MSG.format(keys=sorted(unknown)))
    for stage in loaded["stages"]:
        if {"sampling_percentage", "samples"} <= set(stage):
            raise ValueError(BOTH_SAMPLINGS_ERROR_MSG)
        for key, value, values in (
            ("metric", stage.get("metric"), METRICS),
            ("sampling", stage.get("sampling", "none"), SAMPLINGS),
        ):
            if value not in values:
                raise ValueError(
                    UNKNOWN_VALUE_ERROR_MSG.format(key=key, value=value, values=values)
                )
    return loaded


def _bspline_smooth(values: np.ndarray) -> np.ndarray:
    """
    An image convolved with the cubic B-spline along each axis, its edges repeated.

    >>> point = np.zeros((3, 3, 3))
    >>> point[1, 1, 1] = 216.0
    >>> _bspline_smooth(point)[:, 1, 1].tolist()
    [16.0, 64.0, 16.0]

    """
    from scipy.ndimage import correlate1d

    smoothed = np.asarray(values, dtype="float32")
    for axis in range(smoothed.ndim):
        smoothed = correlate1d(smoothed, BSPLINE_KERNEL, axis=axis, mode="nearest")
    return smoothed


def _table(gradients: Any) -> np.ndarray:
    """A gradient table, checked: ``(N, 4)``, with positive b-values."""
    table = np.asarray(gradients, dtype=float)
    if table.ndim != 2 or table.shape[1] != 4:
        raise ValueError(TABLE_ERROR_MSG)
    if np.any(table[:, 3] <= 0):
        raise ValueError(BVALUE_ERROR_MSG)
    return table


def _unit(direction: Any) -> np.ndarray:
    vector = np.asarray(direction, dtype=float)
    return vector / np.linalg.norm(vector)


def _check_span(table: np.ndarray) -> None:
    if np.linalg.matrix_rank(table[:, :3]) < 3:
        raise ValueError(SPAN_ERROR_MSG)


def _held_exponent(table: np.ndarray, exponent: float | None, stacklevel: int) -> float | None:
    """
    The exponent to hold: the one given, or :data:`DEFAULT_EXPONENT` when a single
    b-value leaves it undetermined; :obj:`None` to estimate it.
    """
    if exponent is not None:
        return float(exponent)
    if np.ptp(np.log(table[:, 3])) < 1e-9:
        warn(ONE_BVALUE_WARN_MSG.format(exponent=DEFAULT_EXPONENT), stacklevel=stacklevel)
        return DEFAULT_EXPONENT
    return None


def _from_slopes(slopes: np.ndarray, direction: Any) -> np.ndarray:
    """The fields :math:`E = I - u s^T` of slopes ``(N, 3)``, ``(N, 4, 4)``."""
    fields = np.repeat(np.eye(4)[np.newaxis], len(slopes), axis=0)
    fields[:, :3, :3] -= _unit(direction)[np.newaxis, :, np.newaxis] * slopes[:, np.newaxis]
    return fields


def _zero_at(field: np.ndarray, point: np.ndarray) -> np.ndarray:
    """A field's linear part, with the translation that makes it zero at ``point`` (RAS+)."""
    zeroed = np.array(field, dtype=float)
    zeroed[:3, 3] = (np.eye(3) - zeroed[:3, :3]) @ point
    return zeroed


def _as_edges(value: Any) -> tuple[float, ...]:
    edges = tuple(float(edge) for edge in np.atleast_1d(np.asarray(value, dtype=float)))
    if not edges or edges[0] <= 0 or np.any(np.diff(edges) <= 0):
        raise ValueError(EDGES_ERROR_MSG)
    return edges


def _as_range(value: Any) -> tuple[float, float]:
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1]:
        raise ValueError(FIT_RANGE_ERROR_MSG)
    return float(bounds[0]), float(bounds[1])


def _segment_of(edges: Sequence[float], bvals: Any) -> np.ndarray:
    """The segment of each b-value: ``k`` when it lies in ``[edges[k - 1], edges[k])``."""
    return np.searchsorted(np.asarray(edges, dtype=float), np.asarray(bvals, dtype=float), "right")


def field_of_view_centre(affine: Any, shape: Sequence[int]) -> np.ndarray:
    """
    The centre of a grid's field of view: the middle of its physical extent (RAS+, mm).

    Samples lie at the centres of the voxels, so the extent runs from index -0.5 to
    ``n - 0.5`` along each axis, and its middle is index ``(n - 1) / 2``, whether ``n``
    is odd or even.

    >>> field_of_view_centre(np.diag([2.0, 2.0, 2.0, 1.0]), (4, 5, 6)).tolist()
    [3.0, 4.0, 5.0]

    """
    middle = (np.asarray(shape[:3], dtype=float) - 1) / 2
    return np.asarray(affine, dtype=float)[:3] @ np.r_[middle, 1.0]


def geometric_mean(bvals: Any) -> float:
    """
    The geometric mean of the b-values, the default reference.

    >>> round(geometric_mean([1000.0, 4000.0]), 6)
    2000.0

    """
    return float(np.exp(np.mean(np.log(np.asarray(bvals, dtype=float)))))


def field_slopes(fields: Any, direction: Any) -> np.ndarray:
    """
    The slopes :math:`s` of fields :math:`E = I - u s^T` along ``direction``.

    For a mapping outside that family, they are those of its row along :math:`u`.

    Parameters
    ----------
    fields : :obj:`~numpy.ndarray`
        The fields, ``(N, 4, 4)`` RAS+ matrices (:attr:`~nifreeze.data.dmri.base.DWI.eddy`).
    direction : :obj:`~numpy.ndarray`
        The phase-encoding direction :math:`u` in world coordinates.

    Returns
    -------
    :obj:`~numpy.ndarray`
        The slopes, ``(N, 3)``.

    Examples
    --------
    >>> field = np.eye(4)
    >>> field[1, :3] = [0.02, 0.97, -0.01]
    >>> field_slopes(field[np.newaxis], [0.0, 1.0, 0.0]).round(6).tolist()
    [[-0.02, 0.03, 0.01]]

    """
    fields = np.asarray(fields, dtype=float)
    return np.einsum("i,nij->nj", _unit(direction), np.eye(3) - fields[:, :3, :3])


def _as_matrix(value: Any) -> np.ndarray:
    matrix = np.array(value, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(MATRIX_ERROR_MSG)
    matrix.flags.writeable = False
    return matrix


@attrs.frozen
class EddyTensor:
    r"""
    The eddy-current tensor, which gives every volume its field from its b-vector and
    b-value.

    The tensor :math:`C` maps the unit b-vector to the field's slopes at the reference
    b-value; with the scanner's frame rotated by :math:`R`, it becomes
    :math:`R C R^T`. In volume :math:`v`, the field's slopes are
    :math:`s_v = (b_v / b_\text{ref})^p C g_v`, with :math:`g_v` the b-vector as
    acquired (see :ref:`gem-bvectors`), and the field is :math:`E_v = I - u s_v^T`.

    Examples
    --------
    >>> tensor = EddyTensor(0.02 * np.eye(3), exponent=0.5, b_ref=1000.0)
    >>> gradients = [[1.0, 0.0, 0.0, 1000.0], [0.0, -1.0, 0.0, 4000.0]]
    >>> tensor.slopes(gradients).round(6).tolist()
    [[0.02, 0.0, 0.0], [0.0, -0.04, 0.0]]
    >>> tensor.fields(gradients, [0.0, 1.0, 0.0])[1, :3, :3].round(6).tolist()
    [[1.0, 0.0, 0.0], [0.0, 1.04, 0.0], [0.0, 0.0, 1.0]]

    """

    matrix: np.ndarray = attrs.field(
        converter=_as_matrix, eq=attrs.cmp_using(eq=np.array_equal), hash=False
    )
    """:math:`C`: the slopes of a unit b-vector at the reference b-value."""
    exponent: float = attrs.field(default=DEFAULT_EXPONENT, converter=float)
    """:math:`p`: the slopes scale with the b-value to this power."""
    b_ref: float = attrs.field(default=1000.0, converter=float)
    """The reference b-value :math:`b_\\text{ref}` (s/mm²)."""

    @b_ref.validator
    def _check_b_ref(self, attribute: Any, value: float) -> None:
        if not value > 0:
            raise ValueError(B_REF_ERROR_MSG)

    def scales(self, bvals: Any) -> np.ndarray:
        """How much each b-value scales the slopes: :math:`(b / b_\\text{ref})^p`."""
        return (np.asarray(bvals, dtype=float) / self.b_ref) ** self.exponent

    def rescaled(self, b_ref: float) -> EddyTensor:
        """The same fields, with :math:`C` given at another reference b-value."""
        return EddyTensor(self.matrix * float(self.scales(b_ref)), self.exponent, b_ref)

    def slopes(self, gradients: Any) -> np.ndarray:
        """
        The slopes of each volume's field, ``(N, 3)``.

        Parameters
        ----------
        gradients : :obj:`~numpy.ndarray`
            The gradient table, ``(N, 4)``: a unit b-vector in world RAS+ coordinates, as
            the scanner applied it (eddy currents do not turn with the head), then the
            b-value.

        """
        table = _table(gradients)
        return self.scales(table[:, 3])[:, np.newaxis] * (table[:, :3] @ self.matrix.T)

    def fields(self, gradients: Any, direction: Any) -> np.ndarray:
        """
        Each volume's field :math:`E_v = I - u s_v^T`, ``(N, 4, 4)`` RAS+ matrices.

        This is how :func:`~nifreeze.registration.utils.split_phase_encoding` gives a
        field: without a translation, which belongs to the head motion.
        """
        return _from_slopes(self.slopes(gradients), direction)

    @classmethod
    def from_slopes(
        cls,
        slopes: Any,
        gradients: Any,
        weights: Any = None,
        exponent: float | None = None,
        b_ref: float | None = None,
    ) -> EddyTensor:
        """
        Fit :math:`C` and :math:`p` to each volume's slopes, by least squares.

        For a fixed exponent, :math:`C` is linear least squares; the exponent is the
        one, within :data:`EXPONENT_BOUNDS`, that leaves the least residual. With the
        exponent held at 1, this is FSL eddy's linear second-level model.

        Parameters
        ----------
        slopes : :obj:`~numpy.ndarray`
            The slopes of each volume's field, ``(N, 3)`` (see :func:`field_slopes`).
        gradients : :obj:`~numpy.ndarray`
            The gradient table, ``(N, 4)`` (see :meth:`slopes`).
        weights : :obj:`~numpy.ndarray`, optional
            A weight for each volume.
        exponent : :obj:`float`, optional
            Hold the exponent at this value. With a single b-value, it is held at
            :data:`DEFAULT_EXPONENT`, with a warning.
        b_ref : :obj:`float`, optional
            The reference b-value (default: the b-values' :func:`geometric_mean`).

        Raises
        ------
        ValueError
            If the shapes do not match, a b-value is not positive, or the b-vectors do
            not span three dimensions.

        Examples
        --------
        >>> rng = np.random.default_rng(0)
        >>> b_vectors = rng.normal(size=(30, 3))
        >>> b_vectors /= np.linalg.norm(b_vectors, axis=1, keepdims=True)
        >>> gradients = np.column_stack([b_vectors, np.repeat([1000.0, 2000.0, 3000.0], 10)])
        >>> truth = EddyTensor(rng.normal(scale=0.02, size=(3, 3)), exponent=1.0, b_ref=1000.0)
        >>> found = EddyTensor.from_slopes(truth.slopes(gradients), gradients, b_ref=1000.0)
        >>> round(found.exponent, 6), np.allclose(found.matrix, truth.matrix)
        (1.0, True)

        """
        from scipy.optimize import minimize_scalar

        table = _table(gradients)
        slopes = np.asarray(slopes, dtype=float)
        if slopes.shape != (len(table), 3):
            raise ValueError(SLOPES_ERROR_MSG)
        _check_span(table)
        w = np.ones(len(table)) if weights is None else np.asarray(weights, dtype=float)
        b_ref = geometric_mean(table[:, 3]) if b_ref is None else float(b_ref)
        log_b = np.log(table[:, 3] / b_ref)

        def solve(p: float) -> tuple[np.ndarray, float]:
            scaled = np.exp(p * log_b)[:, np.newaxis] * table[:, :3]
            # C (sum w q q^T) = sum w s q^T, with q the scaled b-vector
            matrix = np.linalg.solve(
                (w[:, None] * scaled).T @ scaled, scaled.T @ (w[:, None] * slopes)
            ).T
            residual = slopes - scaled @ matrix.T
            return matrix, float(np.sum(w * np.sum(residual**2, axis=1)))

        held = _held_exponent(table, exponent, stacklevel=3)
        if held is None:
            found = minimize_scalar(
                lambda p: solve(p)[1],
                bounds=EXPONENT_BOUNDS,
                method="bounded",
                options={"xatol": 1e-12},
            )
            held = float(found.x)
        return cls(solve(held)[0], held, b_ref)


def _as_parts(value: Any) -> tuple[EddyTensor, ...]:
    return tuple(value)


@attrs.frozen
class SegmentedEddyTensor:
    r"""
    Eddy-current tensors, one :math:`C` for each segment of b-values, which give every
    volume its field.

    ``edges`` split the b-values into segments: segment :math:`k` holds the b-values from
    ``edges[k - 1]`` up to, not including, ``edges[k]`` (the first, those below
    ``edges[0]``; the last, those from ``edges[-1]`` on). Each segment has its own
    :class:`EddyTensor`, so the slopes need not follow one power of the b-value: within a
    single shell, its tensor takes up the shell's scale.

    Examples
    --------
    >>> tensor = SegmentedEddyTensor(
    ...     [1500.0],
    ...     [
    ...         EddyTensor(0.02 * np.eye(3), b_ref=1000.0),
    ...         EddyTensor(0.05 * np.eye(3), b_ref=2000.0),
    ...     ],
    ... )
    >>> gradients = [[1.0, 0.0, 0.0, 1000.0], [1.0, 0.0, 0.0, 2000.0]]
    >>> tensor.slopes(gradients).round(6).tolist()
    [[0.02, 0.0, 0.0], [0.05, 0.0, 0.0]]
    >>> tensor.segments([1000.0, 1500.0, 3000.0]).tolist()
    [0, 1, 1]

    """

    edges: tuple[float, ...] = attrs.field(converter=_as_edges)
    """The b-values that split the segments, increasing."""
    parts: tuple[EddyTensor, ...] = attrs.field(converter=_as_parts)
    """The tensor of each segment, one more than ``edges``."""

    @parts.validator
    def _check_parts(self, attribute: Any, value: tuple[EddyTensor, ...]) -> None:
        if len(value) != len(self.edges) + 1:
            raise ValueError(PARTS_ERROR_MSG.format(parts=len(value), edges=len(self.edges)))

    def segments(self, bvals: Any) -> np.ndarray:
        """The segment of each b-value."""
        return _segment_of(self.edges, bvals)

    def slopes(self, gradients: Any) -> np.ndarray:
        """The slopes of each volume's field, ``(N, 3)`` (see :meth:`EddyTensor.slopes`)."""
        table = _table(gradients)
        segments = self.segments(table[:, 3])
        slopes = np.zeros((len(table), 3))
        for k, part in enumerate(self.parts):
            chosen = segments == k
            if np.any(chosen):
                slopes[chosen] = part.slopes(table[chosen])
        return slopes

    def fields(self, gradients: Any, direction: Any) -> np.ndarray:
        """Each volume's field, ``(N, 4, 4)`` RAS+ matrices (see :meth:`EddyTensor.fields`)."""
        return _from_slopes(self.slopes(gradients), direction)


class _Problem:
    r"""
    The cost of a stage and its derivative, as a function of the estimated parameters.

    The parameters are :math:`C` times the mask's radius (so that a unit moves its edge
    about 1 mm), then the exponent. Each volume's mapping is computed in the voxel frame
    of the images (see :func:`~nifreeze.registration.itk_backend._frame`), where phase
    encoding runs along the data axis ``axis``: :math:`W_v = E_v M_v`, with
    :math:`E_v(y) = y - e\, r_v^T (y - z)`, the voxel-frame slopes :math:`r_v` and the
    fields' zero point :math:`z`. The mapping takes a point of the reference to where the
    volume shows it. The metric reads each target through its inverse,
    :math:`W_v^{-1}(x) = A_v x + b_v`, from the points :math:`x` of the sample (the
    forward model): ``evaluate`` gives, for every volume's :math:`A_v` and :math:`b_v`,
    the metric's values and their derivatives with respect to both, :math:`G_v` and
    :math:`g_v` (see :class:`~nifreeze.registration.metrics.ImageMetrics`). With
    :math:`W_v(y) = L_v y + o_v`, the derivative with respect to the mapping is
    :math:`-A_v^T (G_v A_v^T + g_v b_v^T)` for :math:`L_v` and :math:`-A_v^T g_v` for
    :math:`o_v`.

    This is the *acquired GEM*: the metric reads each volume at its own voxels, so the
    field is estimated in the acquired space's coordinates, where :math:`W_v` applies it,
    after the head motion (nipreps/nifreeze#776).
    """

    def __init__(
        self,
        table: np.ndarray,
        b_ref: float,
        motions: np.ndarray,
        zero: np.ndarray,
        radius: float,
        axis: int,
        sign: float,
        rotation: np.ndarray,
        evaluate: _Evaluate | None = None,
    ) -> None:
        self.bvecs = table[:, :3]
        self.log_b = np.log(table[:, 3] / b_ref)
        self.motions = motions
        self.zero = np.asarray(zero, dtype=float)
        self.radius = radius
        self.axis = axis
        self.sign = sign
        self.rotation = rotation
        self.evaluate = evaluate

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, float]:
        """The matrix :math:`C` and the exponent."""
        return theta[:9].reshape(3, 3) / self.radius, float(theta[9])

    def pack(self, matrix: np.ndarray, exponent: float) -> np.ndarray:
        """The parameters of a matrix :math:`C` and an exponent."""
        return np.r_[np.ravel(matrix) * self.radius, exponent]

    def _rows(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The matrix :math:`C`, each volume's scale and its voxel-frame slopes."""
        matrix, exponent = self.unpack(theta)
        scales = np.exp(exponent * self.log_b)
        slopes = scales[:, np.newaxis] * (self.bvecs @ matrix.T)  # world
        return matrix, scales, self.sign * slopes @ self.rotation

    def matrices(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each volume's mapping in the voxel frame: its matrix and translation."""
        rows = self._rows(theta)[2]
        rotations, translations = self.motions[:, :3, :3], self.motions[:, :3, 3]
        linear = rotations.copy()
        linear[:, self.axis] -= np.einsum("nk,nkj->nj", rows, rotations)
        offset = translations.copy()
        offset[:, self.axis] -= np.einsum("nk,nk->n", rows, translations - self.zero)
        return linear, offset

    def mappings(self, theta: np.ndarray) -> np.ndarray:
        """Each volume's mapping in the voxel frame, ``(N, 4, 4)``."""
        linear, offset = self.matrices(theta)
        mappings = np.repeat(np.eye(4)[np.newaxis], len(linear), axis=0)
        mappings[:, :3, :3], mappings[:, :3, 3] = linear, offset
        return mappings

    def cost(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """The summed metric and its derivative with respect to the parameters."""
        assert self.evaluate is not None
        matrix, scales, _ = self._rows(theta)
        linear, offset = self.matrices(theta)
        inverse = np.linalg.inv(linear)
        back = -np.einsum("nij,nj->ni", inverse, offset)
        values, by_inverse, by_back = self.evaluate(inverse, back)
        # From the inverse's derivative to the mapping's (d L^-1 = -L^-1 dL L^-1)
        transposed = inverse.transpose(0, 2, 1)
        by_linear = -transposed @ (
            by_inverse @ transposed + by_back[:, :, np.newaxis] * back[:, np.newaxis, :]
        )
        by_offset = -np.einsum("nji,nj->ni", inverse, by_back)
        rotations, translations = self.motions[:, :3, :3], self.motions[:, :3, 3]
        by_rows = -np.einsum("nkj,nj->nk", rotations, by_linear[:, self.axis]) - by_offset[
            :, self.axis, np.newaxis
        ] * (translations - self.zero)
        by_slopes = self.sign * by_rows @ self.rotation.T
        by_matrix = (scales[:, np.newaxis] * by_slopes).T @ self.bvecs
        by_exponent = np.sum(
            self.log_b * scales * np.einsum("nj,nj->n", by_slopes, self.bvecs @ matrix.T)
        )
        derivative = np.r_[by_matrix.ravel() / self.radius, by_exponent]
        return float(np.sum(values)), derivative


def _itk_image(values: np.ndarray, spacing: np.ndarray, origin: np.ndarray) -> Any:
    """A view of an array in ITK's order as an ITK image in the voxel frame, at ``origin``."""
    import itk

    image = itk.image_view_from_array(values)
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(origin.tolist())
    return image


def _stage_image(image: Any, shrink: int) -> Any:
    """An image shrunk as a stage sets."""
    import itk

    kind = type(image)
    if shrink > 1:
        shrinker = itk.ShrinkImageFilter[kind, kind].New(image, ShrinkFactors=shrink)
        shrinker.Update()
        image = shrinker.GetOutput()
        image.DisconnectPipeline()
    return image


def _stage_array(
    values: np.ndarray, spacing: np.ndarray, origin: np.ndarray, shrink: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    An array in ITK's order as a stage sets it (see :func:`_stage_image`), with its spacing
    and origin: the array itself when the stage does not shrink it.
    """
    if shrink <= 1:
        return values, spacing, origin
    import itk

    image = _stage_image(_itk_image(values, spacing, origin), shrink)
    return (
        itk.array_from_image(image),
        np.array(image.GetSpacing(), dtype=float),
        np.array(image.GetOrigin(), dtype=float),
    )


@attrs.frozen
class StageStop:
    """How one stage of :meth:`GEM.fit` stopped."""

    iterations: int
    """L-BFGS-B's iterations."""
    evaluations: int
    """How many times the cost was evaluated."""
    seconds: float
    """How long the stage ran."""
    gradient: float
    """The largest component of the cost's projected derivative at the stop, per volume."""
    outcome: str
    """How the stage ended: one of :data:`STAGE_OUTCOMES`."""
    message: str
    """L-BFGS-B's account of the stop."""


class GEM:
    """
    The global eddy model (GEM): the eddy-current field of every volume, from their
    images, with one tensor.

    Each volume is added (:meth:`add`) with its target (the image it should match once its
    field is undone), its sample, the head motion it is given and any field an earlier
    pass estimated; :meth:`fit` then estimates the model, and :meth:`mappings` gives each
    volume's head motion and field.
    Without ``edges``, the model is one :class:`EddyTensor` (:math:`C` and :math:`p`);
    with them, a :class:`SegmentedEddyTensor`, one :math:`C` for each segment of
    b-values, with the exponent held. The segments share no parameter, so each is fitted
    on its own. With ``fit_range``, the model is fitted on the volumes of a range of
    b-values only, and every volume added gets its field from it. Each volume's shift
    along phase encoding is derived from its slopes and the fields' zero point.

    Each volume is compared where it was acquired, on the grid its eddy currents
    distorted (a forward model, as FSL eddy's). The cost is the sum over volumes of a
    metric between the sample, the metric's fixed image, and the target, its moving image,
    read through the inverse of the volume's mapping (the field's inverse, then the head
    motion's): ITK's Mattes mutual information or correlation with its exact derivative
    (:class:`~nifreeze.registration.metrics.ImageMetrics`). Each point is mapped as the
    target is read, so the target is never resampled. The cost is run in the stages of the
    settings (the ``gem`` section of :data:`~nifreeze.registration.base.AFFINE` by default,
    see :func:`get_settings`) and minimized by L-BFGS-B. A stage takes its metric,
    histogram bins, sampling and shrink factor from the settings, and smooths neither
    image: each sample is smoothed once, as it is added, with the cubic B-spline
    (:data:`BSPLINE_KERNEL`). Each stage runs until it converges, when no component of the
    cost's projected derivative exceeds ``tolerance`` per volume, or until it stalls, when
    no lower cost is found along the derivative; one that reaches ``max_iterations`` is
    capped, with a warning. :attr:`stops` keeps how each stage ended (see
    :data:`STAGE_OUTCOMES`). A stage's points sit at the centres of its (shrunk) voxels,
    so the sample is read exactly. They are drawn once, the same for every volume, within
    the union of the mask moved into each volume by its head motion, dilated by
    :data:`MASK_DILATION` voxels. The images are prepared as
    :class:`~nifreeze.registration.itk_backend.ITK` prepares them (the smoothed sample's
    window clips them; winsorized, histogram-matched as the settings ask), in their voxel
    frame, and kept within the mask's box and ``margin``; the points come from within it,
    and a point mapped beyond it does not count.

    This implementation is the *acquired GEM* (nipreps/nifreeze#776): it estimates the
    fields in the acquired space (the moved and eddy-distorted volume from the scanner),
    and applies each in that space's coordinates, after the volume's head motion. It
    replaces the *prediction GEM*, which estimated them in the reference (*prediction*)
    space and applied them in the same way (nipreps/nifreeze#787).

    Parameters
    ----------
    align_config : :obj:`~collections.abc.Mapping` or :obj:`os.pathlike`, optional
        GEM's settings, or a file with a ``gem`` section (see :func:`get_settings`).
    phase_encoding : :obj:`str`, optional
        The phase-encoding direction, as BIDS writes it.
    exponent : :obj:`float`, optional
        Hold the exponent :math:`p` at this value. Without ``edges``, it is estimated by
        default; with them, it is held at :data:`DEFAULT_EXPONENT` by default.
    b_ref : :obj:`float`, optional
        The reference b-value, without ``edges`` (default: the :func:`geometric_mean` of
        the b-values). With them, each segment's is the geometric mean of its b-values.
    edges : :obj:`~collections.abc.Sequence` of :obj:`float`, optional
        The b-values that split the segments, each with its own matrix :math:`C` (see
        :class:`SegmentedEddyTensor`); one model for all volumes if :obj:`None`.
    fit_range : :obj:`~collections.abc.Sequence` of :obj:`float`, optional
        Fit the model on the volumes whose b-value is in ``[low, high)`` only, and give
        every volume added its field from it (default: fit on all of them). With a
        single b-value in the range, the exponent is held: at ``exponent``, or at
        :data:`DEFAULT_EXPONENT` with a warning. Not with ``edges``.
    zero_point : :obj:`~numpy.ndarray`, optional
        Where the fields are zero (RAS+, mm; default: the :func:`field_of_view_centre`
        of the volumes' grid).
    seed : :obj:`int`, optional
        Seed of the points drawn in each stage.
    num_threads : :obj:`int`, optional
        The threads that evaluate the metric and run ITK's filters (default: as many as
        the CPUs this process may run on).
    clip : :obj:`str`, optional
        Clip ``"sample"``, ``"predicted"`` (the target), ``"both"`` (default) or
        ``"none"`` of the images to the sample's intensity window.
    margin : :obj:`float`, optional
        How far (mm) beyond the mask's box each volume's images are kept.
    tolerance : :obj:`float`, optional
        How large, per volume, the cost's projected derivative may be at a converged
        stage (see :data:`GRADIENT_TOLERANCE`).
    max_iterations : :obj:`int`, optional
        How many iterations a stage may run; one that reaches them is capped, with a
        warning (evaluations are capped at ten times as many).

    """

    def __init__(
        self,
        align_config: Mapping[str, Any] | str | PathLike | None = None,
        *,
        phase_encoding: str | None = None,
        exponent: float | None = None,
        b_ref: float | None = None,
        edges: Sequence[float] | None = None,
        fit_range: Sequence[float] | None = None,
        zero_point: Sequence[float] | np.ndarray | None = None,
        seed: int | None = 12345,
        num_threads: int | None = None,
        clip: str | bool | None = "both",
        margin: float = 15.0,
        tolerance: float = GRADIENT_TOLERANCE,
        max_iterations: int = MAX_ITERATIONS,
    ) -> None:
        if edges is not None and b_ref is not None:
            raise ValueError(EDGES_B_REF_ERROR_MSG)
        if edges is not None and fit_range is not None:
            raise ValueError(FIT_RANGE_EDGES_ERROR_MSG)
        self.settings = get_settings(align_config)
        self.phase_encoding = format_phase_encoding(phase_encoding)
        self.exponent = None if exponent is None else float(exponent)
        self.b_ref = None if b_ref is None else float(b_ref)
        self.edges = None if edges is None else _as_edges(edges)
        self.fit_range = None if fit_range is None else _as_range(fit_range)
        self.zero_point = None if zero_point is None else np.asarray(zero_point, dtype=float)
        """Where the fields are zero (RAS+, mm); once fitted, the one used."""
        self.seed = seed
        self.num_threads = num_threads
        clip = str(clip).lower()
        self.clip = {"true": "both", "false": "none"}.get(clip, clip)
        self.margin = float(margin)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.tensor: EddyTensor | SegmentedEddyTensor | None = None
        """The estimated tensor, once fitted."""
        self.stops: list[list[StageStop]] = []
        """How each stage stopped, for each segment (one list without ``edges``)."""
        self._grid: tuple[np.ndarray, np.ndarray, tuple[slice, ...]] | None = None
        self._samples: dict[int, np.ndarray] = {}
        self._targets: dict[int, np.ndarray] = {}
        self._motion: dict[int, np.ndarray] = {}
        self._field: dict[int, np.ndarray] = {}
        self._mappings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._sampled: np.ndarray | None = None  # where the points are drawn (see _union)

    @property
    def indices(self) -> list[int]:
        """The volumes added, in order."""
        return sorted(self._samples)

    @property
    def evaluations(self) -> list[list[int]]:
        """How many times each stage evaluated the cost, for each segment (see :attr:`stops`)."""
        return [[stop.evaluations for stop in part] for part in self.stops]

    @property
    def messages(self) -> list[list[str]]:
        """How each stage's minimization stopped, for each segment (see :attr:`stops`)."""
        return [[stop.message for stop in part] for part in self.stops]

    def add(
        self,
        index: int,
        target: np.ndarray,
        sample: np.ndarray,
        affine: np.ndarray,
        mask: np.ndarray | None = None,
        motion: np.ndarray | None = None,
        field: np.ndarray | None = None,
    ) -> None:
        """
        Add one volume.

        Parameters
        ----------
        index : :obj:`int`
            The volume's index, its row in the gradient table.
        target : :obj:`~numpy.ndarray`
            The volume's target, in the reference's position.
        sample : :obj:`~numpy.ndarray`
            The volume as acquired. It is smoothed with the cubic B-spline before it is
            prepared.
        affine : :obj:`~numpy.ndarray`
            The voxel-to-RAS+ affine of their grid, the same for every volume.
        mask : :obj:`~numpy.ndarray`, optional
            The mask of the target, the same for every volume. Moved into each volume by
            its head motion, it gives where the points are drawn.
        motion : :obj:`~numpy.ndarray`, optional
            The head motion the volume is given (a RAS+ matrix that maps the reference
            into it; default: none).
        field : :obj:`~numpy.ndarray`, optional
            The volume's eddy-current field already estimated, by an earlier pass (a RAS+
            matrix that applies after ``motion``, as :meth:`mappings` gives it; default:
            none). The fit takes it as a field zero at the zero point, and factors it out
            of the volume's mapping: the fit starts from the head motion that remains, so
            the earlier field's shift along phase encoding is not counted twice.

        """
        affine = np.asarray(affine, dtype=float)
        mask = np.ones(target.shape, dtype=bool) if mask is None else np.asanyarray(mask, bool)
        if self._grid is None:
            spacing = _frame(affine)[1]
            inside = np.argwhere(mask)
            pad = np.ceil(self.margin / spacing).astype(int)
            low = np.maximum(inside.min(axis=0) - pad, 0)
            high = np.minimum(inside.max(axis=0) + 1 + pad, mask.shape)
            box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
            self._grid = (affine, mask, box)
        elif not (
            np.allclose(affine, self._grid[0])
            and mask.shape == self._grid[1].shape
            and np.array_equal(mask, self._grid[1])
        ):
            raise ValueError(GRID_ERROR_MSG.format(index=index))

        sample = _bspline_smooth(sample)
        window = None
        if self.clip in CLIPPING:
            try:
                window = robust_window(sample, mask)
            except ClippingValueError as exc:
                warn(f"Adding volume {index} without clipping: {exc}", stacklevel=2)
        target_values, sample_values = _prepare(target, sample, window, self.clip, self.settings)
        if self.settings.get("use_histogram_matching", False):
            import itk

            spacing = _frame(affine)[1]
            sample_values = np.transpose(
                itk.array_from_image(
                    _matched(
                        _voxel_image(sample_values, spacing), _voxel_image(target_values, spacing)
                    )
                ),
                (2, 1, 0),
            )
        box = self._grid[2]
        # Kept in ITK's order, so that each stage views them without a copy
        self._samples[index] = np.ascontiguousarray(sample_values[box].transpose(2, 1, 0))
        self._targets[index] = np.ascontiguousarray(target_values[box].transpose(2, 1, 0))
        self._motion[index] = np.eye(4) if motion is None else np.array(motion, dtype=float)
        self._field[index] = np.eye(4) if field is None else np.array(field, dtype=float)
        self._sampled = None

    def _union(self) -> np.ndarray:
        """
        Where the points are drawn: the mask moved into each volume by its head motion.

        The union over the volumes (nearest neighbour), dilated by :data:`MASK_DILATION`
        voxels, within the box the images are kept in.
        """
        from scipy.ndimage import affine_transform, binary_dilation
        from skimage.morphology import ball

        assert self._grid is not None
        if self._sampled is not None:
            return self._sampled
        affine, mask, box = self._grid
        frame, spacing = _frame(affine)
        start = np.array([part.start for part in box])
        shape = tuple(part.stop - part.start for part in box)
        reference = mask.astype("uint8")
        union = np.zeros(shape, dtype=bool)
        for index in self.indices:
            # Where each voxel of the volume (in the box) was in the reference, in voxels
            back = np.linalg.inv(np.linalg.inv(frame) @ self._motion[index] @ frame)
            matrix = back[:3, :3] * spacing[np.newaxis, :] / spacing[:, np.newaxis]
            offset = back[:3, 3] / spacing + matrix @ start
            union |= affine_transform(reference, matrix, offset, shape, order=0) > 0
        union = binary_dilation(union, structure=ball(MASK_DILATION))
        self._sampled = np.zeros(mask.shape, dtype=bool)
        self._sampled[box] = union
        return self._sampled

    def _points(self, stage: Mapping[str, Any], number: int, mask: np.ndarray) -> np.ndarray:
        """A stage's points in the voxel frame (mm): the centres of its voxels in ``mask``."""
        assert self._grid is not None
        spacing = _frame(self._grid[0])[1]
        shrink = int(stage.get("shrink_factor", 1))
        index = np.argwhere(mask)
        index = index[np.all(index % shrink == 0, axis=1)]
        points = (index + (shrink - 1) / 2) * spacing  # the centres of the shrunk voxels
        sampling = stage.get("sampling", "none")
        if sampling == "none":
            return points
        rng = np.random.default_rng(None if self.seed is None else self.seed + number)
        count = len(points)
        if "samples" in stage:
            count = min(count, int(stage["samples"]))
        else:
            count = max(1, round(float(stage.get("sampling_percentage", 1.0)) * count))
        if sampling == "regular":
            chosen = np.linspace(0, len(points) - 1, count).round().astype(int)
        else:
            chosen = np.sort(rng.choice(len(points), count, replace=False))
        return points[chosen]

    def _problem(
        self,
        indices: Sequence[int],
        table: np.ndarray,
        b_ref: float,
        zero: np.ndarray,
        number: int,
        executor: Executor | None = None,
    ) -> _Problem:
        """The cost of stage ``number`` over the volumes ``indices``."""
        assert self._grid is not None
        affine, _, box = self._grid
        spacing = _frame(affine)[1]
        stage = self.settings["stages"][number]
        origin = np.array([part.start for part in box]) * spacing
        shrink = int(stage.get("shrink_factor", 1))

        samples, targets = (
            [_stage_array(images[index], spacing, origin, shrink) for index in indices]
            for images in (self._samples, self._targets)
        )
        # In single precision, as ITK's point sets hold them, so that the cost stays ITK's:
        # a point on the edge of a bin of the fixed image would otherwise change bins
        points = self._points(stage, number, self._union()).T.astype(np.float32).astype(float)
        try:
            # The sample is the fixed image, read at the points, and the target the moving
            # one, read through the inverse of each volume's mapping (see _Problem)
            metric = ImageMetrics(
                stage["metric"],
                [values for values, _, _ in samples],
                [values for values, _, _ in targets],
                spacing=targets[0][1],
                origin=targets[0][2],
                points=points,
                bins=int(stage.get("bins", 32)),
                executor=executor,
            )
        except NoRangeError as error:
            image = {"fixed": "sample", "moving": "target"}[error.image]
            raise ValueError(
                NO_RANGE_ERROR_MSG.format(index=indices[error.pair], image=image, stage=number + 1)
            ) from error
        return self._model(indices, table, b_ref, zero, metric)

    def _model(
        self,
        indices: Sequence[int],
        table: np.ndarray,
        b_ref: float,
        zero: np.ndarray,
        evaluate: _Evaluate | None = None,
    ) -> _Problem:
        """The model over the volumes ``indices``: their mappings, and a cost if evaluated."""
        assert self._grid is not None and self.phase_encoding is not None
        affine, mask, _ = self._grid
        frame, spacing = _frame(affine)
        inverse = np.linalg.inv(frame)
        each = [inverse @ self._motion[index] @ frame for index in indices]
        motions = np.reshape(each, (-1, 4, 4))  # (0, 4, 4) without volumes
        inside = np.argwhere(mask) * spacing
        radius = float(np.sqrt(np.mean(np.sum((inside - inside.mean(axis=0)) ** 2, axis=1))))
        return _Problem(
            table,
            b_ref,
            motions,
            zero,
            radius,
            axis="ijk".index(self.phase_encoding[0]),
            sign=-1.0 if self.phase_encoding.endswith("-") else 1.0,
            rotation=frame[:3, :3],
            evaluate=evaluate,
        )

    def _table(self, gradients: Any) -> np.ndarray:
        """The rows of the volumes added, from the dataset's gradient table."""
        gradients = np.asarray(gradients, dtype=float)
        if len(gradients) <= self.indices[-1]:
            raise ValueError(
                TABLE_LENGTH_ERROR_MSG.format(rows=len(gradients), index=self.indices[-1])
            )
        return _table(gradients[self.indices])

    def _fit_group(
        self,
        indices: Sequence[int],
        table: np.ndarray,
        zero: np.ndarray,
        executor: Executor | None = None,
    ) -> tuple[EddyTensor, np.ndarray]:
        """Fit one model to the volumes ``indices``; its tensor and their voxel mappings."""
        from scipy.optimize import minimize

        _check_span(table)
        if self.edges is None:
            b_ref = geometric_mean(table[:, 3]) if self.b_ref is None else self.b_ref
            held = _held_exponent(table, self.exponent, stacklevel=4)
        else:
            b_ref = geometric_mean(table[:, 3])
            held = DEFAULT_EXPONENT if self.exponent is None else self.exponent
        bounds = [(None, None)] * 9 + [EXPONENT_BOUNDS if held is None else (held, held)]
        low = np.array([-np.inf if lower is None else lower for lower, _ in bounds])
        high = np.array([np.inf if upper is None else upper for _, upper in bounds])
        # The cost sums the volumes' metrics, so its derivative grows with their number
        tolerance = self.tolerance * len(indices)

        stops: list[StageStop] = []
        problem, theta = None, None
        for number in range(len(self.settings["stages"])):
            problem = self._problem(indices, table, b_ref, zero, number, executor)
            if theta is None:
                theta = problem.pack(np.zeros((3, 3)), DEFAULT_EXPONENT if held is None else held)
            began = perf_counter()
            # The relative-reduction test is off: a step in a weakly determined parameter
            # (the exponent) lowers the summed cost by less than scipy's default threshold,
            # long before the stage converges (#789). With it off, a stage ends when its
            # derivative is within the tolerance, when no lower cost is found along the
            # derivative, or at the cap.
            result = minimize(
                problem.cost,
                theta,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": self.max_iterations,
                    "maxfun": 10 * self.max_iterations,
                    "ftol": 0.0,
                    "gtol": tolerance,
                },
            )
            theta = result.x
            derivative = np.asarray(result.jac, dtype=float)
            # L-BFGS-B's own measure: the step to the bounds along the derivative
            projected = np.abs(np.clip(theta - derivative, low, high) - theta).max()
            if projected <= tolerance:
                outcome = "converged"
            elif result.status == 1:  # scipy: the iterations or evaluations ran out
                outcome = "capped"
            else:
                outcome = "stalled"
            stop = StageStop(
                iterations=int(result.nit),
                evaluations=int(result.nfev),
                seconds=perf_counter() - began,
                gradient=float(projected) / len(indices),
                outcome=outcome,
                message=str(result.message),
            )
            if outcome == "capped":
                warn(
                    CAPPED_WARN_MSG.format(
                        stage=number + 1,
                        cap=self.max_iterations,
                        tolerance=self.tolerance,
                        **attrs.asdict(stop),
                    ),
                    stacklevel=3,
                )
            stops.append(stop)
            problem.evaluate = None  # release the stage's images
        assert problem is not None and theta is not None
        self.stops.append(stops)
        matrix, exponent = problem.unpack(theta)
        return EddyTensor(matrix, exponent, b_ref), problem.mappings(theta)

    def _groups(self, table: np.ndarray) -> list[np.ndarray]:
        """The rows of ``table`` fitted together: all, those in the range, or each segment's."""
        if self.fit_range is not None:
            low, high = self.fit_range
            inside = np.flatnonzero((table[:, 3] >= low) & (table[:, 3] < high))
            if not len(inside):
                raise ValueError(EMPTY_RANGE_ERROR_MSG.format(low=low, high=high))
            return [inside]
        if self.edges is None:
            return [np.arange(len(table))]
        segments = _segment_of(self.edges, table[:, 3])
        groups = [np.flatnonzero(segments == k) for k in range(len(self.edges) + 1)]
        for k, group in enumerate(groups):
            if not len(group):
                raise ValueError(EMPTY_SEGMENT_ERROR_MSG.format(segment=k, edges=self.edges))
        return groups

    def fit(self, gradients: Any) -> EddyTensor | SegmentedEddyTensor:
        """
        Estimate the tensor, and with it the field of every volume added.

        The estimation starts from no field, with the exponent at
        :data:`DEFAULT_EXPONENT` unless it is held.

        Parameters
        ----------
        gradients : :obj:`~numpy.ndarray`
            The dataset's gradient table, ``(N, 4)``, with a row for each volume index
            (see :meth:`EddyTensor.slopes`): the b-vectors as acquired, never rotated by
            the head motion, since the field follows the gradient the scanner plays
            (see :ref:`gem-bvectors`).

        Returns
        -------
        :class:`EddyTensor` or :class:`SegmentedEddyTensor`
            The estimate (segmented with ``edges``), also kept as :attr:`tensor`. The
            images are released.

        """
        if not self._samples:
            raise ValueError(NOTHING_ADDED_ERROR_MSG)
        if self.phase_encoding is None:
            raise ValueError(NO_PHASE_ENCODING_ERROR_MSG)
        table = self._table(gradients)
        indices = self.indices
        groups = self._groups(table)

        assert self._grid is not None
        affine, mask, _ = self._grid
        frame = _frame(affine)[0]
        if self.zero_point is None:
            world = field_of_view_centre(affine, mask.shape)
        else:
            world = self.zero_point
        zero = (np.linalg.inv(frame) @ np.r_[world, 1.0])[:3]
        u = phase_encoding_vector(self.phase_encoding, affine)
        # An earlier pass's field, zero at the zero point too, out of each volume's mapping
        for index, field in self._field.items():
            undone = np.linalg.inv(_zero_at(field, np.asarray(world, dtype=float)))
            self._motion[index] = undone @ field @ self._motion[index]
        self._sampled = None  # the points follow the head motion that remains

        self.stops = []
        parts: list[EddyTensor] = []
        mappings: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        def keep(chosen: list[int], voxel: np.ndarray) -> None:
            for index, mapping in zip(chosen, voxel, strict=True):
                world_mapping = frame @ mapping @ np.linalg.inv(frame)
                mappings[index] = split_phase_encoding(world_mapping, u)

        threads = self.num_threads or os.process_cpu_count() or 1
        pool = ThreadPoolExecutor(threads) if threads > 1 else nullcontext(None)
        with _threads(self.num_threads), pool as executor:
            for group in groups:
                chosen = [indices[position] for position in group]
                part, voxel = self._fit_group(chosen, table[group], zero, executor)
                parts.append(part)
                keep(chosen, voxel)
        if self.fit_range is not None:
            # The volumes outside the range (if any) get their field from the model
            rest = np.setdiff1d(np.arange(len(indices)), groups[0])
            chosen = [indices[position] for position in rest]
            model = self._model(chosen, table[rest], parts[0].b_ref, zero)
            keep(chosen, model.mappings(model.pack(parts[0].matrix, parts[0].exponent)))
        self.zero_point = np.asarray(world, dtype=float)
        self.tensor = parts[0] if self.edges is None else SegmentedEddyTensor(self.edges, parts)
        self._mappings = mappings
        self._samples, self._targets, self._field = {}, {}, {}
        self._sampled = None
        return self.tensor

    def mappings(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """
        Each volume's head motion and field, as the dataset stores them.

        Returns
        -------
        :obj:`dict`
            By volume index, the head motion (with the shift along phase encoding derived
            from the field) and the field :math:`E_v = I - u s_v^T`, both RAS+ matrices;
            the field applies after the motion.

        """
        if self.tensor is None:
            raise ValueError(NOT_FITTED_ERROR_MSG)
        return dict(self._mappings)
