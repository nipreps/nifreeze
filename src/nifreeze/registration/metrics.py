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
"""
Image similarity metrics with the exact derivative of their value (nipreps/nifreeze#790).

ITK's v4 metrics, Mattes mutual information and correlation, read the moving image by
linear interpolation at mapped points. Their value is a function of those reads, but
their derivative takes the moving image's slope by central differences half a voxel
either side of each point, which is not the slope of the interpolated image: per volume,
it is off by about a fifth to two fifths on real data, enough to point the summed
derivative of :class:`~nifreeze.registration.gem.GEM`'s cost away from its slope near
the minimum. :class:`ImageMetrics` computes the value as ITK does, and the exact
derivative of that value.

Images are arrays in ITK's order, :math:`(k, j, i)`: the last axis is the image's first.
Points are ``(3, N)`` arrays in millimetres, in the images' frame, where voxel
:math:`(i, j, k)` lies at ``origin + spacing * (i, j, k)``; continuous indices are
``(3, N)`` arrays in :math:`(i, j, k)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor

import numpy as np

METRICS = ("mattes", "correlation")
"""The metrics :class:`ImageMetrics` computes."""
EPSILON = float(np.finfo(float).eps)
"""How small ITK takes a probability, or a correlation's denominator, to be zero."""
NO_VALID_POINTS_VALUE = float(np.finfo(float).max)
"""The value of a pair of images without valid points, as ITK gives it."""
PADDING = 2
"""The bins ITK keeps empty at either end of Mattes's histogram."""
KIND_ERROR_MSG = "The metric must be one of {metrics}, not {kind!r}."
"""An unknown metric error message."""
PAIRS_ERROR_MSG = "There must be as many fixed images as moving images, and at least one."
"""Unpaired images error message."""
SHAPE_ERROR_MSG = (
    "Every image must be 3D, of the same shape, with two voxels or more along each axis."
)
"""Images of different shapes error message."""
BINS_ERROR_MSG = "Mattes mutual information needs five bins or more, not {bins}."
"""Too few bins error message."""
NO_POINTS_ERROR_MSG = "No point lies inside the fixed image."
"""Points outside the image error message."""
NO_RANGE_ERROR_MSG = (
    "The {image} image of pair {pair} has one intensity at the points, so Mattes "
    "mutual information has no bins."
)
"""An image without an intensity range error message."""


class NoRangeError(ValueError):
    """An image with one intensity where Mattes mutual information takes its range."""

    def __init__(self, image: str, pair: int) -> None:
        self.image = image
        """``"fixed"`` or ``"moving"``."""
        self.pair = pair
        """The position of the image's pair."""
        super().__init__(NO_RANGE_ERROR_MSG.format(image=image, pair=pair))


# The eight corners of a voxel's cell, as (i, j, k) steps, ordered so that a reshape to
# (2, 2, 2) indexes them [k][j][i]
_CORNERS = np.array([(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)])


def _size(shape: Sequence[int]) -> np.ndarray:
    """An image's size along :math:`(i, j, k)`, as a column."""
    return np.asarray(shape[::-1], dtype=float)[:, np.newaxis]


def inside_buffer(index: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """
    Whether each continuous index lies in an image of ``shape`` (ITK's order).

    As ITK's ``IsInsideBuffer`` has it, an index is inside within half a voxel of the
    centres of the outer voxels: from -0.5 up to, not including, ``size - 0.5``.

    >>> inside_buffer(np.array([[-0.5, 0.0, 3.4, 3.5], [0, 0, 0, 0], [0, 0, 0, 0]]), (1, 1, 4))
    array([ True,  True,  True, False])

    """
    size = _size(shape)
    return np.asarray(np.all((index >= -0.5) & (index < size - 0.5), axis=0))


def _interpolate(
    images: Sequence[np.ndarray],
    shape: Sequence[int],
    index: np.ndarray,
    slopes: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Linear interpolation of several images at their own continuous indices.

    Parameters
    ----------
    images : :obj:`~collections.abc.Sequence` of :obj:`~numpy.ndarray`
        ``B`` images of ``shape`` (ITK's order), each flattened, of one data type.
    shape : :obj:`~collections.abc.Sequence` of :obj:`int`
        The images' shape.
    index : :obj:`~numpy.ndarray`
        ``(B, 3, N)`` continuous indices, those of each image.
    slopes : :obj:`bool`
        Whether to compute the slopes.

    Returns
    -------
    values : :obj:`~numpy.ndarray`
        ``(B, N)``.
    slopes : :obj:`~numpy.ndarray` or :obj:`None`
        ``(B, 3, N)``, along each index.

    """
    nk, nj, ni = shape
    size = _size(shape)
    # Within half a voxel of the outer centres, the value is the outer voxel's, as ITK reads it
    clamped = np.clip(index, 0.0, size - 1.0)
    base = np.minimum(np.floor(clamped), size - 2.0)
    weight = clamped - base
    first = base.astype(np.intp)
    flat = first[:, 0] + ni * (first[:, 1] + nj * first[:, 2])
    offsets = (_CORNERS @ np.array([1, ni, ni * nj]))[:, np.newaxis]
    corners = np.empty((len(images), 8, index.shape[-1]), dtype=images[0].dtype)
    for b, image in enumerate(images):
        np.take(image, flat[b] + offsets, out=corners[b])
    corner = corners.reshape(len(images), 2, 2, 2, -1)  # [b][k][j][i][n]
    wi, wj, wk = weight[:, 0], weight[:, 1], weight[:, 2]
    low = corner[:, :, :, 0].astype(float)
    along_i = corner[:, :, :, 1] - low
    at_i = low + along_i * wi[:, np.newaxis, np.newaxis]
    along_j = at_i[:, :, 1] - at_i[:, :, 0]
    at_j = at_i[:, :, 0] + along_j * wj[:, np.newaxis]
    along_k = at_j[:, 1] - at_j[:, 0]
    values = at_j[:, 0] + along_k * wk
    if not slopes:
        return values, None
    # The slope along i, interpolated along j and then k; the slope along j, along k
    i_at_j = along_i[:, :, 0] + (along_i[:, :, 1] - along_i[:, :, 0]) * wj[:, np.newaxis]
    gradient = np.stack(
        [
            i_at_j[:, 0] + (i_at_j[:, 1] - i_at_j[:, 0]) * wk,
            along_j[:, 0] + (along_j[:, 1] - along_j[:, 0]) * wk,
            along_k,
        ],
        axis=1,
    )
    # Clamped, the value does not change along an axis in that axis's outer half voxel
    gradient[(index < 0.0) | (index > size - 1.0)] = 0.0
    return values, gradient


def linear_interpolation(
    image: np.ndarray, index: np.ndarray, slopes: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    An image read by linear interpolation, as ITK reads it, and the exact slopes.

    Within half a voxel of the centres of the outer voxels, the image is read as its
    outer voxels (ITK's ``LinearInterpolateImageFunction``), so its slope along that
    axis is zero there. Elsewhere, the slope along an index is that of the interpolated
    image, whose value is linear between two voxel centres.

    Parameters
    ----------
    image : :obj:`~numpy.ndarray`
        A 3D image in ITK's order.
    index : :obj:`~numpy.ndarray`
        ``(3, N)`` continuous indices, :math:`(i, j, k)`, inside the image (see
        :func:`inside_buffer`).
    slopes : :obj:`bool`
        Whether to compute the slopes.

    Returns
    -------
    values : :obj:`~numpy.ndarray`
        ``(N,)``.
    slopes : :obj:`~numpy.ndarray` or :obj:`None`
        ``(3, N)``, the derivative of each value along each index.

    Examples
    --------
    >>> ramp = np.add.outer(np.zeros((2, 3)), 2.0 * np.arange(4))  # 2 i along i
    >>> index = np.array([[0.25, 3.25], [1.0, 1.0], [0.5, 0.5]])
    >>> values, slopes = linear_interpolation(ramp, index)
    >>> values.tolist(), slopes[0].tolist()
    ([0.5, 6.0], [2.0, 0.0])

    """
    image = np.ascontiguousarray(image)
    values, gradient = _interpolate(
        [image.ravel()], image.shape, np.asarray(index, dtype=float)[np.newaxis], slopes
    )
    return values[0], None if gradient is None else gradient[0]


def _bspline3_window(f: np.ndarray) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    r"""
    The cubic B-spline's four weights in Mattes's Parzen window, and their derivatives.

    ITK's window over the moving image's bins evaluates the B-spline :math:`B` at
    :math:`s - 1 - f`, :math:`s = 0, \dots, 3`, with :math:`f` the fraction of the
    moving value's bin term past its index; the derivatives are :math:`B'` at the same
    arguments. In closed form, with :math:`g = 1 - f`.
    """
    g = 1.0 - f
    f2, g2 = f * f, g * g
    weights = (
        g2 * g / 6.0,
        (4.0 - 6.0 * f2 + 3.0 * f2 * f) / 6.0,
        (4.0 - 6.0 * g2 + 3.0 * g2 * g) / 6.0,
        f2 * f / 6.0,
    )
    derivatives = (0.5 * g2, 2.0 * f - 1.5 * f2, 1.5 * g2 - 2.0 * g, -0.5 * f2)
    return weights, derivatives


def _correlation(
    fixed: np.ndarray, moving: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    ITK's correlation of each row of values, and its derivative by each moving value.

    The value is minus the squared normalized cross-correlation,
    :math:`-f_m^2 / (f_2 m_2)`, with :math:`f_m = \sum \bar f \bar m`,
    :math:`f_2 = \sum \bar f^2` and :math:`m_2 = \sum \bar m^2` over the valid points,
    each value less its mean over them; it is zero when :math:`f_2 m_2` is.

    Parameters
    ----------
    fixed, moving : :obj:`~numpy.ndarray`
        ``(B, N)`` values.
    valid : :obj:`~numpy.ndarray`
        ``(B, N)``, whether each point counts.

    Returns
    -------
    values : :obj:`~numpy.ndarray`
        ``(B,)``.
    weights : :obj:`~numpy.ndarray`
        ``(B, N)``, the derivative of each value by each moving value (zero where a
        point does not count).

    """
    mask = valid.astype(float)
    count = np.maximum(np.einsum("bn->b", mask), 1.0)[:, np.newaxis]
    f1 = (fixed - np.einsum("bn,bn->b", fixed, mask)[:, np.newaxis] / count) * mask
    m1 = (moving - np.einsum("bn,bn->b", moving, mask)[:, np.newaxis] / count) * mask
    fm = np.einsum("bn,bn->b", f1, m1)
    f2 = np.einsum("bn,bn->b", f1, f1)
    m2 = np.einsum("bn,bn->b", m1, m1)
    flat = f2 * m2 <= EPSILON
    f2m2 = np.where(flat, 1.0, f2 * m2)
    values = np.where(flat, 0.0, -fm * fm / f2m2)
    # d value / d m = -2 fm / (f2 m2) (f1 - fm / m2 m1)
    weights = (-2.0 * fm / f2m2)[:, np.newaxis] * (
        f1 - (fm / np.where(flat, 1.0, m2))[:, np.newaxis] * m1
    )
    weights[flat] = 0.0
    return values, weights


def _mattes(
    rows: np.ndarray,
    moving: np.ndarray,
    valid: np.ndarray,
    moving_bin: np.ndarray,
    moving_start: np.ndarray,
    bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    ITK v4's Mattes mutual information of each row of values, and its derivative by each
    moving value.

    The joint histogram has a box window over the fixed image's bins and a cubic
    B-spline window over the moving image's, with ITK's padding and clamping of the bin
    indices. The value is :math:`-\sum p \log(p / (p_f p_m))` over the cells where the
    joint and both marginal probabilities exceed :data:`EPSILON`, with the histogram
    normalized by its sum; the derivative divides by the bin size and the number of valid
    points, as ITK does.

    Parameters
    ----------
    rows : :obj:`~numpy.ndarray`
        ``(B, N)``, the first cell of each fixed value's row in the flattened histogram.
    moving : :obj:`~numpy.ndarray`
        ``(B, N)`` moving values.
    valid : :obj:`~numpy.ndarray`
        ``(B, N)``, whether each point counts.
    moving_bin, moving_start : :obj:`~numpy.ndarray`
        ``(B, 1)``, each moving image's bin size, and its minimum in bins less the padding.
    bins : :obj:`int`
        The bins of each image's histogram.

    Returns
    -------
    values : :obj:`~numpy.ndarray`
        ``(B,)``.
    weights : :obj:`~numpy.ndarray`
        ``(B, N)``, the derivative of each value by each moving value (zero where a
        point does not count).

    """
    pairs, cells_per_pair = len(moving), bins * bins
    mask = valid.astype(float)
    count = np.einsum("bn->b", mask)
    term = moving / moving_bin - moving_start
    index = np.clip(term.astype(np.intp), PADDING, bins - PADDING - 1)
    # ITK's window arguments are (index - 1 + s) - term; with f = term - index, they are
    # -(f + 1), -f, 1 - f and 2 - f
    weights, derivatives = _bspline3_window(term - index)
    # One histogram per pair, side by side
    side = (np.arange(pairs) * cells_per_pair)[:, np.newaxis]
    cells = (rows + index - 1 + side).ravel()
    flat_mask = mask.ravel()
    histograms = np.zeros(pairs * cells_per_pair)
    for s in range(4):
        histograms += np.bincount(
            cells + s, weights=weights[s].ravel() * flat_mask, minlength=pairs * cells_per_pair
        )
    joint = histograms.reshape(pairs, bins, bins)
    summed = joint.sum(axis=(1, 2))
    total = np.where(summed > 0, summed, 1.0)[:, np.newaxis]
    p = joint / total[:, :, np.newaxis]
    p_moving = p.sum(axis=1)
    fixed_rows = (rows // bins + (np.arange(pairs) * bins)[:, np.newaxis]).ravel()
    p_fixed = np.bincount(fixed_rows, weights=flat_mask, minlength=pairs * bins)
    p_fixed = p_fixed.reshape(pairs, bins) / total
    kept = (p_fixed[:, :, np.newaxis] > EPSILON) & (p_moving[:, np.newaxis, :] > EPSILON)
    kept &= p > EPSILON
    ratio = np.zeros_like(p)
    ratio[kept] = np.log(p[kept] / np.broadcast_to(p_moving[:, np.newaxis, :], p.shape)[kept])
    log_fixed = np.log(np.where(p_fixed > EPSILON, p_fixed, 1.0))
    values = -np.sum(np.where(kept, p * (ratio - log_fixed[:, :, np.newaxis]), 0.0), axis=(1, 2))
    # d value / d m = sum_s B'(argument_s) ratio(cell_s) / (bin size * valid points)
    flat_ratio = ratio.ravel()
    per_point = np.zeros(cells.shape)
    for s in range(4):
        per_point += derivatives[s].ravel() * np.take(flat_ratio, cells + s)
    scale = moving_bin * np.maximum(count, 1.0)[:, np.newaxis]
    return values, per_point.reshape(pairs, -1) * mask / scale


class ImageMetrics:
    r"""
    The similarity of each pair of images, as a function of the affine mapping of its
    moving image, with the exact derivative.

    Each pair's moving image is read at its mapped points :math:`A x + t`, with
    :math:`A` and :math:`t` its own, and compared with its fixed image at the points
    :math:`x`, which every pair shares. The value is ITK v4's (Mattes mutual information,
    or correlation) with a linear interpolator for both images, the moving image's
    gradient filter off and the points given; the derivative is the value's own, through
    the slope of the linearly interpolated moving image (see
    :func:`linear_interpolation`). Every derivative is of the value, not ITK's direction
    of descent.

    A point counts when it lies inside the fixed image, which is checked once, and its
    mapping inside the moving image (see :func:`inside_buffer`); for Mattes, it must also
    read within the moving image's range of intensities. A pair without a valid point has
    the value :data:`NO_VALID_POINTS_VALUE` and no derivative, as in ITK.

    For Mattes, ITK takes each fixed image's range of intensities at the voxels nearest
    the points, and each moving image's over the whole image.

    The pairs are evaluated in blocks of about ``block_points`` points, each in one
    vectorized pass, spread over ``executor``. A pair's result does not depend on its
    block, nor on the threads. No call in a block reaches BLAS, so the threads start no
    more threads.

    Parameters
    ----------
    kind : :obj:`str`
        The metric, one of :data:`METRICS`.
    fixed, moving : :obj:`~collections.abc.Sequence` of :obj:`~numpy.ndarray`
        The images of each pair, 3D, in ITK's order, all of one shape. The moving images
        are read without a copy when they are contiguous and of one data type.
    spacing, origin : :obj:`~numpy.ndarray`
        The images' voxel size and the position of their first voxel (mm).
    points : :obj:`~numpy.ndarray`
        ``(3, N)``, the points (mm).
    bins : :obj:`int`
        For Mattes, the bins of each image's histogram.
    block_points : :obj:`int`
        About how many points a block evaluates: its pairs times the points.
    executor : :obj:`~concurrent.futures.Executor`, optional
        Where the blocks run (default: one after another, in the calling thread).

    Raises
    ------
    ValueError
        If the metric is unknown, the images are not paired or not of one shape, no point
        lies inside the fixed image, or, for Mattes, there are fewer than five bins.
    NoRangeError
        For Mattes, if an image has one intensity where its range is taken.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> image = rng.random((10, 11, 12)).astype("float32")
    >>> points = rng.uniform(2.0, 8.0, size=(3, 500))
    >>> metrics = ImageMetrics("correlation", [image], [image], np.ones(3), np.zeros(3), points)
    >>> values, by_linear, by_offset = metrics(np.eye(3)[np.newaxis], np.zeros((1, 3)))
    >>> round(float(values[0]), 6), by_linear.shape, by_offset.shape
    (-1.0, (1, 3, 3), (1, 3))

    """

    def __init__(
        self,
        kind: str,
        fixed: Sequence[np.ndarray],
        moving: Sequence[np.ndarray],
        spacing: np.ndarray,
        origin: np.ndarray,
        points: np.ndarray,
        bins: int = 32,
        block_points: int = 100_000,
        executor: Executor | None = None,
    ) -> None:
        if kind not in METRICS:
            raise ValueError(KIND_ERROR_MSG.format(metrics=METRICS, kind=kind))
        if not len(fixed) or len(fixed) != len(moving):
            raise ValueError(PAIRS_ERROR_MSG)
        shape = tuple(np.shape(moving[0]))
        if (
            len(shape) != 3
            or min(shape) < 2
            or any(np.shape(image) != shape for image in (*fixed, *moving))
        ):
            raise ValueError(SHAPE_ERROR_MSG)
        if kind == "mattes" and bins < 5:
            raise ValueError(BINS_ERROR_MSG.format(bins=bins))
        self.kind = kind
        self.bins = int(bins)
        self.shape = shape
        self.spacing = np.asarray(spacing, dtype=float)
        self.origin = np.asarray(origin, dtype=float)
        points = np.asarray(points, dtype=float)
        index = (points - self.origin[:, np.newaxis]) / self.spacing[:, np.newaxis]
        inside = inside_buffer(index, shape)
        if not inside.any():
            raise ValueError(NO_POINTS_ERROR_MSG)
        self.points = np.ascontiguousarray(points[:, inside])
        """``(3, N)``, the points inside the fixed image (mm)."""
        index = index[:, inside]
        dtype = np.result_type(*moving)
        self._moving = [np.ascontiguousarray(image, dtype=dtype).ravel() for image in moving]
        flat_fixed = [np.ascontiguousarray(image).ravel() for image in fixed]
        self._fixed = np.stack(
            [_interpolate([image], shape, index[np.newaxis], False)[0][0] for image in flat_fixed]
        )
        self.valid_points = np.full(len(moving), self.points.shape[1])
        """How many points counted for each pair at the last evaluation."""
        if kind == "mattes":
            self._histogram(flat_fixed, index)
        per_block = max(1, int(block_points) // self.points.shape[1])
        self._blocks = [
            np.arange(start, min(start + per_block, len(moving)))
            for start in range(0, len(moving), per_block)
        ]
        self.executor = executor

    def _histogram(self, fixed: Sequence[np.ndarray], index: np.ndarray) -> None:
        """Mattes's bins: each fixed value's row, and each moving image's bin size."""
        nk, nj, ni = self.shape
        nearest = np.floor(index + 0.5).astype(np.intp)
        flat = nearest[0] + ni * (nearest[1] + nj * nearest[2])
        usable = self.bins - 2 * PADDING
        fixed_low = np.array([image[flat].min() for image in fixed], dtype=float)
        fixed_high = np.array([image[flat].max() for image in fixed], dtype=float)
        moving_low = np.array([image.min() for image in self._moving], dtype=float)
        moving_high = np.array([image.max() for image in self._moving], dtype=float)
        ranges = (("fixed", fixed_low, fixed_high), ("moving", moving_low, moving_high))
        for image, low, high in ranges:
            without = np.flatnonzero(high <= low)
            if len(without):
                raise NoRangeError(image, int(without[0]))
        fixed_bin = (fixed_high - fixed_low) / usable
        term = (
            self._fixed / fixed_bin[:, np.newaxis]
            - (fixed_low / fixed_bin - PADDING)[:, np.newaxis]
        )
        self._rows = np.clip(term.astype(np.intp), PADDING, self.bins - PADDING - 1) * self.bins
        self._moving_range = np.c_[moving_low, moving_high]
        self._moving_bin = (moving_high - moving_low) / usable
        self._moving_start = moving_low / self._moving_bin - PADDING

    def __call__(
        self, linear: np.ndarray, offset: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Each pair's value and its derivatives.

        Parameters
        ----------
        linear, offset : :obj:`~numpy.ndarray`
            ``(P, 3, 3)`` and ``(P, 3)``: the matrix and translation that map each pair's
            points into its moving image (mm).

        Returns
        -------
        values : :obj:`~numpy.ndarray`
            ``(P,)``.
        by_linear, by_offset : :obj:`~numpy.ndarray`
            ``(P, 3, 3)`` and ``(P, 3)``, the derivatives of each value.

        """
        values = np.empty(len(self._moving))
        by_linear = np.empty((len(self._moving), 3, 3))
        by_offset = np.empty((len(self._moving), 3))

        def run(pairs: np.ndarray) -> None:
            values[pairs], by_linear[pairs], by_offset[pairs] = self._block(
                pairs, linear[pairs], offset[pairs]
            )

        if self.executor is None:
            for pairs in self._blocks:
                run(pairs)
        else:
            list(self.executor.map(run, self._blocks))
        return values, by_linear, by_offset

    def _block(
        self, pairs: np.ndarray, linear: np.ndarray, offset: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The values and derivatives of the pairs of one block."""
        spacing = self.spacing
        # einsum, not matmul: inside threads, BLAS would start threads of its own
        scaled = linear / spacing[np.newaxis, :, np.newaxis]
        index = np.einsum("brc,cn->brn", scaled, self.points)
        index += ((offset - self.origin) / spacing)[:, :, np.newaxis]
        valid = np.all((index >= -0.5) & (index < _size(self.shape) - 0.5), axis=1)
        moving, slopes = _interpolate([self._moving[v] for v in pairs], self.shape, index)
        assert slopes is not None
        if self.kind == "mattes":
            low, high = self._moving_range[pairs, :1], self._moving_range[pairs, 1:]
            valid &= (moving >= low) & (moving <= high)
            values, weights = _mattes(
                self._rows[pairs],
                moving,
                valid,
                self._moving_bin[pairs, np.newaxis],
                self._moving_start[pairs, np.newaxis],
                self.bins,
            )
        else:
            values, weights = _correlation(self._fixed[pairs], moving, valid)
        count = np.einsum("bn->b", valid.astype(np.intp))
        self.valid_points[pairs] = count
        values[count == 0] = NO_VALID_POINTS_VALUE
        # The chain rule: each mapped index is (A x + t - origin) / spacing
        weighted = slopes * weights[:, np.newaxis, :]
        by_linear = np.einsum("brn,cn->brc", weighted, self.points)
        by_linear /= spacing[np.newaxis, :, np.newaxis]
        by_offset = np.einsum("brn->br", weighted) / spacing
        return values, by_linear, by_offset
