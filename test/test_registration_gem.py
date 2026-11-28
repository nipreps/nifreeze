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
"""A global, physics-based model of the eddy-current fields (#745): one tensor C and the
b-value's exponent for all volumes, or a tensor for each segment of b-values, with every
field zero at one point; and the eddy-current pass that runs it (#750)."""

import itertools
import re
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from test_registration_conventions import SKIP_ELASTIX, _error, _motion, _move, _volume
from test_registration_itk import CENTRE, _across, _field, _off_centre
from test_registration_metrics import _ITKMetrics

from nifreeze.data.dmri import DWI
from nifreeze.estimator import GEM_ESTIMATES_ERROR_MSG, Estimator
from nifreeze.registration.gem import (
    B_REF_ERROR_MSG,
    BVALUE_ERROR_MSG,
    DEFAULT_EXPONENT,
    EDGES_B_REF_ERROR_MSG,
    EDGES_ERROR_MSG,
    FIT_RANGE_EDGES_ERROR_MSG,
    FIT_RANGE_ERROR_MSG,
    GEM,
    MATRIX_ERROR_MSG,
    NO_PHASE_ENCODING_ERROR_MSG,
    NO_RANGE_ERROR_MSG,
    NOT_FITTED_ERROR_MSG,
    NOTHING_ADDED_ERROR_MSG,
    SLOPES_ERROR_MSG,
    SPAN_ERROR_MSG,
    TABLE_ERROR_MSG,
    EddyTensor,
    SegmentedEddyTensor,
    _Problem,
    field_of_view_centre,
    field_slopes,
)
from nifreeze.registration.itk_backend import _frame
from nifreeze.registration.metrics import ImageMetrics
from nifreeze.registration.utils import phase_encoding_vector, split_phase_encoding

SHELLS = (1000.0, 2000.0, 3000.0)
"""The b-values of the synthetic schemes."""
EDGES = (1500.0, 2500.0)
"""Edges that put each shell in a segment of its own."""
ZERO = CENTRE + np.array([9.0, -7.0, 6.0])
"""Where the synthetic fields are zero (RAS+, mm): 13 mm from the grid's centre."""


def _unit_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
    vectors = rng.normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _balanced(rng: np.random.Generator, pairs: int = 3) -> np.ndarray:
    """Shells of antipodal pairs of b-vectors: within each, the b-vectors sum to zero."""
    rows = []
    for bval in SHELLS:
        vectors = _unit_vectors(rng, pairs)
        rows.append(np.column_stack([np.vstack([vectors, -vectors]), np.full(2 * pairs, bval)]))
    return np.vstack(rows)


def _half_sphere(rng: np.random.Generator) -> np.ndarray:
    """Three shells of 16 b-vectors each, all on one half of the sphere."""
    vectors = _unit_vectors(rng, 48)
    vectors[:, 2] = np.abs(vectors[:, 2])
    return np.column_stack([vectors, np.repeat(SHELLS, 16)])


def _dsi(rng: np.random.Generator) -> np.ndarray:
    """Many b-values, a few b-vectors each, as on a DSI grid."""
    bvals = np.repeat(np.linspace(300.0, 4000.0, 20), 3)
    return np.column_stack([_unit_vectors(rng, len(bvals)), bvals])


def _truth(rng: np.random.Generator, exponent: float) -> EddyTensor:
    return EddyTensor(rng.normal(scale=0.012, size=(3, 3)), exponent=exponent, b_ref=1000.0)


def _segmented(rng: np.random.Generator) -> SegmentedEddyTensor:
    """A matrix for each shell, unrelated to the others' (no power of the b-value)."""
    parts = [EddyTensor(rng.normal(scale=0.015, size=(3, 3)), b_ref=bval) for bval in SHELLS]
    return SegmentedEddyTensor(EDGES, parts)


def _about(fields: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """The fields ``I - u s^T``, made zero at ``zero``: :math:`E(y) = y - u s^T (y - z)`."""
    about = np.array(fields, dtype=float)
    about[:, :3, 3] = (np.eye(3) - about[:, :3, :3]) @ zero
    return about


# The model


@pytest.mark.parametrize("exponent", [0.5, 1.0])
def test_slopes_follow_the_gradient_and_its_strength(exponent):
    rng = np.random.default_rng(0)
    tensor = _truth(rng, exponent)
    g = _unit_vectors(rng, 1)[0]
    gradients = [[*g, 1000.0], [*(-g), 1000.0], [*g, 4000.0]]

    slopes = tensor.slopes(gradients)

    assert np.allclose(slopes[0], tensor.matrix @ g)
    assert np.allclose(slopes[1], -slopes[0])  # the field flips with the gradient
    assert np.allclose(slopes[2], 4.0**exponent * slopes[0])  # 2x at p=1/2, 4x at p=1
    rescaled = tensor.rescaled(2000.0)
    assert rescaled.b_ref == 2000.0 and np.allclose(rescaled.slopes(gradients), slopes)


def test_fields_split_back_into_motion_and_field():
    """Each field moves points only along u, and splits from head motion exactly."""
    rng = np.random.default_rng(1)
    table = _balanced(rng)
    tensor = _truth(rng, 0.5)
    for seed in range(6):
        voxels = Rotation.random(random_state=seed).as_matrix()
        direction = voxels[:, seed % 3] * (-1.0 if seed % 2 else 1.0)
        fields = tensor.fields(table, direction)
        assert np.allclose(field_slopes(fields, direction), tensor.slopes(table))
        for eddy in fields:
            assert _across(eddy, direction) < 1e-12
            motion = _motion(degrees=2.0, shift=rng.normal(size=3))
            found_motion, found_eddy = split_phase_encoding(eddy @ motion, direction)
            assert np.allclose(found_motion, motion, atol=1e-12)
            assert np.allclose(found_eddy, eddy, atol=1e-12)


@pytest.mark.parametrize("exponent", [0.5, 1.0])
@pytest.mark.parametrize("scheme", [_balanced, _half_sphere, _dsi])
def test_from_slopes_recovers_the_matrix_and_exponent(scheme, exponent):
    rng = np.random.default_rng(2)
    table = scheme(rng)
    truth = _truth(rng, exponent)

    found = EddyTensor.from_slopes(truth.slopes(table), table)

    assert abs(found.exponent - exponent) < 1e-8
    assert np.allclose(found.rescaled(1000.0).matrix, truth.matrix, atol=1e-10)
    weighted = EddyTensor.from_slopes(truth.slopes(table), table, weights=rng.random(len(table)))
    assert abs(weighted.exponent - exponent) < 1e-8


def test_from_slopes_leaves_out_a_slope_every_volume_shares():
    """A shared slope stays out of C when the b-vectors sum to zero, and leaks otherwise."""
    rng = np.random.default_rng(3)
    shared = np.array([0.004, -0.006, 0.005])
    truth = _truth(rng, 0.5)

    balanced = _balanced(rng)
    found = EddyTensor.from_slopes(truth.slopes(balanced) + shared, balanced, exponent=0.5)
    assert np.allclose(found.rescaled(1000.0).matrix, truth.matrix, atol=1e-10)

    half = _half_sphere(rng)
    leaked = EddyTensor.from_slopes(truth.slopes(half) + shared, half, exponent=0.5)
    assert not np.allclose(leaked.rescaled(1000.0).matrix, truth.matrix, atol=1e-4)


def test_one_b_value_holds_the_exponent():
    rng = np.random.default_rng(4)
    table = _balanced(rng)
    table[:, 3] = 1000.0
    truth = _truth(rng, DEFAULT_EXPONENT)

    with pytest.warns(UserWarning, match="the same b-value"):
        found = EddyTensor.from_slopes(truth.slopes(table), table)

    assert found.exponent == DEFAULT_EXPONENT
    assert np.allclose(found.rescaled(1000.0).matrix, truth.matrix)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("plane", SPAN_ERROR_MSG),
        ("zero", BVALUE_ERROR_MSG),
        ("columns", TABLE_ERROR_MSG),
        ("slopes", SLOPES_ERROR_MSG),
    ],
)
def test_from_slopes_validates_its_inputs(change, message):
    rng = np.random.default_rng(5)
    table = _balanced(rng)
    slopes = _truth(rng, 0.5).slopes(table)
    if change == "plane":
        table[:, 2] = 0.0
    elif change == "zero":
        table[0, 3] = 0.0
    elif change == "columns":
        table = table[:, :3]
    else:
        slopes = slopes[:-1]
    with pytest.raises(ValueError, match=re.escape(message)):
        EddyTensor.from_slopes(slopes, table)


def test_the_model_validates_its_parameters():
    with pytest.raises(ValueError, match=re.escape(MATRIX_ERROR_MSG)):
        EddyTensor(np.eye(2))
    with pytest.raises(ValueError, match=re.escape(B_REF_ERROR_MSG)):
        EddyTensor(np.eye(3), b_ref=0.0)
    assert EddyTensor(np.eye(3)) == EddyTensor(np.eye(3))


def test_a_segmented_tensor_gives_each_segment_its_own_matrix():
    rng = np.random.default_rng(13)
    tensor = _segmented(rng)
    table = _balanced(rng)
    direction = np.array([0.0, 1.0, 0.0])

    slopes = tensor.slopes(table)

    for k, bval in enumerate(SHELLS):
        chosen = table[:, 3] == bval
        assert np.allclose(slopes[chosen], tensor.parts[k].slopes(table[chosen]))
    assert np.allclose(field_slopes(tensor.fields(table, direction), direction), slopes)
    # A b-value on an edge opens the next segment
    assert tensor.segments([1499.0, 1500.0, 2500.0, 9000.0]).tolist() == [0, 1, 2, 2]
    # Segments without volumes leave the slopes of the others
    first = table[table[:, 3] == SHELLS[0]]
    assert np.allclose(tensor.slopes(first), tensor.parts[0].slopes(first))


@pytest.mark.parametrize("edges", [[], [0.0, 1000.0], [2000.0, 1000.0], [1000.0, 1000.0]])
def test_segment_edges_are_positive_and_increasing(edges):
    with pytest.raises(ValueError, match=re.escape(EDGES_ERROR_MSG)):
        SegmentedEddyTensor(edges, [EddyTensor(np.eye(3))] * (len(edges) + 1))
    with pytest.raises(ValueError, match=re.escape(EDGES_ERROR_MSG)):
        GEM(edges=edges)


def test_a_segmented_tensor_needs_a_tensor_for_each_segment():
    with pytest.raises(ValueError, match="2 for 2 edges"):
        SegmentedEddyTensor(EDGES, [EddyTensor(np.eye(3))] * 2)


@pytest.mark.parametrize(
    "linear",
    [
        np.diag([2.0, 2.0, 2.0]),
        np.diag([-1.25, -1.25, 2.5]),
        Rotation.from_rotvec([0.2, -0.3, 0.1]).as_matrix() @ np.diag([1.5, 2.0, 2.5]),
    ],
)
@pytest.mark.parametrize("shape", [(5, 6, 7), (64, 64, 41), (2, 3, 4, 10)])
def test_the_centre_of_the_field_of_view_is_the_middle_of_its_extent(linear, shape):
    """The middle of the extent, from index -0.5 to n - 0.5 on each axis, odd or even."""
    affine = np.eye(4)
    affine[:3, :3], affine[:3, 3] = linear, [-30.0, 12.5, 4.0]
    corners = np.array(list(itertools.product(*[(-0.5, n - 0.5) for n in shape[:3]])), dtype=float)
    world = corners @ affine[:3, :3].T + affine[:3, 3]

    assert np.allclose(field_of_view_centre(affine, shape), world.mean(axis=0))


# The cost and its derivative


def _quadratic(rng: np.random.Generator, count: int) -> Callable:
    """A smooth stand-in for every volume's metric, with its exact derivative."""
    linear0, offset0 = rng.normal(size=(count, 3, 3)), rng.normal(size=(count, 3))
    weights = rng.random((count, 12)) + 0.5

    def evaluate(linear, offset):
        residual = np.c_[(linear - linear0).reshape(count, 9), offset - offset0]
        values = np.sum(weights * np.sin(residual) ** 2, axis=1)
        gradient = weights * np.sin(2 * residual)
        return values, gradient[:, :9].reshape(count, 3, 3), gradient[:, 9:]

    return evaluate


def _central(cost, theta: np.ndarray, step: float) -> np.ndarray:
    return np.array(
        [
            (cost(theta + step * e)[0] - cost(theta - step * e)[0]) / (2 * step)
            for e in np.eye(len(theta))
        ]
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_chain_rule_gives_the_derivative_of_the_cost(sign):
    """From each volume's derivative, with respect to the inverse mapping its metric reads
    the target through, to C and the exponent, with the zero point off the grid's centre."""
    rng = np.random.default_rng(6)
    table = _balanced(rng)
    motions = np.stack([_motion(degrees=3.0, shift=rng.normal(size=3)) for _ in table])
    problem = _Problem(
        table,
        b_ref=1500.0,
        motions=motions,
        zero=np.array([12.0, 50.0, 20.0]),
        radius=25.0,
        axis=1,
        sign=sign,
        rotation=Rotation.random(random_state=6).as_matrix(),
        evaluate=_quadratic(rng, len(table)),
    )
    theta = problem.pack(rng.normal(scale=0.01, size=(3, 3)), 0.7)

    _, derivative = problem.cost(theta)

    assert np.allclose(derivative, _central(problem.cost, theta, 1e-6), rtol=1e-6, atol=1e-8)


def test_the_mappings_are_the_model_in_the_voxel_frame():
    """Each voxel-frame mapping is the head motion, then the field, zero at the zero point."""
    rng = np.random.default_rng(7)
    table = _balanced(rng)
    motions = np.stack([_motion(degrees=3.0, shift=rng.normal(size=3)) for _ in table])
    zero = np.array([12.0, 50.0, 20.0])
    problem = _Problem(table, 1000.0, motions, zero, 25.0, 2, -1.0, np.eye(3))
    tensor = _truth(rng, 0.5)

    mappings = problem.mappings(problem.pack(tensor.matrix, 0.5))

    u = np.array([0.0, 0.0, -1.0])  # "k-" in an identity frame
    fields = _about(tensor.fields(table, u), zero)
    assert np.allclose(mappings, fields @ motions)
    assert np.allclose(fields @ np.r_[zero, 1.0], np.r_[zero, 1.0])  # zero at the zero point


# The fit on images (ITK)


def _images(
    exponent: float = 1.0,
    phase_encoding: str = "j-",
    shared: np.ndarray | None = None,
    zero: np.ndarray = ZERO,
    segmented: bool = False,
    seed: int = 8,
):
    """Volumes moved by known head motion and known fields, all zero at ``zero``."""
    rng = np.random.default_rng(seed)
    data, mask = _volume()
    affine = _off_centre()
    u = phase_encoding_vector(phase_encoding, affine)
    table = _balanced(rng)
    truth = _segmented(rng) if segmented else _truth(rng, exponent)
    fields = _about(truth.fields(table, u), zero)
    motions = np.stack(
        [_motion(degrees=rng.uniform(0.0, 2.0), shift=rng.normal(size=3)) for _ in table]
    )
    mappings = fields @ motions
    if shared is not None:
        mappings = _about(_field(u, shared)[np.newaxis], zero)[0] @ mappings
    samples = np.stack([_move(data, affine, mapping) for mapping in mappings])
    return SimpleNamespace(
        data=data,
        mask=mask,
        affine=affine,
        u=u,
        table=table,
        truth=truth,
        fields=fields,
        motions=motions,
        mappings=mappings,
        samples=samples,
    )


def _fitted(sim, phase_encoding: str = "j-", **kwargs) -> GEM:
    fit = GEM(phase_encoding=phase_encoding, num_threads=1, clip="none", **kwargs)
    for index, (sample, motion) in enumerate(zip(sim.samples, sim.motions, strict=True)):
        fit.add(index, sim.data, sample, sim.affine, sim.mask, motion)
    return fit


def _voxel_zero(affine: np.ndarray, zero: np.ndarray = ZERO) -> np.ndarray:
    """A world point in the grid's voxel frame (see the backend's ``_frame``)."""
    return (np.linalg.inv(_frame(affine)[0]) @ np.r_[zero, 1.0])[:3]


def _mapping_errors(fit: GEM, sim) -> np.ndarray:
    """Each volume's mean displacement error (mm, in the mask) of the whole mapping."""
    return np.array(
        [
            _error(sim.mask, sim.affine, eddy @ motion, sim.mappings[index])
            for index, (motion, eddy) in sorted(fit.mappings().items())
        ]
    )


@SKIP_ELASTIX
@pytest.mark.parametrize(("exponent", "phase_encoding"), [(0.5, "k"), (1.0, "j-")])
def test_one_model_recovers_the_field_from_images(exponent, phase_encoding):
    sim = _images(exponent, phase_encoding)
    fit = _fitted(sim, phase_encoding, zero_point=ZERO)

    found = fit.fit(sim.table)

    assert isinstance(found, EddyTensor)
    assert abs(found.exponent - exponent) < 0.05
    error = np.abs(found.rescaled(1000.0).matrix - sim.truth.matrix).max()
    assert error < 0.05 * np.abs(sim.truth.matrix).max()
    for index, (motion, eddy) in fit.mappings().items():
        assert np.allclose(eddy, found.fields(sim.table[[index]], sim.u)[0])
        assert np.allclose(motion[:3, :3], sim.motions[index][:3, :3])  # rotations held
    assert _mapping_errors(fit, sim).max() < 0.05
    assert fit.zero_point is not None and np.allclose(fit.zero_point, ZERO)
    assert len(fit.evaluations) == 1 and len(fit.evaluations[0]) == 2
    assert min(fit.evaluations[0]) > 0 and len(fit.messages[0]) == 2
    # Each stage ends on its derivative, not on scipy's relative-reduction test; the last
    # converges (with ITK's derivative, it stalled on "j-": #790)
    assert all(stop.outcome in ("converged", "stalled") for stop in fit.stops[0])
    assert fit.stops[0][-1].outcome == "converged"
    assert all(stop.iterations > 0 and stop.seconds > 0 for stop in fit.stops[0])


@SKIP_ELASTIX
def test_a_stage_that_reaches_its_cap_stops_with_a_warning():
    """A stage that reaches its cap ends capped, and says so."""
    sim = _images()
    fit = _fitted(sim, zero_point=ZERO, max_iterations=1)

    with pytest.warns(UserWarning, match="reached its cap of 1 iterations") as caught:
        fit.fit(sim.table)

    capped = [w for w in caught if "reached its cap" in str(w.message)]
    assert len(capped) == 2  # one for each stage
    for stop in fit.stops[0]:
        assert stop.outcome == "capped" and stop.iterations == 1
        assert stop.gradient > fit.tolerance


@SKIP_ELASTIX
def test_a_matrix_for_each_segment_recovers_each_shells_field():
    sim = _images(segmented=True)
    fit = _fitted(sim, edges=EDGES, zero_point=ZERO)

    found = fit.fit(sim.table)

    assert isinstance(found, SegmentedEddyTensor) and found.edges == EDGES
    for part, truth in zip(found.parts, sim.truth.parts, strict=True):
        assert part.exponent == DEFAULT_EXPONENT and part.b_ref == pytest.approx(truth.b_ref)
        assert np.abs(part.matrix - truth.matrix).max() < 0.05 * np.abs(truth.matrix).max()
    assert _mapping_errors(fit, sim).max() < 0.05
    assert len(fit.evaluations) == len(SHELLS)
    # The held exponent does not keep a stage from ending on its derivative
    assert all(stop.outcome != "capped" for part in fit.stops for stop in part)


@SKIP_ELASTIX
def test_a_model_fitted_on_one_shell_gives_every_volume_its_field():
    """Fitted on the lowest shell with the exponent held, the model gives the others theirs."""
    sim = _images(exponent=1.0)
    fit = _fitted(sim, exponent=1.0, fit_range=(0.0, 1500.0), zero_point=ZERO)

    found = fit.fit(sim.table)

    assert isinstance(found, EddyTensor) and found.exponent == 1.0
    assert found.b_ref == pytest.approx(1000.0)  # the geometric mean of the range's b-values
    assert np.abs(found.matrix - sim.truth.matrix).max() < 0.05 * np.abs(sim.truth.matrix).max()
    assert len(fit.evaluations) == 1  # one registration, of the lowest shell's volumes
    mappings = fit.mappings()
    assert sorted(mappings) == list(range(len(sim.table)))
    outside = np.flatnonzero(sim.table[:, 3] >= 1500.0)
    fields = _about(found.fields(sim.table[outside], sim.u), ZERO)
    for index, field in zip(outside, fields, strict=True):
        motion, eddy = mappings[int(index)]
        assert np.allclose(eddy, found.fields(sim.table[[index]], sim.u)[0])
        assert np.allclose(eddy @ motion, field @ sim.motions[index])  # the model's mapping
    assert _mapping_errors(fit, sim).max() < 0.1


@SKIP_ELASTIX
def test_the_zero_point_given_is_the_one_fitted():
    """Data whose fields are zero 13 mm from the centre: the fit about the centre misses."""
    sim = _images()

    given = _fitted(sim, zero_point=ZERO)
    given.fit(sim.table)
    centred = _fitted(sim)
    centred.fit(sim.table)

    assert centred.zero_point is not None
    assert np.allclose(centred.zero_point, field_of_view_centre(sim.affine, sim.data.shape))
    assert np.median(_mapping_errors(centred, sim)) > 2 * np.median(_mapping_errors(given, sim))


@SKIP_ELASTIX
def test_the_zero_point_defaults_to_the_centre_of_the_field_of_view():
    centre = field_of_view_centre(_off_centre(), _volume()[0].shape)
    sim = _images(zero=centre)
    fit = _fitted(sim)

    fit.fit(sim.table)

    assert fit.zero_point is not None and np.allclose(fit.zero_point, centre)
    assert _mapping_errors(fit, sim).max() < 0.05


@SKIP_ELASTIX
def test_the_fit_leaves_out_most_of_a_stretch_every_volume_shares():
    """
    A stretch shared by every volume, on top of the field, mostly stays out of the fields.

    The model has no parameter for it: on slopes, the b-vectors of each shell cancel it
    exactly (see the test of :meth:`EddyTensor.from_slopes`), whereas a registration of each
    volume alone takes all of it. On images, the volumes of an antipodal pair weigh a little
    differently in the metric, so some of it reaches each volume's mapping: a few percent of
    the stretch's displacement in a typical volume, and up to about a third in the worst of
    a draw, which varies several-fold from draw to draw (#776). The leak is measured as the
    other tests measure the mappings (mean displacement in the mask, mm), over three draws,
    and the limits are where a model that takes the stretch, as a registration of each
    volume alone does, fails: they guard the model's structure, not its accuracy.
    """
    shared = np.array([0.01, -0.015, 0.012])
    shares = []
    for seed in (8, 9, 10):
        sim = _images(shared=shared, seed=seed)
        fit = _fitted(sim, zero_point=ZERO)
        found = fit.fit(sim.table)

        assert isinstance(found, EddyTensor)
        assert abs(found.exponent - 1.0) < 0.05
        without = sim.fields @ sim.motions  # the truth GEM's model can express
        shares.append(
            [
                _error(sim.mask, sim.affine, eddy @ motion, without[index])
                / _error(sim.mask, sim.affine, sim.mappings[index], without[index])
                for index, (motion, eddy) in sorted(fit.mappings().items())
            ]
        )
    assert np.mean(np.median(shares, axis=1)) < 0.25
    assert np.max(shares) < 0.5


@SKIP_ELASTIX
def test_the_fit_holds_the_exponent_given():
    sim = _images()
    fit = _fitted(sim, exponent=0.8, b_ref=1000.0, zero_point=ZERO)

    found = fit.fit(sim.table)

    assert isinstance(found, EddyTensor) and found.exponent == 0.8 and found.b_ref == 1000.0
    segmented = _fitted(sim, exponent=1.0, edges=EDGES, zero_point=ZERO).fit(sim.table)
    assert isinstance(segmented, SegmentedEddyTensor)
    assert [part.exponent for part in segmented.parts] == [1.0] * len(SHELLS)


@SKIP_ELASTIX
def test_one_b_value_holds_the_exponent_of_the_fit():
    sim = _images()
    sim.table[:, 3] = 1000.0
    fit = _fitted(sim, zero_point=ZERO)

    with pytest.warns(UserWarning, match="the same b-value"):
        found = fit.fit(sim.table)

    assert isinstance(found, EddyTensor) and found.exponent == DEFAULT_EXPONENT


def _cosine_and_ratio(derivative: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    norm = np.linalg.norm(expected)
    return derivative @ expected / (np.linalg.norm(derivative) * norm), np.linalg.norm(
        derivative
    ) / norm


@SKIP_ELASTIX
@pytest.mark.parametrize("number", [0, 1], ids=["mattes", "correlation"])
def test_the_derivative_is_the_slope_of_the_cost(number):
    sim = _images()
    fit = _fitted(sim)
    problem = fit._problem(fit.indices, sim.table, 2000.0, _voxel_zero(sim.affine), number)
    theta = problem.pack(0.5 * sim.truth.matrix, 0.8)

    _, derivative = problem.cost(theta)

    cosine, ratio = _cosine_and_ratio(derivative, _central(problem.cost, theta, 1e-3))
    assert cosine > 0.999 and abs(ratio - 1) < 0.01


@SKIP_ELASTIX
@pytest.mark.parametrize(
    "derivative",
    [
        "exact",
        pytest.param(
            "itk",
            marks=pytest.mark.xfail(
                raises=AssertionError,
                strict=True,
                reason="ITK's slope of the moving image misleads near the minimum",
            ),
        ),
    ],
)
def test_the_derivative_is_the_slope_of_the_cost_near_its_minimum(derivative):
    """
    Near the minimum of the Mattes stage, the derivative still has the cost's slope; ITK's,
    with the moving image's slope by central differences, does not (#790).
    """
    sim = _images()
    fit = _fitted(sim)
    problem = fit._problem(fit.indices, sim.table, 2000.0, _voxel_zero(sim.affine), 0)
    exact = problem.evaluate
    assert isinstance(exact, ImageMetrics) and fit._grid is not None
    start = problem.pack(sim.truth.rescaled(2000.0).matrix, sim.truth.exponent)
    found = minimize(
        problem.cost,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 0.0, "gtol": fit.tolerance * len(fit.indices)},
    )
    assert found.success
    shift = np.random.default_rng(11).normal(size=10)
    theta = found.x + 0.02 * shift / np.linalg.norm(shift)
    if derivative == "itk":
        affine, _, box = fit._grid
        spacing = _frame(affine)[1]
        problem.evaluate = _ITKMetrics(
            fit.settings["stages"][0],
            [fit._samples[index] for index in fit.indices],
            [fit._targets[index] for index in fit.indices],
            spacing,
            np.array([part.start for part in box]) * spacing,
            exact.points,
        )

    _, gradient = problem.cost(theta)

    cosine, ratio = _cosine_and_ratio(gradient, _central(problem.cost, theta, 1e-4))
    assert cosine > 0.999 and abs(ratio - 1) < 0.01


@SKIP_ELASTIX
def test_the_cost_does_not_depend_on_the_threads():
    """The metric's blocks run on threads, and the fit ends where it does on one thread."""
    sim = _images()
    found = []
    for threads in (1, 3):
        fit = _fitted(sim, zero_point=ZERO)
        fit.num_threads = threads
        if threads > 1:  # the correlation stage has blocks for the threads to share
            problem = fit._problem(fit.indices, sim.table, 2000.0, _voxel_zero(sim.affine), 1)
            assert isinstance(problem.evaluate, ImageMetrics)
            assert len(problem.evaluate._blocks) > 1
        tensor = fit.fit(sim.table)
        assert isinstance(tensor, EddyTensor)
        found.append((tensor, fit.evaluations))

    assert np.array_equal(found[0][0].matrix, found[1][0].matrix)
    assert found[0][0].exponent == found[1][0].exponent and found[0][1] == found[1][1]


@SKIP_ELASTIX
def test_keeping_the_mask_box_leaves_the_correlation_unchanged():
    sim = _images()
    zero = _voxel_zero(sim.affine)
    theta = None
    values = []
    for margin in (8.0, 1000.0):  # the mask's box and 4 voxels, and the whole grid
        fit = _fitted(sim, margin=margin)
        kept = fit._samples[0].shape
        problem = fit._problem(fit.indices, sim.table, 2000.0, zero, 1)
        del fit  # the stage's metrics hold the arrays they view
        if theta is None:
            assert np.all(np.array(kept) < np.array(sim.data.shape))
            theta = problem.pack(sim.truth.matrix, 1.0)
        values.append(problem.cost(theta)[0])
    assert values[0] == pytest.approx(values[1], rel=1e-6)


@SKIP_ELASTIX
def test_the_fit_prepares_the_images_as_the_backend_does():
    """
    The sample is smoothed with the cubic B-spline, then both images are clipped to the
    smoothed sample's window, winsorized and histogram-matched, as by the backend.
    """
    import itk

    from nifreeze.data.filtering import robust_window
    from nifreeze.registration.gem import _bspline_smooth, get_settings
    from nifreeze.registration.itk_backend import _matched, _prepare, _voxel_image

    sim = _images()
    settings = get_settings() | {"use_histogram_matching": True}
    fit = GEM(settings, phase_encoding="j-", num_threads=1, margin=1000.0)
    sample = sim.samples[0]

    fit.add(0, sim.data, sample, sim.affine, sim.mask, sim.motions[0])

    smoothed = _bspline_smooth(sample)
    window = robust_window(smoothed, sim.mask)
    target, prepared = _prepare(sim.data, smoothed, window, "both", settings)
    spacing = np.linalg.norm(sim.affine[:3, :3], axis=0)
    matched = _matched(_voxel_image(prepared, spacing), _voxel_image(target, spacing))
    assert np.array_equal(fit._targets[0], target.transpose(2, 1, 0))
    assert np.array_equal(fit._samples[0], itk.array_from_image(matched))
    with pytest.warns(UserWarning, match="without clipping"):
        fit.add(1, sim.data, np.zeros_like(sample), sim.affine, sim.mask)


def test_a_stage_draws_its_points_at_the_centres_of_its_voxels():
    data, mask = _volume()
    fit = GEM(phase_encoding="j", clip="none")
    affine = _off_centre()
    fit.add(0, data, data, affine, mask)
    spacing = _frame(affine)[1]
    stage = {"metric": "correlation"}

    every = fit._points(stage | {"sampling": "none", "shrink_factor": 2}, 0, mask)
    share = fit._points(stage | {"sampling": "regular", "sampling_percentage": 0.1}, 0, mask)
    count = fit._points(stage | {"sampling": "random", "samples": 500}, 0, mask)

    assert len(every) == np.sum(np.all(np.argwhere(mask) % 2 == 0, axis=1))
    assert len(share) == round(0.1 * mask.sum())
    assert len(count) == 500
    again = fit._points(stage | {"sampling": "random", "samples": 500}, 0, mask)
    assert np.array_equal(count, again)
    for points, shrink in ((every, 2), (share, 1), (count, 1)):
        index = points / spacing - (shrink - 1) / 2  # no offset within the voxel
        assert np.allclose(index, np.round(index))
        assert mask[tuple(np.round(index).astype(int).T)].all()


def _moved_mask(mask: np.ndarray, affine: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """The mask where a volume moved by ``motion`` shows it, voxel by voxel (nearest)."""
    index = np.indices(mask.shape).reshape(3, -1).T
    world = np.c_[index, np.ones(len(index))] @ affine.T
    found = np.round((world @ np.linalg.inv(motion).T @ np.linalg.inv(affine).T)[:, :3])
    inside = np.all((found >= 0) & (found < mask.shape), axis=1)
    moved = np.zeros(len(index), dtype=bool)
    moved[inside] = mask[tuple(found[inside].astype(int).T)]
    return moved.reshape(mask.shape)


def test_the_points_come_from_the_masks_moved_by_head_motion():
    """The union of the mask moved into each volume, dilated by two voxels, in the box."""
    from scipy.ndimage import binary_dilation
    from skimage.morphology import ball

    rng = np.random.default_rng(12)
    data, mask = _volume()
    affine = _off_centre()
    motions = [
        _motion(degrees=rng.uniform(1.0, 3.0), shift=rng.normal(scale=3.0, size=3))
        for _ in range(4)
    ]
    fit = GEM(phase_encoding="j", clip="none", margin=4.0)  # a box the moved masks leave
    for index, motion in enumerate(motions):
        fit.add(index, data, data, affine, mask, motion)

    union = fit._union()

    assert fit._grid is not None
    box = fit._grid[2]
    moved = [_moved_mask(mask, affine, motion) for motion in motions]
    expected = np.zeros_like(mask)
    expected[box] = binary_dilation(np.any(moved, axis=0), structure=ball(2))[box]
    assert np.mean(union != expected) < 1e-3  # a voxel or so where rounding ties
    assert not union[tuple(slice(0, part.start) for part in box)].any()  # within the box
    for each in moved:  # every moved mask is covered, where the box keeps it
        assert not (each[box] & ~union[box]).any()
    assert union.sum() > mask.sum()


@SKIP_ELASTIX
@pytest.mark.parametrize("number", [0, 1])
def test_each_stage_reads_the_sample_at_its_voxels(number):
    """Every point falls on a voxel centre of the stage's sample, so none is interpolated."""
    sim = _images()
    fit = _fitted(sim)
    problem = fit._problem(fit.indices, sim.table, 2000.0, _voxel_zero(sim.affine), number)
    points = fit._points(fit.settings["stages"][number], number, fit._union())
    metric = problem.evaluate
    assert isinstance(metric, ImageMetrics)

    # The stage's sample is on the metric's grid
    index = (metric.points - metric.origin[:, np.newaxis]) / metric.spacing[:, np.newaxis]

    assert metric.points.shape[1] == len(points)
    assert np.allclose(index, np.round(index), atol=1e-4)


def test_gem_reads_its_own_settings():
    """GEM's section has no stage smoothing; ITK's backend keeps its own."""
    from nifreeze.registration.base import AFFINE, RIGID
    from nifreeze.registration.gem import get_settings
    from nifreeze.registration.itk_backend import get_settings as itk_settings

    settings = get_settings()

    assert [stage["metric"] for stage in settings["stages"]] == ["mattes", "correlation"]
    assert not any("smoothing_sigma" in stage for stage in settings["stages"])
    assert itk_settings(AFFINE)["stages"][0]["smoothing_sigma"] == 1.0
    stage = {"metric": "mattes"}
    for bad, message in (
        ({"stages": [stage | {"smoothing_sigma": 1.0}]}, "Unknown GEM settings"),
        ({"stages": [stage | {"iterations": 10}]}, "Unknown GEM settings"),
        ({"stages": [stage | {"learning_rate": 0.1}]}, "Unknown GEM settings"),
        ({"stages": []}, "at least one stage"),
        ({"stages": [stage | {"metric": "ncc"}]}, "Unknown GEM metric"),
        ({"stages": [stage | {"samples": 10, "sampling_percentage": 0.1}]}, "not both"),
    ):
        with pytest.raises(ValueError, match=message):
            get_settings(bad)
    with pytest.raises(ValueError, match="has no settings for gem"):
        GEM(RIGID)


def test_the_fit_validates_its_inputs():
    data, mask = _volume()
    affine = _off_centre()
    table = _balanced(np.random.default_rng(10))
    with pytest.raises(ValueError, match=NOTHING_ADDED_ERROR_MSG):
        GEM(phase_encoding="j").fit(table)
    with pytest.raises(ValueError, match=re.escape(NOT_FITTED_ERROR_MSG)):
        GEM(phase_encoding="j").mappings()
    with pytest.raises(ValueError, match=re.escape(EDGES_B_REF_ERROR_MSG)):
        GEM(edges=EDGES, b_ref=1000.0)
    with pytest.raises(ValueError, match=re.escape(FIT_RANGE_EDGES_ERROR_MSG)):
        GEM(edges=EDGES, fit_range=(0.0, 1500.0))
    for bad in ((1500.0, 1000.0), (-1.0, 1500.0), (1000.0, 1000.0), (0.0, 1000.0, 2000.0)):
        with pytest.raises(ValueError, match=re.escape(FIT_RANGE_ERROR_MSG)):
            GEM(fit_range=bad)

    fit = GEM(clip="none")
    fit.add(0, data, data, affine, mask)
    with pytest.raises(ValueError, match=re.escape(NO_PHASE_ENCODING_ERROR_MSG)):
        fit.fit(table)
    fit.phase_encoding = "j"
    with pytest.raises(ValueError, match="has 0 rows"):
        fit.fit(table[:0])
    zero = table.copy()
    zero[0, 3] = 0.0
    with pytest.raises(ValueError, match=re.escape(BVALUE_ERROR_MSG)):
        fit.fit(zero)
    with pytest.raises(ValueError, match="grid and mask"):
        fit.add(1, data, data, 2 * affine, mask)
    with pytest.raises(ValueError, match="grid and mask"):
        fit.add(1, data, data, affine, ~mask)

    segmented = GEM(phase_encoding="j", clip="none", edges=EDGES)
    for index in range(len(table)):
        segmented.add(index, data, data, affine, mask)
    middle = table.copy()
    middle[middle[:, 3] == 2000.0, 3] = 1000.0
    with pytest.raises(ValueError, match=r"segment 1 of the edges \(1500.0, 2500.0\)"):
        segmented.fit(middle)

    ranged = GEM(phase_encoding="j", clip="none", fit_range=(4000.0, 5000.0))
    ranged.add(0, data, data, affine, mask)
    with pytest.raises(ValueError, match=re.escape("in the fit range [4000, 5000)")):
        ranged.fit(table)


@SKIP_ELASTIX
def test_a_stage_image_with_one_intensity_names_its_volume():
    """Mattes mutual information has no bins for it (ITK's metric gave NaN)."""
    data, mask = _volume()
    table = _balanced(np.random.default_rng(10))
    fit = GEM(phase_encoding="j", clip="none")
    for index in range(len(table)):
        fit.add(index, data, np.zeros_like(data) if index == 4 else data, _off_centre(), mask)

    message = NO_RANGE_ERROR_MSG.format(index=4, image="sample", stage=1)
    with pytest.raises(ValueError, match=re.escape(message)):
        fit.fit(table)


# The eddy-current pass (#750)


def _dwi(sim, phase_encoding: str = "j-", motion: bool = True) -> DWI:
    dwi = DWI(
        dataobj=sim.samples,
        affine=sim.affine,
        brainmask=sim.mask,
        bzero=sim.data,
        gradients=sim.table,
        phase_encoding=phase_encoding,
    )
    if motion:
        dwi.motion = sim.motions.copy()
    return dwi


@SKIP_ELASTIX
def test_the_eddy_pass_fits_one_field_for_every_volume():
    """Through the estimator: each volume's field, and its head motion's rotation kept."""
    sim = _images()
    dwi = _dwi(sim)
    fit = GEM(clip="none", zero_point=ZERO)

    Estimator("trivial", estimates="eddy", backend=fit).run(dwi, n_jobs=1, omp_nthreads=1)

    assert fit.phase_encoding == "j-" and fit.num_threads == 1  # the dataset's and the run's
    assert isinstance(fit.tensor, EddyTensor) and abs(fit.tensor.exponent - 1.0) < 0.05
    assert dwi.motion is not None and dwi.eddy is not None
    assert np.allclose(dwi.motion[:, :3, :3], sim.motions[:, :3, :3])
    assert np.abs(dwi.eddy[:, :3, :3] - sim.fields[:, :3, :3]).max() < 2e-3
    for index, mapping in enumerate(sim.mappings):
        assert _error(sim.mask, sim.affine, dwi.get_transform(index), mapping) < 0.05


@SKIP_ELASTIX
def test_the_estimator_builds_gem_by_name():
    """``backend="gem"`` builds GEM for the run, from its settings, as an instance of them."""
    sim = _images()
    named, given = _dwi(sim), _dwi(sim)

    Estimator("trivial", estimates="eddy", backend="gem", clip="none").run(
        named, n_jobs=1, omp_nthreads=1
    )
    Estimator("trivial", estimates="eddy", backend=GEM(clip="none")).run(
        given, n_jobs=1, omp_nthreads=1
    )

    assert named.eddy is not None and given.eddy is not None
    assert named.motion is not None and given.motion is not None
    assert np.array_equal(named.eddy, given.eddy)
    assert np.array_equal(named.motion, given.motion)


@SKIP_ELASTIX
@pytest.mark.parametrize("passes", [2, 3])
def test_cascaded_passes_count_the_shift_along_phase_encoding_once(passes):
    """
    Each pass after the first factors the field of the pass before, zero at the zero
    point, out of each volume's mapping, and fits from the head motion that remains: its
    shift along phase encoding is the field's, however many passes come before it.
    """
    sim = _images()
    dwi = _dwi(sim)
    chain = None
    for _ in range(passes):
        chain = Estimator(
            "trivial",
            estimates="eddy",
            backend=GEM(clip="none", zero_point=ZERO),
            prev=chain,
        )

    assert chain is not None
    chain.run(dwi, n_jobs=1, omp_nthreads=1)

    assert dwi.motion is not None and dwi.eddy is not None
    assert np.abs(dwi.eddy[:, :3, :3] - sim.fields[:, :3, :3]).max() < 2e-3
    for index, mapping in enumerate(sim.mappings):
        assert _error(sim.mask, sim.affine, dwi.get_transform(index), mapping) < 0.05


@SKIP_ELASTIX
def test_the_eddy_pass_realigns_the_view_once_fitted():
    """
    With the instant update, the pass predicts from the view as it found it, and the view
    is realigned with the fitted mappings; the fit keeps the settings it was given.
    """
    sim = _images()
    dwi = _dwi(sim, motion=False)
    views: dict = {}
    fit = GEM(phase_encoding="j-", num_threads=2, clip="none", edges=EDGES, zero_point=ZERO)

    Estimator("avg", estimates="eddy", backend=fit).run(
        dwi, n_jobs=1, omp_nthreads=1, realigned=views
    )

    assert fit.num_threads == 2 and isinstance(fit.tensor, SegmentedEddyTensor)
    assert dwi.motion is not None and dwi.eddy is not None
    assert np.allclose(views[id(dwi)].dataobj, dwi.realigned().dataobj, atol=1e-4)


@pytest.mark.parametrize("backend", [GEM(), "gem", "GEM"], ids=["instance", "name", "upper"])
def test_gem_estimates_only_the_eddy_currents(backend):
    sim = SimpleNamespace(
        samples=np.zeros((18, 6, 6, 4), dtype="float32"),
        affine=np.diag([2.0, 2.0, 2.0, 1.0]),
        mask=np.ones((6, 6, 4), dtype=bool),
        data=np.zeros((6, 6, 4), dtype="float32"),
        table=_balanced(np.random.default_rng(11)),
        motions=np.repeat(np.eye(4)[np.newaxis], 18, axis=0),
    )
    message = GEM_ESTIMATES_ERROR_MSG.format(field="motion")
    with pytest.raises(ValueError, match=re.escape(message)):
        Estimator("trivial", backend=backend).run(_dwi(sim, "j"))
