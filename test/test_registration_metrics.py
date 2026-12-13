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
"""ITK's Mattes mutual information and correlation, with the exact derivative of their value
(#790): the value as ITK computes it, and a derivative that is the value's own."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import ndimage
from test_registration_conventions import SKIP_ELASTIX, _motion, _move, _volume

from nifreeze.registration.gem import _itk_image, _stage_array, _stage_image
from nifreeze.registration.itk_backend import get_settings
from nifreeze.registration.metrics import (
    BINS_ERROR_MSG,
    KIND_ERROR_MSG,
    METRICS,
    NO_POINTS_ERROR_MSG,
    NO_VALID_POINTS_VALUE,
    PADDING,
    PAIRS_ERROR_MSG,
    SHAPE_ERROR_MSG,
    ImageMetrics,
    NoRangeError,
    _correlation,
    _mattes,
    linear_interpolation,
)

SPACING = np.array([1.5, 2.0, 2.5])
"""A voxel size (mm) along i, j and k."""
ORIGIN = np.array([-3.0, 5.0, 1.0])
"""Where the first voxel lies (mm)."""


class _ITKMetrics:
    """
    ITK's metric for each pair of images, as GEM evaluated them before #790: its value, and
    its derivative with the moving image's slope by central differences.
    """

    def __init__(self, stage, fixed, moving, spacing, origin, points):
        import itk

        sigma = float(stage.get("smoothing_sigma", 0.0))
        shrink = int(stage.get("shrink_factor", 1))
        pointset = itk.PointSet[itk.F, 3].New()
        for n, point in enumerate(np.asarray(points).T):
            pointset.SetPoint(n, itk.Point[itk.F, 3](point.tolist()))
        self.arrays = (fixed, moving)  # the stage images may only view them
        self.metrics, self.transforms, self.images = [], [], []
        for pair in zip(fixed, moving, strict=True):
            images = [
                _stage_image(_itk_image(values, spacing, origin), sigma, shrink) for values in pair
            ]
            kind = type(images[0])
            if stage["metric"] == "mattes":
                metric = itk.MattesMutualInformationImageToImageMetricv4[kind, kind].New()
                metric.SetNumberOfHistogramBins(int(stage.get("bins", 32)))
            else:
                metric = itk.CorrelationImageToImageMetricv4[kind, kind].New()
            metric.SetFixedImage(images[0])
            metric.SetMovingImage(images[1])
            metric.SetUseMovingImageGradientFilter(False)
            transform = itk.AffineTransform[itk.D, 3].New()
            metric.SetMovingTransform(transform)
            metric.SetVirtualDomainFromImage(images[0])
            metric.SetFixedSampledPointSet(pointset)
            metric.SetUseSampledPointSet(True)
            metric.Initialize()
            self.metrics.append(metric)
            self.transforms.append(transform)
            self.images.append(images)
        self.valid_points = np.zeros(len(self.metrics), dtype=int)

    def __call__(self, linear, offset):
        import itk

        values = np.empty(len(self.metrics))
        by_linear = np.empty((len(self.metrics), 3, 3))
        by_offset = np.empty((len(self.metrics), 3))
        for v, (metric, transform) in enumerate(zip(self.metrics, self.transforms, strict=True)):
            parameters = np.r_[linear[v].ravel(), offset[v]]
            transform.SetParameters(itk.OptimizerParameters[itk.D](parameters))
            derivative = itk.Array[itk.D](12)
            metric.GetDerivative(derivative)
            # ITK gives the direction of descent: the derivative with its sign reversed
            gradient = -itk.array_from_vnl_vector(derivative)
            values[v] = metric.GetCurrentValue()
            by_linear[v], by_offset[v] = gradient[:9].reshape(3, 3), gradient[9:]
            self.valid_points[v] = metric.GetNumberOfValidPoints()
        return values, by_linear, by_offset


def _smooth(rng: np.random.Generator, shape=(20, 22, 24), sigma: float = 2.0) -> np.ndarray:
    """A smooth image in ITK's order, from 0 to 1000."""
    data = ndimage.gaussian_filter(rng.random(shape), sigma)
    return ((data - data.min()) / np.ptp(data) * 1000).astype("float32")


def _points(rng: np.random.Generator, shape, count: int, margin: float = 0.0) -> np.ndarray:
    """``(3, count)`` points (mm) inside an image of ``shape`` placed at :data:`ORIGIN`."""
    size = np.array(shape[::-1], dtype=float)[:, np.newaxis]
    index = rng.uniform(margin - 0.5, size - 0.5 - margin, size=(3, count))
    return ORIGIN[:, np.newaxis] + SPACING[:, np.newaxis] * index


def _mappings(rng: np.random.Generator, count: int, out: float = 0.0):
    """Mappings near the identity; the last moved by ``out`` of the image along i."""
    linear = np.eye(3) + rng.normal(scale=0.02, size=(count, 3, 3))
    offset = rng.normal(scale=1.0, size=(count, 3))
    offset += np.einsum("vrc,c->vr", np.eye(3) - linear, ORIGIN + 10.0)  # about a point inside
    offset[-1, 0] += out
    return linear, offset


def _central(metrics, linear, offset, step):
    """Central differences of each pair's value by its 12 parameters, ``(P, 12)``."""
    parameters = np.c_[linear.reshape(-1, 9), offset]
    found = np.empty_like(parameters)
    for p in range(12):
        shift = np.zeros(12)
        shift[p] = step
        values = []
        for sign in (1.0, -1.0):
            moved = parameters + sign * shift
            values.append(metrics(moved[:, :9].reshape(-1, 3, 3), moved[:, 9:])[0])
        found[:, p] = (values[0] - values[1]) / (2 * step)
    return found


# Linear interpolation


def test_values_are_read_as_itk_reads_them():
    """Linear interpolation, with the outer voxels' values within half a voxel of them."""
    rng = np.random.default_rng(1)
    image = rng.random((5, 6, 7)).astype("float32")
    size = np.array([7.0, 6.0, 5.0])[:, np.newaxis]
    index = rng.uniform(-0.5, size - 0.5, size=(3, 2000))

    values = linear_interpolation(image, index)[0]

    expected = ndimage.map_coordinates(image.astype(float), index[::-1], order=1, mode="nearest")
    assert np.allclose(values, expected, rtol=0, atol=1e-12)


def test_a_ramp_has_its_slopes_everywhere_but_the_outer_half_voxel():
    rng = np.random.default_rng(2)
    k, j, i = np.indices((5, 6, 7), dtype=float)
    image = 3.0 * i - 2.0 * j + 0.5 * k + 7.0
    size = np.array([7.0, 6.0, 5.0])[:, np.newaxis]
    index = rng.uniform(-0.5, size - 0.5, size=(3, 2000))

    slopes = linear_interpolation(image, index)[1]

    assert slopes is not None
    outer = (index < 0.0) | (index > size - 1.0)
    expected = np.where(outer, 0.0, np.array([[3.0], [-2.0], [0.5]]))
    assert outer.any(axis=1).all() and (~outer).any(axis=1).all()
    assert np.allclose(slopes, expected, rtol=0, atol=1e-12)


def test_the_slopes_are_the_derivatives_of_the_values():
    rng = np.random.default_rng(3)
    image = rng.random((5, 6, 7))
    size = np.array([7.0, 6.0, 5.0])[:, np.newaxis]
    index = rng.uniform(0.0, size - 1.0, size=(3, 2000))
    step = 1e-6

    slopes = linear_interpolation(image, index)[1]

    for axis in range(3):
        shift = np.zeros((3, 1))
        shift[axis] = step
        central = (
            linear_interpolation(image, index + shift, False)[0]
            - linear_interpolation(image, index - shift, False)[0]
        ) / (2 * step)
        assert slopes is not None
        assert np.allclose(slopes[axis], central, rtol=0, atol=1e-6)


# The similarities and their derivatives by each moving value


def _direction(rng: np.random.Generator, valid: np.ndarray) -> np.ndarray:
    return rng.normal(size=valid.shape) * valid


def test_the_correlations_derivative_by_each_moving_value():
    rng = np.random.default_rng(4)
    fixed = rng.normal(size=(2, 500))
    moving = 0.6 * fixed + rng.normal(size=(2, 500))
    valid = rng.random((2, 500)) > 0.1
    direction = _direction(rng, valid)
    step = 1e-6

    values, weights = _correlation(fixed, moving, valid)

    after = _correlation(fixed, moving + step * direction, valid)[0]
    before = _correlation(fixed, moving - step * direction, valid)[0]
    assert np.allclose(
        np.sum(weights * direction, axis=1), (after - before) / (2 * step), rtol=1e-6
    )
    assert np.all((values < 0) & (values > -1))
    assert np.all(weights[~valid] == 0)
    # The value does not change when the moving values shift or scale
    assert np.allclose(weights.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(weights * moving, axis=1), 0.0, atol=1e-12)


def test_the_mattes_derivative_by_each_moving_value():
    rng = np.random.default_rng(5)
    bins, low, high = 32, 0.0, 1000.0
    fixed = rng.uniform(low, high, size=(2, 3000))
    moving = np.clip(0.7 * fixed + rng.normal(scale=100.0, size=fixed.shape), 1.0, 999.0)
    valid = rng.random(fixed.shape) > 0.1
    moving_bin = np.full((2, 1), (high - low) / (bins - 2 * PADDING))
    start = low / moving_bin - PADDING
    term = fixed / moving_bin - start
    rows = np.clip(term.astype(np.intp), PADDING, bins - PADDING - 1) * bins
    direction = _direction(rng, valid)
    step = 1e-4

    values, weights = _mattes(rows, moving, valid, moving_bin, start, bins)

    after = _mattes(rows, moving + step * direction, valid, moving_bin, start, bins)[0]
    before = _mattes(rows, moving - step * direction, valid, moving_bin, start, bins)[0]
    assert np.allclose(
        np.sum(weights * direction, axis=1), (after - before) / (2 * step), rtol=1e-5
    )
    assert np.all(values < 0)
    assert np.all(weights[~valid] == 0)


# Every pair's metric as a function of its mapping


@pytest.mark.parametrize("kind", METRICS)
def test_each_pairs_derivative_is_the_slope_of_its_value(kind):
    """By each of the 12 parameters of its mapping, also with points mapped out."""
    rng = np.random.default_rng(6)
    fixed = [_smooth(rng) for _ in range(3)]
    moving = [ndimage.shift(image, (0.4, -0.3, 0.7), order=1, mode="nearest") for image in fixed]
    points = _points(rng, fixed[0].shape, 3000, margin=2.0)
    metrics = ImageMetrics(kind, fixed, moving, SPACING, ORIGIN, points)
    linear, offset = _mappings(rng, 3, out=0.25 * 24 * SPACING[0])

    _, by_linear, by_offset = metrics(linear, offset)

    assert metrics.valid_points[-1] < 0.85 * 3000 and metrics.valid_points[0] == 3000
    derivative = np.c_[by_linear.reshape(-1, 9), by_offset]
    central = _central(metrics, linear, offset, 1e-7)
    for found, expected in zip(derivative, central, strict=True):
        assert np.linalg.norm(found - expected) < 1e-5 * np.linalg.norm(expected)


def test_blocks_and_threads_leave_each_pairs_metric_unchanged():
    rng = np.random.default_rng(7)
    fixed = [_smooth(rng) for _ in range(5)]
    moving = [ndimage.shift(image, (0.4, -0.3, 0.7), order=1, mode="nearest") for image in fixed]
    points = _points(rng, fixed[0].shape, 1000)
    linear, offset = _mappings(rng, 5, out=0.2 * 24 * SPACING[0])
    for kind in METRICS:
        whole = ImageMetrics(kind, fixed, moving, SPACING, ORIGIN, points, block_points=10**9)
        one = ImageMetrics(kind, fixed, moving, SPACING, ORIGIN, points, block_points=1)
        two = ImageMetrics(kind, fixed, moving, SPACING, ORIGIN, points, block_points=2000)
        expected = whole(linear, offset)

        serial = two(linear, offset)
        with ThreadPoolExecutor(3) as executor:
            two.executor = executor
            threaded = two(linear, offset)

        for found in (one(linear, offset), serial):
            for a, b in zip(found, expected, strict=True):
                assert np.allclose(a, b, rtol=1e-12, atol=0)
        for a, b in zip(threaded, serial, strict=True):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("kind", METRICS)
def test_a_pair_without_valid_points_has_itks_value_and_no_derivative(kind):
    rng = np.random.default_rng(8)
    fixed = [_smooth(rng) for _ in range(2)]
    metrics = ImageMetrics(kind, fixed, fixed, SPACING, ORIGIN, _points(rng, (20, 22, 24), 500))
    linear = np.repeat(np.eye(3)[np.newaxis], 2, axis=0)
    offset = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])

    values, by_linear, by_offset = metrics(linear, offset)

    assert metrics.valid_points.tolist() == [500, 0]
    assert values[1] == NO_VALID_POINTS_VALUE and values[0] < 0
    assert not by_linear[1].any() and not by_offset[1].any()


def test_the_metrics_validate_their_inputs():
    rng = np.random.default_rng(9)
    image = _smooth(rng)
    points = _points(rng, image.shape, 100)

    def build(kind="mattes", fixed=(image,), moving=(image,), at=points, **kwargs):
        return ImageMetrics(kind, list(fixed), list(moving), SPACING, ORIGIN, at, **kwargs)

    with pytest.raises(ValueError, match=KIND_ERROR_MSG.format(metrics=r".*", kind="mi")):
        build("mi")
    with pytest.raises(ValueError, match=PAIRS_ERROR_MSG):
        build(moving=(image, image))
    with pytest.raises(ValueError, match=PAIRS_ERROR_MSG):
        build(fixed=(), moving=())
    with pytest.raises(ValueError, match=SHAPE_ERROR_MSG):
        build(moving=(image[:-1],))
    with pytest.raises(ValueError, match=SHAPE_ERROR_MSG):
        build(fixed=(image[:1],), moving=(image[:1],))
    with pytest.raises(ValueError, match=BINS_ERROR_MSG.format(bins=4)):
        build(bins=4)
    with pytest.raises(ValueError, match=NO_POINTS_ERROR_MSG):
        build(at=points - 1000.0)
    with pytest.raises(NoRangeError, match="moving image of pair 1") as caught:
        build(fixed=(image, image), moving=(image, np.ones_like(image)))
    assert caught.value.image == "moving" and caught.value.pair == 1
    build("correlation", moving=(np.ones_like(image),))  # its value is zero, as ITK's


# The value is ITK's


@SKIP_ELASTIX
@pytest.mark.parametrize("number", [0, 1], ids=["mattes", "correlation"])
def test_the_value_is_itks(number):
    """
    On the stages GEM runs by default, the value and the valid points are ITK's, also with
    points mapped out of the moving image.
    """
    rng = np.random.default_rng(10)
    stage = get_settings()["stages"][number]
    data, mask = _volume()
    affine = np.diag([*SPACING, 1.0])
    fixed = [np.ascontiguousarray(data.T) for _ in range(3)]
    moving = [
        np.ascontiguousarray(_move(data, affine, _motion(degrees=d, shift=s)).T)
        for d, s in ((1.0, (0.5, 0.0, -0.3)), (2.0, (-1.0, 0.7, 0.2)), (0.5, (0.3, 0.3, 0.3)))
    ]
    inside = np.argwhere(mask)
    index = inside[rng.choice(len(inside), 3000, replace=False)] + rng.uniform(
        -0.5, 0.5, (3000, 3)
    )
    # As ITK's point set holds them
    points = (ORIGIN + SPACING * index).T.astype("float32").astype(float)
    sigma, shrink = float(stage.get("smoothing_sigma", 0.0)), int(stage.get("shrink_factor", 1))
    staged = [
        [_stage_array(values, SPACING, ORIGIN, sigma, shrink) for values in images]
        for images in (fixed, moving)
    ]
    ours = ImageMetrics(
        stage["metric"],
        [values for values, _, _ in staged[0]],
        [values for values, _, _ in staged[1]],
        staged[1][0][1],
        staged[1][0][2],
        points,
        bins=int(stage.get("bins", 32)),
    )
    itks = _ITKMetrics(stage, fixed, moving, SPACING, ORIGIN, points)
    linear, offset = _mappings(rng, 3, out=0.3 * 40 * SPACING[0])

    for scale in (0.0, 1.0):
        mapped = (np.eye(3) + scale * (linear - np.eye(3)), scale * offset)
        expected = itks(*mapped)[0]
        found = ours(*mapped)[0]

        assert np.allclose(found, expected, rtol=1e-7, atol=0)
        assert np.array_equal(ours.valid_points, itks.valid_points)
    assert ours.valid_points[-1] < 0.9 * ours.points.shape[1]
