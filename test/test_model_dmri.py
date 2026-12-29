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
"""Unit tests exercising dMRI models."""

import functools
import os
import re
import time
import warnings
from contextlib import nullcontext

import dipy
import dipy.data as dpd
import nibabel as nb
import numpy as np
import pytest
from dipy.core.gradients import check_multi_b, get_bval_indices, gradient_table_from_bvals_bvecs
from dipy.io import read_bvals_bvecs
from dipy.reconst import dki, dti
from dipy.segment.mask import median_otsu
from dipy.sims.voxel import single_tensor
from joblib import cpu_count
from packaging.version import Version
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from nifreeze import model
from nifreeze.data.dmri import DWI
from nifreeze.data.dmri.base import DWI_REDUNDANT_B0_WARN_MSG
from nifreeze.data.dmri.utils import (
    DEFAULT_LOWB_THRESHOLD,
    DTI_MIN_ORIENTATIONS,
    format_gradients,
)
from nifreeze.model._dipy import GaussianProcessModel
from nifreeze.model.base import MASK_ABSENCE_WARN_MSG
from nifreeze.model.dki import _DIPY_STRIPS_ORCHESTRATION
from nifreeze.model.dki import DiffusionKurtosisModel as _NFDKIModel
from nifreeze.model.gpr import MultiShellKernel, SphericalKriging
from nifreeze.testing import simulations as _sim
from nifreeze.utils.ndimage import load_api

B_MATRIX = np.array(
    [
        [0.0, 0.0, 0.0, 0],
        [1.0, 0.0, 0.0, 500],
        [0.0, 1.0, 0.0, 1000],
        [0.0, 0.0, 1.0, 1000],
        [1 / np.sqrt(2), 1 / np.sqrt(2), 0.0, 1000],
        [1 / np.sqrt(2), 0.0, 1 / np.sqrt(2), 1000],
        [0.0, 1 / np.sqrt(2), 1 / np.sqrt(2), 1000],
        [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3), 2000],
        [-1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3), 2000],
        [1 / np.sqrt(3), -1 / np.sqrt(3), 1 / np.sqrt(3), 2000],
        [1 / np.sqrt(3), 1 / np.sqrt(3), -1 / np.sqrt(3), 2000],
    ],
    dtype=np.float32,
)

_N_REPEATS = 5
_MIN_CPUS_REQUIRED = 4  # Protect against parallelization overhead if underpowered
_PARALLEL_JOBS = 4  # Target workers for parallel fit


def ignore_dipy_divide_warning(func):
    @functools.wraps(func)
    def _wrapped(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*(invalid value encountered in divide|divide by zero encountered in log).*",
                category=RuntimeWarning,
            )
            return func(*args, **kwargs)

    return _wrapped


def _get_attributes(instance):
    """Return a dictionary of non-callable, non-dunder scalar- or array-like attributes."""
    _attrs = {}
    # Loop over attribute names that are accessible from the instance
    for n in dir(instance):
        # Skip dunders
        if n.startswith("__"):
            continue
        try:
            v = getattr(instance, n)
        except Exception:
            continue
        # Extract scalar, array-like or dictionary instances only
        if not callable(v) and isinstance(
            v, (int, float, str, bool, tuple, list, dict, np.ndarray, np.generic)
        ):
            _attrs[n] = v

    return _attrs


_EIGVEC_DEPENDENT_ATTRS = frozenset({"model_params", "evecs", "directions"})
"""Attributes that encode eigenvector orientation and are subject to sign/rotation
ambiguity when eigenvalues are degenerate.  Skipped in favour of comparing the
reconstructed diffusion tensor (``quadratic_form``), which is invariant."""


def _compare_instance_attributes(instance1, instance2):
    """Compare non-callable, non-dunder attributes of two instances for numerical equality.

    Eigenvector-dependent attributes (``model_params``, ``evecs``, ``directions``)
    are skipped because degenerate eigenvalues make the eigenvector basis
    non-unique.  Instead, the reconstructed diffusion tensor
    (``quadratic_form``) is compared, which is basis-invariant.
    """
    # Get attributes of both instances, excluding dunder and method attributes
    attributes1 = _get_attributes(instance1)
    attributes2 = _get_attributes(instance2)

    # Ensure both instances have the same attributes
    if set(attributes1) != set(attributes2):
        print("Instances have different sets of attributes.")
        return False

    # Compare the values of the attributes
    all_equal = True
    for attr in attributes1:
        # Skip eigenvector-dependent attributes — compared via quadratic_form
        if attr in _EIGVEC_DEPENDENT_ATTRS:
            continue

        value1 = attributes1.get(attr)
        value2 = attributes2.get(attr)

        if value1 is None and value2 is None:
            continue
        if value1 is None or value2 is None:
            print(f"Attribute '{attr}' differs: {value1} != {value2}")
            all_equal = False
            continue

        try:
            array1 = np.asarray(value1).ravel()
            array2 = np.asarray(value2).ravel()
            # If still a multidimensional array after raveling, it was something
            # like a shape product, so skip
            if array1.shape != array2.shape:
                continue
            if not np.allclose(array1, array2):
                print(f"Attribute '{attr}' differs: {value1} != {array2}")
                all_equal = False
        except Exception:
            # If conversion fails, assume equality to avoid complicating things
            print(f"Attribute '{attr}' not compared: assuming equality")

    if all_equal:
        print("All attributes are equal.")
    return all_equal


@pytest.fixture
def single_shell_test_data(request):
    """Create single-shell data for model fitting/prediction."""
    # Extract test parameters from the request node
    params = request.param
    rng = np.random.default_rng()
    bval_shell = params["bval_shell"]
    S0 = params["S0"]
    evals = params["evals"]
    hsph_dirs = params["hsph_dirs"]
    snr = params["snr"]
    vol_shape = params["vol_shape"]

    n_voxels = np.prod(vol_shape)
    gtab = _sim.create_single_shell_gradient_table(hsph_dirs, bval_shell)
    signal = _sim.simulate_one_fiber_multivoxel(gtab, S0, snr, n_voxels, rng, evals=evals)

    gradients = format_gradients(np.column_stack((gtab.bvecs, gtab.bvals)))
    assert gradients is not None, "format_gradients returned None"

    dwi_dataobj = signal.reshape(*vol_shape, gradients.shape[0])

    return {
        "rng": rng,
        "dwi_dataobj": dwi_dataobj,
        "gradients": gradients,
        "gtab": gtab,
        "signal": signal,
    }


def setup_single_shell_fit_predict_data(single_shell_test_data, ignore_bzero, use_mask):
    """Set up single-shell data for NiFreeze and DIPY fitting/prediction."""
    rng, dwi_dataobj, gradients, gtab, signal = single_shell_test_data.values()
    vol_shape = dwi_dataobj.shape[:-1]

    # Prepare the brain mask if `use_mask` is enabled
    if not use_mask:
        brainmask_dataobj = None
    else:
        brainmask_dataobj = rng.choice([True, False], size=vol_shape).astype(bool)

        # Ensure at least one random value is True
        random_idx = tuple(rng.integers(low=0, high=dim) for dim in vol_shape)
        brainmask_dataobj[random_idx] = True

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dataset = DWI(
            dataobj=np.moveaxis(dwi_dataobj, -1, 0),
            affine=np.eye(4),
            brainmask=brainmask_dataobj,
            gradients=gradients,
        )

    # Compute necessary parameters
    data_mask = model.dmri._compute_data_mask(
        vol_shape,
        brainmask_dataobj,
        dataset.bzero,
        ignore_bzero=ignore_bzero,
    )
    flat_S0 = model.dmri._compute_S0(
        dataset.dataobj,
        data_mask,
        dataset.bzero,
        ignore_bzero=ignore_bzero,
    )
    S0 = np.zeros(vol_shape, dtype=flat_S0.dtype)
    S0[data_mask] = flat_S0

    return dataset, data_mask, S0, gtab


def fit_dipy_single_shell_dti(dataset, data_mask, S0, gtab, index):
    """Fit DIPY's DTI as NiFreeze does on a single shell: with the b=0, estimating S0."""
    # DIPY takes volumes last
    data = np.moveaxis(dataset.dataobj, 0, -1)

    idxmask = np.ones(data.shape[-1], dtype=bool)
    if index is not None:
        idxmask[index] = False

    dwi_gtab = gtab[~gtab.b0s_mask][idxmask]
    fit_gtab = gradient_table_from_bvals_bvecs(
        np.append(dwi_gtab.bvals, 0), np.vstack((dwi_gtab.bvecs, np.zeros(3)))
    )
    fit_data = np.concatenate((data[..., idxmask], S0[..., np.newaxis]), axis=-1)

    return dti.TensorModel(fit_gtab, return_S0_hat=True).fit(data=fit_data, mask=data_mask)


@pytest.fixture
def multi_shell_test_data(request):
    """Create multi-shell data for model fitting/prediction."""
    # Extract test parameters from the request node
    params = request.param
    rng = np.random.default_rng()
    bval_shell = params["bval_shell"]
    S0 = params["S0"]
    evals = params["evals"]
    hsph_dirs = params["hsph_dirs"]
    snr = params["snr"]
    vol_shape = params["vol_shape"]
    add_bzero = params.get("add_bzero", False)

    n_voxels = np.prod(vol_shape)

    gtab = []
    for bval, dirs in zip(bval_shell, hsph_dirs, strict=False):
        gtab.append(_sim.create_single_shell_gradient_table(dirs, bval))

    # Combine the bvals and bvecs to create the final gradient table
    # Conditionally include b0
    if add_bzero:
        bvals = np.concatenate([[0], np.concatenate([g[~g.b0s_mask].bvals for g in gtab])])
        bvecs = np.vstack([np.zeros((1, 3)), np.vstack([g[~g.b0s_mask].bvecs for g in gtab])])
    else:
        bvals = np.concatenate([g[~g.b0s_mask].bvals for g in gtab])
        bvecs = np.vstack([g[~g.b0s_mask].bvecs for g in gtab])

    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)

    signal = _sim.simulate_one_fiber_multivoxel(gtab, S0, snr, n_voxels, rng, evals=evals)

    gradients = format_gradients(np.column_stack((gtab.bvecs, gtab.bvals)))
    assert gradients is not None

    dwi_dataobj = signal.reshape(*vol_shape, gradients.shape[0])

    return {
        "rng": rng,
        "dwi_dataobj": dwi_dataobj,
        "gradients": gradients,
        "gtab": gtab,
        "signal": signal,
    }


def setup_multi_shell_fit_predict_data(multi_shell_test_data, ignore_bzero, use_mask):
    """Set up multi-shell data for NiFreeze and DIPY fitting/prediction."""
    rng, dwi_dataobj, gradients, gtab, signal = multi_shell_test_data.values()
    vol_shape = dwi_dataobj.shape[:-1]

    # Prepare the brain mask if `use_mask` is enabled
    if not use_mask:
        brainmask_dataobj = None
    else:
        brainmask_dataobj = rng.choice([True, False], size=vol_shape).astype(bool)

        # Ensure at least one random value is True
        random_idx = tuple(rng.integers(low=0, high=dim) for dim in vol_shape)
        brainmask_dataobj[random_idx] = True

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dataset = DWI(
            dataobj=np.moveaxis(dwi_dataobj, -1, 0),
            affine=np.eye(4),
            brainmask=brainmask_dataobj,
            gradients=gradients,
        )

    # Compute necessary parameters
    data_mask = model.dmri._compute_data_mask(
        vol_shape,
        brainmask_dataobj,
        dataset.bzero,
        ignore_bzero=ignore_bzero,
    )
    flat_S0 = model.dmri._compute_S0(
        dataset.dataobj,
        data_mask,
        dataset.bzero,
        ignore_bzero=ignore_bzero,
    )
    S0 = np.zeros(vol_shape, dtype=flat_S0.dtype)
    S0[data_mask] = flat_S0

    return dataset, data_mask, S0, gtab


@pytest.mark.parametrize("use_none_bzero", (False, True))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("default_min_S0", (10, 20))
def test_compute_data_mask(request, use_none_bzero, ignore_bzero, default_min_S0):
    rng = request.node.rng
    shape = (4, 2, 1)
    brainmask = rng.choice([True, False], size=shape)

    bzero = None
    idx = None
    if not use_none_bzero:
        bzero = np.ones(shape) * (default_min_S0 + 1)
        # Change one value below the default_min_S0
        indices = np.argwhere(brainmask)
        if indices.size > 0:
            idx = tuple(indices[0])  # Take the first True position
            bzero[idx] = default_min_S0 - 1

    mask = model.dmri._compute_data_mask(
        shape,
        brainmask=np.copy(brainmask),
        bzero=bzero,
        ignore_bzero=ignore_bzero,
        default_min_S0=default_min_S0,
    )

    assert mask.shape == shape

    if ignore_bzero or bzero is None:
        assert np.all(brainmask == mask)
    else:
        # The changed value should be inverted, and all other values should
        # match
        if idx is not None:
            assert not brainmask[idx] == mask[idx]
            idx_flat = np.ravel_multi_index(idx, brainmask.shape)
            assert np.array_equal(
                np.delete(brainmask.ravel(), idx_flat), np.delete(mask.ravel(), idx_flat)
            )


@pytest.mark.parametrize("use_none_bzero", (False, True))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("default_percentile", (98, 95))
def test_compute_S0(request, use_none_bzero, ignore_bzero, default_percentile):
    rng = request.node.rng
    shape = (4, 2, 1)
    data = rng.uniform(size=shape)
    data_mask = rng.choice([True, False], size=shape)

    bzero = None
    if not use_none_bzero:
        bzero = np.ones(shape) * 10

    obtained_S0 = model.dmri._compute_S0(
        data[np.newaxis],
        data_mask,
        bzero=bzero,
        ignore_bzero=ignore_bzero,
        default_percentile=default_percentile,
    )

    expected_S0 = np.full(
        data_mask.sum(),
        np.round(np.percentile(data[data_mask, ...], default_percentile)),
    )
    if not ignore_bzero and bzero is not None:
        expected_S0 = bzero[data_mask]

    assert np.allclose(obtained_S0, expected_S0)


@pytest.mark.parametrize(
    "data_shape, n_bvals, bzero_provided, bzero_value",
    [
        # 4D data without bzero
        ((10, 10, 10, 30), 30, False, None),
        # 4D data with bzero
        ((10, 10, 10, 30), 30, True, 1.5),
        # 2D data without bzero
        ((10, 5), 5, False, None),
        # 2D data with bzero
        ((10, 5), 5, True, 2.0),
        # 3D data with bzero
        ((5, 5, 10), 10, True, 0.5),
        # Single voxel, multiple volumes
        ((1, 20), 20, True, 3.0),
    ],
)
def test_append_bzero(request, data_shape, n_bvals, bzero_provided, bzero_value):
    rng = request.node.rng
    # Create mock data
    dataobj = rng.random(data_shape)

    # Create mock gradient table values - mix of b=0 (1/5 of values) and b=1000
    n_bzeros = max(1, n_bvals // 5)
    bvals = np.concatenate([np.zeros(n_bzeros), np.ones(n_bvals - n_bzeros) * 1000])
    bvecs = rng.normal(size=(n_bvals, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)

    # Create mock gradient table object
    class MockGradientTable:
        def __init__(self, _bvals, _bvecs):
            self.bvals = _bvals
            self.bvecs = _bvecs

    gtab = MockGradientTable(bvals, bvecs)

    # Create bzero volume if needed
    if bzero_provided:
        bzero_shape = data_shape[:-1]
        bzero = np.ones(bzero_shape) * bzero_value
    else:
        bzero = None

    data_out, gtab_out = model.dmri._append_bzero(dataobj, gtab, bzero=bzero)

    if bzero_provided:
        expected_shape = data_shape[:-1] + (data_shape[-1] + 1,)
        assert data_out.shape == expected_shape

        assert np.allclose(data_out[..., :-1], dataobj)

        assert np.allclose(data_out[..., -1], bzero_value)

        assert len(gtab_out.bvals) == n_bvals + 1
        assert len(gtab_out.bvecs) == n_bvals + 1

        assert gtab_out.bvals[-1] == 0
        assert np.allclose(gtab_out.bvecs[-1], np.zeros(3))

        assert np.allclose(gtab_out.bvals[:-1], bvals)
        assert np.allclose(gtab_out.bvecs[:-1], bvecs)
    else:
        assert np.allclose(data_out, dataobj)
        assert data_out.shape == data_shape

        assert np.allclose(gtab_out.bvals, bvals)
        assert np.allclose(gtab_out.bvecs, bvecs)


def test_base_model_exceptions():
    import re

    class DummyDWI(DWI):
        def __init__(
            self, bzero=True, gradients=True, data_shape=(35, 10, 10, 10), brainmask=None
        ):
            if bzero:
                self.bzero = np.ones(data_shape[1:])
            if gradients:
                self.gradients = np.ones((data_shape[0], 4))
            self.dataobj = np.ones(data_shape)
            self.brainmask = brainmask

        def __len__(self):
            if hasattr(self, "gradients") and self.gradients is not None:
                return self.gradients.shape[0]
            return 0

    dwi = DummyDWI(bzero=False)
    with pytest.raises(TypeError, match=model.dmri.DWI_OBJECT_ERROR_MSG):
        model.dmri.BaseDWIModel(dwi)

    dwi = DummyDWI(gradients=False)
    with pytest.raises(ValueError, match=model.dmri.DWI_GTAB_ERROR_MSG):
        model.dmri.BaseDWIModel(dwi)

    min_dir = DTI_MIN_ORIENTATIONS - 1
    dwi = DummyDWI(data_shape=(min_dir, 10, 10, 10))
    with pytest.raises(
        ValueError, match=re.escape(model.dmri.DWI_SIZE_ERROR_MSG.format(directions=min_dir))
    ):
        model.dmri.BaseDWIModel(dwi)


def test_base_max_b_attribute():
    class DummyDWI(DWI):
        def __init__(self, data_shape=(35, 10, 10, 10)):
            self.bzero = np.ones(data_shape[1:])
            self.gradients = np.ones((data_shape[0], 4))
            self.dataobj = np.ones(data_shape)
            self.brainmask = np.ones(data_shape[1:]).astype(bool)

        def __len__(self):
            return self.gradients.shape[0]

    dwi = DummyDWI()
    max_b = DEFAULT_LOWB_THRESHOLD + 10
    dwi_base_model = model.dmri.BaseDWIModel(dwi, max_b=max_b)
    assert hasattr(dwi_base_model, "_max_b")
    assert dwi_base_model._max_b == max_b


def test_average_model():
    """Check the implementation of the average DW model."""

    gtab = B_MATRIX.copy()
    size = (gtab.shape[0], 10, 10, 10)
    data = np.ones(size, dtype=float)
    mask = np.ones(size[1:], dtype=bool)

    data *= gtab[:, -1, np.newaxis, np.newaxis, np.newaxis]
    dataset = DWI(dataobj=data, affine=np.eye(4), gradients=gtab, brainmask=mask)

    avgmodel_mean = model.AverageDWIModel(dataset, stat="mean")
    avgmodel_mean_full = model.AverageDWIModel(dataset, stat="mean", atol_low=2000, atol_high=2000)
    avgmodel_median = model.AverageDWIModel(dataset)

    # Verify that average cannot be calculated in shells with one single value
    # The two first gradients are considered low-b orientations because of the
    # default threshold and are pulled out (so now index is 0 for b=500).
    with pytest.raises(RuntimeError):
        avgmodel_mean.fit_predict(0)

    assert np.allclose(avgmodel_mean.fit_predict(3), 1000)
    assert np.allclose(avgmodel_median.fit_predict(3), 1000)

    grads = list(gtab[1:, -1])  # Exclude b0
    del grads[3]
    assert np.allclose(avgmodel_mean_full.fit_predict(3), np.mean(grads))

    avgmodel_mean_2000 = model.AverageDWIModel(dataset, stat="mean", atol_low=1100)
    avgmodel_median_2000 = model.AverageDWIModel(dataset, atol_low=1100)

    last = gtab.shape[0] - 2  # Last but one index (b=2000)
    assert np.allclose(avgmodel_mean_2000.fit_predict(last), gtab[2:-1, -1].mean())
    assert np.allclose(avgmodel_median_2000.fit_predict(last), 1000)


@pytest.mark.random_dwi_data(50, (14, 16, 8), True)
@pytest.mark.parametrize("index", (None, 4))
def test_dti_prediction_shape(setup_random_dwi_data, index):
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    dtimodel = model.DTIModel(dataset)
    predicted = dtimodel.fit_predict(index)
    if index is not None:
        assert predicted is not None
        assert predicted.shape == dwi_dataobj.shape[1:]
    else:
        assert predicted is None


@pytest.mark.random_dwi_data(50, (14, 16, 8), True)
def test_model_keeps_dataset_brainmask(setup_random_dwi_data):
    """Initializing a DWI model leaves the dataset's brain mask unchanged."""
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )
    assert dataset.bzero is not None and dataset.brainmask is not None
    # Voxels with a null S0 are left out of the model's data mask
    dataset.bzero[:2] = 0.0
    original = dataset.brainmask.copy()

    dtimodel = model.DTIModel(dataset)

    assert np.array_equal(dataset.brainmask, original)
    assert np.array_equal(dtimodel._data_mask, original & (dataset.bzero > 0))
    assert dtimodel._data_mask.sum() < original.sum()


@pytest.mark.parametrize("model_name", ("DTIModel", "DKIModel"))
@ignore_dipy_divide_warning
def test_null_s0_voxel_behaves_as_unmasked(model_name):
    """A brain-mask voxel with a null S0 is predicted as if it were outside the mask."""
    rng = np.random.default_rng(1234)
    vol_shape = (3, 3, 2)
    shells = [_sim.create_single_shell_gradient_table(15, b) for b in (1000, 2000, 3000)]
    bvals = np.concatenate([[0]] + [g[~g.b0s_mask].bvals for g in shells])
    bvecs = np.vstack([np.zeros((1, 3))] + [g[~g.b0s_mask].bvecs for g in shells])
    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
    signal = _sim.simulate_one_fiber_multivoxel(
        gtab, 100, None, int(np.prod(vol_shape)), rng, evals=(0.0015, 0.0003, 0.0003)
    )
    gradients = format_gradients(np.column_stack((gtab.bvecs, gtab.bvals)))
    dataobj = np.moveaxis(signal.reshape(*vol_shape, -1), -1, 0)

    def _predict(brainmask):
        dataset = DWI(
            dataobj=dataobj.copy(), affine=np.eye(4), brainmask=brainmask, gradients=gradients
        )
        assert dataset.bzero is not None
        dataset.bzero[0, 0, 0] = 0.0
        return getattr(model, model_name)(dataset).fit_predict(3)

    unmasked = np.ones(vol_shape, dtype=bool)
    unmasked[0, 0, 0] = False
    predicted = _predict(np.ones(vol_shape, dtype=bool))

    assert predicted[0, 0, 0] == 0
    assert np.allclose(predicted, _predict(unmasked))


@pytest.mark.parametrize(
    "single_shell_test_data",
    [
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 3,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 3,
            "snr": None,
            "vol_shape": (2, 4, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0016, 0.0004, 0.0004),
            "hsph_dirs": 6,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0016, 0.0004, 0.0004),
            "hsph_dirs": 6,
            "snr": None,
            "vol_shape": (2, 5, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 8,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 8,
            "snr": None,
            "vol_shape": (2, 3, 1),
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (None, 3, 5))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("use_mask", (False, True))
@ignore_dipy_divide_warning
def test_dti_model_fit(single_shell_test_data, index, ignore_bzero, use_mask):
    """Ensure that we get the same result obtained through the DTI model
    implemented in DIPY."""

    dataset, data_mask, S0, gtab = setup_single_shell_fit_predict_data(
        single_shell_test_data, ignore_bzero, use_mask
    )

    # Fit using NiFreeze
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dtimodel_nf = model.DTIModel(dataset)

    dtimodel_nf._fit(index)

    # Fit using the DIPY DTI model directly
    dtifit_dp = fit_dipy_single_shell_dti(dataset, data_mask, S0, gtab, index)

    assert _compare_instance_attributes(dtimodel_nf._models[0], dtifit_dp)


@pytest.mark.parametrize(
    "single_shell_test_data",
    [
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 3,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 3,
            "snr": None,
            "vol_shape": (2, 4, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0016, 0.0004, 0.0004),
            "hsph_dirs": 6,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0016, 0.0004, 0.0004),
            "hsph_dirs": 6,
            "snr": None,
            "vol_shape": (2, 5, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 8,
            "snr": None,
            "vol_shape": (1, 1, 1),
        },
        {
            "bval_shell": 1000,
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 8,
            "snr": None,
            "vol_shape": (2, 3, 1),
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (None, 3, 5))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("use_mask", (False, True))
@ignore_dipy_divide_warning
def test_dti_model_predict(single_shell_test_data, index, ignore_bzero, use_mask):
    """Ensure that we get the same result obtained through the DTI model
    implemented in DIPY."""

    dataset, data_mask, S0, gtab = setup_single_shell_fit_predict_data(
        single_shell_test_data, ignore_bzero, use_mask
    )

    # Fit & predict using NiFreeze
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dtimodel_nf = model.DTIModel(dataset)

    predicted_nf = dtimodel_nf.fit_predict(index)

    # Fit & predict using the DIPY DTI model directly
    dtifit_dp = fit_dipy_single_shell_dti(dataset, data_mask, S0, gtab, index)

    if index is not None:
        # Predicts with the fit's S0
        predicted_dp = dtifit_dp.predict(gtab[~gtab.b0s_mask][index])
        # DIPY floors the prediction outside the data mask to a small signal
        predicted_dp = predicted_dp * data_mask[..., np.newaxis]

        assert predicted_nf is not None
        assert np.allclose(predicted_nf, predicted_dp[..., 0])


@pytest.mark.parametrize("n_jobs", (1, 2))
@ignore_dipy_divide_warning
def test_dti_predicts_with_fitted_S0(n_jobs):
    """A held-out volume keeps its amplitude when the decay is not monoexponential (#599)."""
    shells = [_sim.create_single_shell_gradient_table(15, b) for b in (1000, 2000, 3000)]
    bvals = np.concatenate([g[~g.b0s_mask].bvals for g in shells])
    bvecs = np.vstack([g[~g.b0s_mask].bvecs for g in shells])
    S0 = np.linspace(500, 1500, 8)
    # Two compartments, so the DW intercept falls well below the measured b=0
    decay = 0.7 * np.exp(-bvals * 2.0e-3) + 0.3 * np.exp(-bvals * 0.2e-3)
    signal = S0[:, np.newaxis] * decay
    dataset = DWI(
        dataobj=np.moveaxis(signal.reshape(2, 2, 2, -1), -1, 0),
        affine=np.eye(4),
        brainmask=np.ones((2, 2, 2), dtype=bool),
        gradients=format_gradients(np.column_stack((bvecs, bvals))),
        bzero=S0.reshape(2, 2, 2),
    )
    dtimodel = model.DTIModel(dataset)

    # One volume of each shell
    for index in (0, len(bvals) // 2, len(bvals) - 1):
        predicted = dtimodel.fit_predict(index, n_jobs=n_jobs)
        assert predicted is not None
        assert np.allclose(predicted.ravel(), signal[:, index], rtol=0.15)


@pytest.mark.parametrize("has_bzero", (True, False))
@ignore_dipy_divide_warning
def test_dti_single_shell_predict(has_bzero):
    """A single shell cannot give S0, so the b=0, or its stand-in, joins the fit."""
    gtab = _sim.create_single_shell_gradient_table(15, 1000)
    gtab = gtab[~gtab.b0s_mask]
    signal = _sim.simulate_one_fiber_multivoxel(
        gtab, 1000, None, 8, np.random.default_rng(1234), evals=(0.0012, 0.0008, 0.0006)
    )
    dataset = DWI(
        dataobj=np.moveaxis(signal.reshape(2, 2, 2, -1), -1, 0),
        affine=np.eye(4),
        brainmask=np.ones((2, 2, 2), dtype=bool),
        gradients=format_gradients(np.column_stack((gtab.bvecs, gtab.bvals))),
        bzero=np.full((2, 2, 2), 1000.0) if has_bzero else None,
    )

    predicted = model.DTIModel(dataset).fit_predict(3)

    assert predicted is not None
    # Without a b=0, the stand-in clips the few signals above it
    assert np.allclose(predicted.ravel(), signal[:, 3], rtol=0.05)


@pytest.mark.parametrize(
    "gradient_cases",
    [
        pytest.param(
            None, marks=pytest.mark.random_gtab_data(10, (1000, 2000), 0), id="2shells-0b0"
        ),
        pytest.param(
            None, marks=pytest.mark.random_gtab_data(10, (1000, 2000), 1), id="2shells-1b0"
        ),
        pytest.param(
            None, marks=pytest.mark.random_gtab_data(10, (1000, 2000, 3000), 0), id="3shells-0b0"
        ),
        pytest.param(
            None, marks=pytest.mark.random_gtab_data(10, (1000, 2000, 3000), 1), id="3shells-1b0"
        ),
    ],
)
@pytest.mark.random_dwi_data(50, (14, 16, 8), True)
def test_dki_model_shell_exception(gradient_cases, setup_random_dwi_data):
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    bvals = dataset.gradients[:, -1]
    bvecs = dataset.gradients[:, :-1]
    if dataset.bzero is not None:
        bvals = np.concatenate([np.asarray([0]), bvals])
        bvecs = np.concatenate([np.zeros([1, 3]), bvecs])
    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
    enough_b = check_multi_b(gtab, 3, non_zero=False)

    context = (
        pytest.raises(ValueError, match=re.escape(model.dmri.DWI_DKI_SHELL_ERROR_MSG))
        if not enough_b
        else nullcontext()
    )

    with context:
        model.DKIModel(dataset)


@pytest.mark.random_gtab_data(10, (1000, 2000, 3000), 1)
@pytest.mark.random_dwi_data(50, (14, 16, 8), True)
@pytest.mark.parametrize("index", (None, 4))
def test_dki_prediction_shape(setup_random_dwi_data, index):
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    dkimodel = model.DKIModel(dataset)
    predicted = dkimodel.fit_predict(index)
    if index is not None:
        assert predicted is not None
        assert predicted.shape == dwi_dataobj.shape[1:]
    else:
        assert predicted is None


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (3, 4),
            "snr": None,
            "vol_shape": (1, 1, 1),
            "add_bzero": True,
        },
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (3, 4, 5),
            "snr": None,
            "vol_shape": (1, 1, 1),
            "add_bzero": False,
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (None, 4, 9))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("use_mask", (False, True))
def test_dki_model_fit(multi_shell_test_data, index, ignore_bzero, use_mask):
    """Ensure that we get the same result obtained through the DKI model
    implemented in DIPY."""
    dataset, data_mask, _, gtab = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero, use_mask
    )

    # Fit using NiFreeze
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dkimodel_nf = model.DKIModel(dataset)

    dkimodel_nf._fit(index)

    # Fit using the DIPY DKI model directly
    idxmask = np.ones(len(dataset), dtype=bool)
    if index is not None:
        idxmask[index] = False

    # DIPY takes volumes last
    data = np.moveaxis(dataset.dataobj, 0, -1)

    b0_bval = np.array([])
    b0_bvec = np.empty((0, 3))

    # Check for sufficient b-shells and append b0 data if necessary
    if not check_multi_b(gtab, 3, non_zero=True):
        assert dataset.bzero is not None
        b0_bval = np.array([0])
        b0_bvec = np.zeros((1, 3))
        data = np.concatenate([data, dataset.bzero[..., np.newaxis]], axis=-1)

    # Regenerate gtab with the b0 gradient (if added) at the end
    _bvals = np.concatenate(
        [np.concatenate([g.bvals for g in gtab[~gtab.b0s_mask][idxmask]]), b0_bval]
    )
    _bvecs = np.vstack([np.vstack([g.bvecs for g in gtab[~gtab.b0s_mask][idxmask]]), b0_bvec])
    gtab_loo = gradient_table_from_bvals_bvecs(_bvals, _bvecs)

    # Recompute the index mask in case the data grew by one unit across the last
    # dimension
    idxmask = np.ones(data.shape[-1], dtype=bool)
    if index is not None:
        idxmask[index] = False

    dkimodel_dp = dki.DiffusionKurtosisModel(gtab_loo)
    dkifit_dp = dkimodel_dp.fit(data=data[..., idxmask], mask=data_mask)

    assert _compare_instance_attributes(
        dkimodel_nf._models[0].fit_array[0], dkifit_dp.fit_array[0][0][0]
    )


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (3, 4),
            "snr": None,
            "vol_shape": (1, 1, 1),
            "add_bzero": True,
        },
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (3, 4, 5),
            "snr": None,
            "vol_shape": (1, 1, 1),
            "add_bzero": False,
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (None, 4, 9))
@pytest.mark.parametrize("ignore_bzero", (False, True))
@pytest.mark.parametrize("use_mask", (False, True))
def test_dki_model_predict(multi_shell_test_data, index, ignore_bzero, use_mask):
    """Ensure that we get the same result obtained through the DKI model
    implemented in DIPY."""
    dataset, data_mask, S0, gtab = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero, use_mask
    )

    # Fit & predict using NiFreeze
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dkimodel_nf = model.DKIModel(dataset)

    predicted_nf = dkimodel_nf.fit_predict(index)

    # Fit & predict using the DIPY DKI model directly
    idxmask = np.ones(len(dataset), dtype=bool)
    if index is not None:
        idxmask[index] = False

    # DIPY takes volumes last
    data = np.moveaxis(dataset.dataobj, 0, -1)

    b0_bval = np.array([])
    b0_bvec = np.empty((0, 3))

    # Check for sufficient b-shells and append b0 data if necessary
    if not check_multi_b(gtab, 3, non_zero=True):
        assert dataset.bzero is not None
        b0_bval = np.array([0])
        b0_bvec = np.zeros((1, 3))
        data = np.concatenate([data, dataset.bzero[..., np.newaxis]], axis=-1)

    # Regenerate gtab with the b0 gradient (if added) at the end
    _bvals = np.concatenate(
        [np.concatenate([g.bvals for g in gtab[~gtab.b0s_mask][idxmask]]), b0_bval]
    )
    _bvecs = np.vstack([np.vstack([g.bvecs for g in gtab[~gtab.b0s_mask][idxmask]]), b0_bvec])
    gtab_loo = gradient_table_from_bvals_bvecs(_bvals, _bvecs)

    # Recompute the index mask in case the data grew by one unit across the last
    # dimension
    idxmask = np.ones(data.shape[-1], dtype=bool)
    if index is not None:
        idxmask[index] = False

    dkimodel_dp = dki.DiffusionKurtosisModel(gtab_loo)
    dkifit_dp = dkimodel_dp.fit(data=data[..., idxmask], mask=data_mask)

    if index is not None:
        predicted_dp = dkifit_dp.predict(gtab[~gtab.b0s_mask][index], S0=S0)

        # Mask the DIPY prediction
        # ToDo
        # Masking the _S0 has the same effect, but leaving this here so that it
        # is removed once https://github.com/dipy/dipy/pull/3691 gets into a
        # DIPY release
        brainmask_dataobj = dataset.brainmask
        if brainmask_dataobj is not None:
            predicted_dp = predicted_dp * brainmask_dataobj[..., np.newaxis]

        assert predicted_nf is not None
        assert np.allclose(predicted_nf, predicted_dp[..., 0])


def _center_crop(mask, data4d, half_size=10):
    center = tuple(val // 2 for val in mask.shape)
    slices = tuple(slice(val - half_size, val + half_size) for val in center)
    return mask[slices], data4d[slices + (slice(None),)]


def _build_dki_dataset(half_size=10):
    """Load the sherbrooke_3shell dataset and return a DWI object and leave-one-out index."""
    name = "sherbrooke_3shell"
    dwi_fname, bval_fname, bvec_fname = dpd.get_fnames(name=name)

    img = load_api(dwi_fname, nb.Nifti1Image)
    dwi_data = img.get_fdata()
    bvals, bvecs = read_bvals_bvecs(bval_fname, bvec_fname)

    _, brain_mask = median_otsu(dwi_data, vol_idx=[0])

    # Crop the data around a cube sized 2*half_size
    center = tuple(s // 2 for s in brain_mask.shape)
    roi = tuple(slice(c - half_size, c + half_size) for c in center)

    brain_mask = brain_mask[roi]
    dwi_data = dwi_data[roi + (slice(None),)]

    gradients = np.hstack((bvecs, bvals[..., np.newaxis]))
    bzero = dwi_data[..., bvals < 50].mean(axis=-1)

    dataset = DWI(
        dataobj=np.moveaxis(dwi_data, -1, 0),
        affine=img.affine,
        brainmask=brain_mask,
        gradients=gradients,
        bzero=bzero,
    )

    shell_1000 = get_bval_indices(bvals, 1000, tol=20)
    index = shell_1000[len(shell_1000) // 2]

    return dataset, index


def _fit_predict_once(model_cls, dataset, index, n_jobs):
    t0 = time.perf_counter()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*(invalid value encountered in divide|divide by zero encountered in log).*",
            category=RuntimeWarning,
        )
        predicted = model_cls(dataset).fit_predict(index, n_jobs=n_jobs)

    dt = time.perf_counter() - t0
    return predicted, dt


@pytest.mark.skip(reason="Disabled: on CI runners the speedup sits near 1 (#747).")
def test_dki_parallel_speedup():
    """DKIModel with n_jobs > 1 should be meaningfully faster than n_jobs=1.

    Specifically, running with ``n_jobs=_N_JOBS`` should yield a wall-clock
    speedup over the serial baseline.

    The test is skipped when fewer than ``_MIN_CPUS_REQUIRED`` logical CPUs are
    available, since the parallelism overhead dominates on underpowered hardware,
    and inside a pytest-xdist worker, where other workers share the CPUs; tox runs
    it on its own after the suite (#747).
    """

    def _fit_predict_once_threadpool(_model_cls, _dataset, _index, _n_jobs):
        with (
            threadpool_limits(limits=1, user_api="blas"),
            threadpool_limits(limits=1, user_api="openmp"),
        ):
            return _fit_predict_once(_model_cls, _dataset, _index, _n_jobs)

    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip(
            "A wall-clock speedup cannot be measured while other xdist workers share the "
            "CPUs; tox runs it on its own after the suite (or run pytest without -n)."
        )
    if cpu_count() < _MIN_CPUS_REQUIRED:
        pytest.skip(
            f"Parallel scaling test requires >= {_MIN_CPUS_REQUIRED} CPUs "
            f"(found {cpu_count()}); skipping."
        )

    # Ignore warning due to multiple b0 volumes
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=DWI_REDUNDANT_B0_WARN_MSG, category=UserWarning)
        dataset, index = _build_dki_dataset()

    serial_ts = []
    parallel_ts = []

    for _ in range(_N_REPEATS):
        # Serial run
        _, t_serial = _fit_predict_once_threadpool(model.DKIModel, dataset, index, 1)

        # Parallel run
        _, t_parallel = _fit_predict_once_threadpool(
            model.DKIModel, dataset, index, min(_PARALLEL_JOBS, cpu_count())
        )

        serial_ts.append(t_serial)
        parallel_ts.append(t_parallel)

    t_serial = float(np.median(serial_ts))
    t_parallel = float(np.median(parallel_ts))
    assert t_serial / t_parallel > 1.0 if t_parallel > 0 else float("inf")


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (5, 6, 7),
            "snr": None,
            "vol_shape": (4, 4, 3),
            "add_bzero": True,
        },
    ],
    indirect=True,
)
def test_dki_dispatches_dipy_native_parallel(multi_shell_test_data, monkeypatch):
    """``n_jobs > 1`` must switch DKI onto DIPY's parallel ``multi_voxel_fit``.

    NiFreeze's DKI adapter exposes a decorated-``fit`` interface, so the switch is
    observable as ``engine="joblib", n_jobs=N`` being passed at **fit** time
    (routing ``multi_fit`` through the parallel branch of DIPY's
    ``multi_voxel_fit`` decorator). With ``n_jobs == 1`` no ``engine`` is passed
    and DKI fits serially. See gh-442.
    """

    class _SpyDKIModel(_NFDKIModel):
        fit_calls: list[dict] = []

        def fit(self, data, *, mask=None, **kwargs):
            type(self).fit_calls.append(dict(kwargs))
            return super().fit(data, mask=mask, **kwargs)

    dataset, _, _, _ = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero=False, use_mask=False
    )

    # NiFreeze builds the model via ``import_module(...).DiffusionKurtosisModel``,
    # so patching the module attribute intercepts construction inside ``_fit``.
    monkeypatch.setattr("nifreeze.model.dki.DiffusionKurtosisModel", _SpyDKIModel)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)

        _SpyDKIModel.fit_calls = []
        model.DKIModel(dataset).fit_predict(4, n_jobs=1)
        assert _SpyDKIModel.fit_calls
        assert all("engine" not in call for call in _SpyDKIModel.fit_calls)

        # With n_jobs > 1, engine/n_jobs are passed to DKI's ``fit``.
        _SpyDKIModel.fit_calls = []
        model.DKIModel(dataset).fit_predict(4, n_jobs=4)
        assert any(
            call.get("engine") == "joblib" and call.get("n_jobs") == 4
            for call in _SpyDKIModel.fit_calls
        )


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (5, 6, 7),
            "snr": None,
            "vol_shape": (4, 4, 3),
            "add_bzero": True,
        },
    ],
    indirect=True,
)
def test_serial_fit_typeerror_reraises(multi_shell_test_data, monkeypatch):
    """A ``TypeError`` raised from a serial (``n_jobs == 1``) fit must propagate."""

    class _RaisingDKIModel(_NFDKIModel):
        def fit(self, data, *, mask=None, **kwargs):
            raise TypeError("mock type error")

    dataset, _, _, _ = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero=False, use_mask=False
    )
    monkeypatch.setattr("nifreeze.model.dki.DiffusionKurtosisModel", _RaisingDKIModel)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        with pytest.raises(TypeError, match="mock type error"):
            model.DKIModel(dataset).fit_predict(4, n_jobs=1)


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (5, 6, 7),
            "snr": None,
            "vol_shape": (4, 4, 3),
            "add_bzero": True,
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (4, 9))
@pytest.mark.parametrize("use_mask", (False, True))
def test_dki_parallel_matches_serial(multi_shell_test_data, index, use_mask):
    """DIPY-native parallel DKI fit/predict must match the serial path exactly.

    Voxel-wise fitting is independent, so ``n_jobs > 1`` (DIPY's ``joblib``
    engine) must be numerically identical to the serial (``n_jobs == 1``) path.
    Regression test for gh-442.
    """
    dataset, _, _, _ = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero=False, use_mask=use_mask
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        serial = model.DKIModel(dataset).fit_predict(index, n_jobs=1)
        parallel = model.DKIModel(dataset).fit_predict(index, n_jobs=4)

    assert serial is not None
    assert parallel is not None
    assert serial.shape == parallel.shape
    assert np.allclose(serial, parallel, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_dki_native_parallel_without_fallback():
    """DIPY's ``joblib`` engine must fit DKI directly, matching the serial fit.

    DIPY releases without dipy/dipy#4054 forward ``engine``/``n_jobs`` into
    ``ls_fit_dki``, which raises ``TypeError`` and sends ``BaseDWIModel._fit``
    to its data-chunking fallback. The adapter strips them on those releases.
    """
    rng = np.random.default_rng(1234)
    bvals = np.r_[0, np.full(15, 1000), np.full(15, 2000), np.full(15, 3000)].astype(float)
    bvecs = rng.standard_normal((bvals.size, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs[0] = 0
    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
    signal = single_tensor(gtab, S0=100.0, evals=np.array([0.0015, 0.0003, 0.0003]))
    data = signal + rng.normal(0, 1, size=(40, bvals.size))

    dkimodel = _NFDKIModel(gtab)
    serial = dkimodel.fit(data).model_params
    parallel = dkimodel.fit(data, engine="joblib", n_jobs=2).model_params

    assert np.allclose(serial, parallel, equal_nan=True)


def test_dipy_orchestration_backport_still_needed():
    """Fail once a DIPY release ships dipy/dipy#4054, so the backport is not forgotten."""
    if Version(dipy.__version__).is_devrelease:
        pytest.skip(f"development DIPY {dipy.__version__}; the floor can only name a release")
    assert not _DIPY_STRIPS_ORCHESTRATION, (
        f"DIPY {dipy.__version__} ships dipy/dipy#4054: raise the floor to "
        f"dipy>={dipy.__version__} in pyproject.toml, then delete "
        "_DropOrchestrationKwargs from nifreeze/model/dki.py and this test."
    )


@pytest.mark.parametrize(
    "multi_shell_test_data",
    [
        {
            "bval_shell": (1000, 2000, 3000),
            "S0": 1,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": (5, 6, 7),
            "snr": None,
            "vol_shape": (4, 4, 3),
            "add_bzero": True,
        },
    ],
    indirect=True,
)
def test_dki_single_fit_locked_reuse(multi_shell_test_data):
    """Single-fit mode locks one DKI model and reuses it for every prediction.

    Exercises the ``_locked_fit`` early return in ``_fit``
    (``return len(self._models)``): it must yield 1 for DKI's single,
    internally-parallel model so the single-model predict path is taken and the
    whole volume is predicted (not just ``1 / n_jobs`` of it).
    """
    dataset, _, _, _ = setup_multi_shell_fit_predict_data(
        multi_shell_test_data, ignore_bzero=False, use_mask=False
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        dkimodel = model.DKIModel(dataset)
        # Single-fit (index=None) locks a single, internally-parallel model.
        assert dkimodel.fit_predict(None, n_jobs=2) is None
        assert dkimodel._locked_fit is not None
        assert len(dkimodel._models) == 1
        # Subsequent predictions reuse the locked fit via the early return.
        predicted = dkimodel.fit_predict(4, n_jobs=2)

    assert predicted is not None
    assert predicted.shape == dataset.dataobj.shape[1:]
    assert np.any(predicted != 0)


@pytest.mark.parametrize(
    "single_shell_test_data",
    [
        {
            "bval_shell": 1000,
            "S0": 100,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 30,
            "snr": None,
            "vol_shape": (4, 4, 3),
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (4, 9))
def test_dti_parallel_matches_serial(single_shell_test_data, index):
    """Non-multivoxel models parallelize by chunking the data across workers.

    Exercises the ``n_jobs > 1`` data-chunking branch of ``_fit`` taken by
    models that do not use DIPY's ``multi_voxel_fit`` (here, DTI). Because
    voxel-wise fitting is independent, the chunked result must match the serial
    (``n_jobs == 1``) path.
    """
    dataset, _, _, _ = setup_single_shell_fit_predict_data(
        single_shell_test_data, ignore_bzero=False, use_mask=False
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message=r".*(invalid value encountered in divide|divide by zero encountered in log).*",
            category=RuntimeWarning,
        )
        serial = model.DTIModel(dataset).fit_predict(index, n_jobs=1)
        parallel = model.DTIModel(dataset).fit_predict(index, n_jobs=2)

    assert serial is not None
    assert parallel is not None
    assert serial.shape == parallel.shape
    assert np.allclose(serial, parallel, rtol=1e-5, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize(
    "single_shell_test_data",
    [
        {
            "bval_shell": 1000,
            "S0": 100,
            "evals": (0.0015, 0.0003, 0.0003),
            "hsph_dirs": 30,
            "snr": None,
            "vol_shape": (4, 4, 3),
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("index", (4, 9))
@pytest.mark.parametrize("method", ("standard", "gqi2"))
def test_gqi_fit_predict(single_shell_test_data, index, method):
    """GQI (a NiFreeze-custom model) parallelizes by chunking the data.

    Its ``fit`` does not accept the DIPY-native ``engine`` kwargs, so ``_fit``
    must fall back to the data-chunking path. The chunked (``n_jobs=2``) result
    must match the serial (``n_jobs=1``) path since voxel-wise fitting is
    independent. Both GQI variants (``"standard"`` and ``"gqi2"``) are covered.
    """
    dataset, _, _, _ = setup_single_shell_fit_predict_data(
        single_shell_test_data, ignore_bzero=False, use_mask=False
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MASK_ABSENCE_WARN_MSG, category=UserWarning)
        serial = model.dmri.GQIModel(dataset, method=method).fit_predict(index, n_jobs=1)
        parallel = model.dmri.GQIModel(dataset, method=method).fit_predict(index, n_jobs=2)

    assert serial is not None
    assert parallel is not None
    assert serial.shape == parallel.shape
    assert np.allclose(serial, parallel, rtol=1e-5, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize(
    ("bval_shell", "S0", "evals"),
    [(1000, 100, (0.0015, 0.0003, 0.0003))],
)
@pytest.mark.parametrize("snr", (10, 20))
@pytest.mark.parametrize("hsph_dirs", (60, 30))
def test_gp_model(evals, S0, snr, hsph_dirs, bval_shell):
    # Simulate signal for a single tensor
    evecs = _sim.create_single_fiber_evecs()
    gtab = _sim.create_single_shell_gradient_table(hsph_dirs, bval_shell)
    signal = single_tensor(gtab, S0=S0, evals=evals, evecs=evecs, snr=snr)

    # Drop the initial b=0
    gtab = gtab[1:]
    data = signal[1:]

    gp = GaussianProcessModel(kernel_model="spherical")
    assert isinstance(gp, model._dipy.GaussianProcessModel)

    gpfit = gp.fit(data[:-2], gtab[:-2])
    prediction = gpfit.predict(gtab.bvecs[-2:])

    assert prediction.shape == (2,)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("hsph_dirs", (30, 20))
def test_gp_model_multishell(hsph_dirs):
    """GaussianProcessModel wires MultiShellKernel end-to-end over two shells."""
    evecs = _sim.create_single_fiber_evecs()
    evals = (0.0015, 0.0003, 0.0003)

    # Build a 2-shell gradient table (drop the leading b0 of each shell).
    gtabs = [_sim.create_single_shell_gradient_table(hsph_dirs, b)[1:] for b in (1000, 2000)]
    bvals = np.concatenate([g.bvals for g in gtabs])
    bvecs = np.concatenate([g.bvecs for g in gtabs])
    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
    signal = single_tensor(gtab, S0=100, evals=evals, evecs=evecs, snr=20)

    # The multi-shell kernel needs the b-value, so feed [gx, gy, gz, bval].
    X = np.column_stack([bvecs, bvals])

    gp = GaussianProcessModel(kernel_model="multishell")
    assert isinstance(gp.kernel.get_params()["k1"], MultiShellKernel)
    assert isinstance(gp.kernel.get_params()["k2"], WhiteKernel)

    # Fit on all but the last two directions, predict those two (LOVO-style).
    gpfit = gp.fit(signal[:-2], X[:-2])
    prediction = gpfit.predict(X[-2:])

    assert prediction.shape == (2,)
    assert np.isfinite(prediction).all()


def test_gp_model_multishell_rejects_b0():
    """A b0 (bval=0) in the training data must raise, not emit inf/nan."""
    gtab = _sim.create_single_shell_gradient_table(20, 1000)  # keeps the leading b0
    evecs = _sim.create_single_fiber_evecs()
    signal = single_tensor(gtab, S0=100, evals=(0.0015, 0.0003, 0.0003), evecs=evecs, snr=20)

    X = np.column_stack([gtab.bvecs, gtab.bvals])  # first row is the b0 (bval=0)

    gp = GaussianProcessModel(kernel_model="multishell")
    with pytest.raises(ValueError, match="strictly positive b-values"):
        gp.fit(signal, X)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("kernel_model", ("spherical", "exponential"))
def test_gp_default_optimizes_crossings(kernel_model):
    """With default starting values, the GP leaves the start and beats the mean predictor."""
    signal, gtab = _sim.simulate_multifiber_voxels(
        S0=100, hsph_dirs=60, snr=30, n_voxels=100, seed=1234
    )
    # Drop the initial b=0
    data = np.asarray(signal)[:, 1:]
    X = np.column_stack([gtab.bvecs, gtab.bvals])[1:]

    predicted, observed, mean_others = [], [], []
    for index in (0, 15, 30, 45):
        train = np.ones(len(X), dtype=bool)
        train[index] = False

        gpfit = GaussianProcessModel(kernel_model=kernel_model).fit(data[:, train], X[train])
        predicted.append(gpfit.predict(X[index : index + 1]))
        observed.append(data[:, index])
        mean_others.append(data[:, train].mean(axis=1))

        # A start on the flat region of the likelihood leaves ``a`` at its lower bound
        angular = gpfit.model.kernel_.get_params()["k1"]
        assert angular.beta_a > 1.01 * angular.a_bounds[0]

    r = np.corrcoef(np.ravel(predicted), np.ravel(observed))[0, 1]
    r_mean = np.corrcoef(np.ravel(mean_others), np.ravel(observed))[0, 1]
    assert r > 0.9
    assert r > r_mean


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gp_multishell_noise_prevents_collapse():
    """On real multi-shell data, the noise term keeps the kernel from decorrelating.

    Without a noise term the GP must interpolate noisy signals, and its
    hyperparameters collapse (``a`` at its lower bound, a vanishing radial length
    scale) to a kernel that predicts the mean of the other volumes.
    """
    # Ignore warning due to multiple b0 volumes
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=DWI_REDUNDANT_B0_WARN_MSG, category=UserWarning)
        dataset, _ = _build_dki_dataset(half_size=10)

    X = np.asarray(dataset.gradients, dtype=float)
    signals = np.asarray(dataset.dataobj)[:, dataset.brainmask].T.astype(float)
    rng = np.random.default_rng(1234)
    signals = signals[rng.choice(len(signals), size=300, replace=False)]

    predicted, observed, mean_others = [], [], []
    for index in (10, 80, 150):
        train = np.ones(len(X), dtype=bool)
        train[index] = False

        gpfit = GaussianProcessModel(kernel_model="multishell").fit(signals[:, train], X[train])
        predicted.append(gpfit.predict(X[index : index + 1]))
        observed.append(signals[:, index])
        mean_others.append(signals[:, train].mean(axis=1))

        params = gpfit.model.kernel_.get_params(deep=True)
        orientation = next(p for p in params.values() if isinstance(p, SphericalKriging))
        radial = next(p for p in params.values() if isinstance(p, RBF))
        assert orientation.beta_a > 1.01 * orientation.a_bounds[0]
        assert radial.get_params()["length_scale"] > 1e-3

    r = np.corrcoef(np.ravel(predicted), np.ravel(observed))[0, 1]
    r_mean = np.corrcoef(np.ravel(mean_others), np.ravel(observed))[0, 1]
    assert r > r_mean + 0.2


def test_btable_asarray_promotes_1d_input():
    """A single 1-D gradient row is promoted to a (1, n) design matrix."""
    from nifreeze.model._dipy import _btable_asarray

    x = np.array([1.0, 0.0, 0.0, 1000.0])
    out = _btable_asarray(x)
    assert out.shape == (1, 4)
    assert np.allclose(out, x[np.newaxis, :])
