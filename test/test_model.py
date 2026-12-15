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
"""Unit tests exercising base model."""

import builtins
import contextlib
import re
import sys
from typing import List, Union

import numpy as np
import pytest

from nifreeze import model
from nifreeze.data.base import BaseDataset
from nifreeze.data.dmri import DWI
from nifreeze.data.dmri.utils import (
    DEFAULT_MAX_S0,
    DEFAULT_MIN_S0,
)
from nifreeze.data.pet import PET
from nifreeze.model.base import (
    MASK_ABSENCE_WARN_MSG,
    PREDICTED_MAP_ERROR_MSG,
    UNSUPPORTED_MODEL_ERROR_MSG,
)


# Dummy classes to simulate model factory essential features
class DummyDMRIModel:
    def __init__(self, dataset, **kwargs):
        self._dataset = dataset
        self._kwargs = kwargs


class DummyPETModel:
    def __init__(self, dataset, **kwargs):
        self._dataset = dataset
        self._kwargs = kwargs


class DummyDataset:
    pass


class DummyDatasetNoRef:
    def __init__(self):
        # No reference or bzero here to trigger TrivialModel error
        self.brainmask = np.ones((1, 1, 1, 1)).astype(bool)


def test_base_model():

    if sys.version_info >= (3, 12):
        expected_message = re.escape(
            "Can't instantiate abstract class BaseModel without an implementation "
            "for abstract method 'fit_predict'"
        )
    else:
        expected_message = (
            "Can't instantiate abstract class BaseModel with abstract method fit_predict"
        )

    with pytest.raises(TypeError, match=expected_message):
        model.base.BaseModel(None)  # type: ignore[abstract]


@pytest.mark.parametrize("use_mask", (False, True))
def test_trivial_model(request, use_mask):
    """Check the implementation of the trivial B0 model."""
    from typing import Any

    rng = request.node.rng

    # Should not allow initialization without an oracle
    with pytest.raises(TypeError, match=PREDICTED_MAP_ERROR_MSG):
        model.TrivialModel(DummyDatasetNoRef())

    size = (2, 2, 2)
    mask = None
    context: contextlib.AbstractContextManager[Any]
    if use_mask:
        mask = np.ones(size, dtype=bool)
        context = contextlib.nullcontext()
    else:
        context = pytest.warns(UserWarning, match=MASK_ABSENCE_WARN_MSG)

    _S0 = rng.normal(size=size)

    _clipped_S0 = np.clip(
        _S0.astype("float32") / _S0.max(),
        a_min=DEFAULT_MIN_S0,
        a_max=DEFAULT_MAX_S0,
    )

    n_vols = 10

    bvecs = rng.normal(size=(n_vols, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvals = np.full((bvecs.shape[0], 1), 1000.0)
    gradients = np.hstack((bvecs, bvals))

    data = DWI(
        dataobj=rng.normal(size=(n_vols, *_S0.shape)),
        affine=np.eye(4),
        bzero=_clipped_S0,
        brainmask=mask,
        gradients=gradients,
    )

    with context:
        tmodel = model.TrivialModel(data)

    predicted = tmodel.fit_predict(4)

    assert np.all(_clipped_S0 == predicted)


def test_expectation_model(request):
    class DummySequenceDataset:
        def __init__(self, data, brainmask):
            # data_4d shape is (t,x,y,z)
            self.data = data
            self.brainmask = brainmask

        def __len__(self):
            # pretend T timepoints
            return self.data.shape[0]

        def __getitem__(self, index):
            # When index is boolean mask, emulate the original dataset behavior:
            # return a tuple whose first element is the 4D data subset
            if isinstance(index, (list, tuple, np.ndarray)):
                # Boolean indexing along time axis
                sel = np.asarray(index, dtype=bool)
                # Create subset along first axis and return as first element in tuple
                return (self.data[sel],)
            # Other cases: forward slice/index to the timepoint
            return (self.data[index],)

    # Create a dataset with a single voxel and 4 timepoints
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    _data = vals.reshape((-1, 1, 1, 1))
    _brainmask = request.node.rng.choice([True, False], size=_data.shape[1:])
    dataset = DummySequenceDataset(_data, _brainmask)

    stat = "mean"
    avg_func = getattr(np, stat)
    em_model = model.ExpectationModel(dataset, stat=stat)

    # Calling with index specified should exclude that index and return the
    # immediate value
    # exclude index 1 => use timepoints 0,2,3 -> mean of [1,3,4] = 8/3
    _index = 1
    index_mask = np.ones(len(dataset), dtype=bool)
    index_mask[_index] = False
    pred = em_model.fit_predict(index=1)
    assert np.allclose(pred, avg_func(dataset[index_mask][0], axis=0))

    # First call with index=None should compute and lock the fit
    pred = em_model.fit_predict(index=None)
    assert em_model._locked_fit is not None
    assert np.allclose(pred, em_model._locked_fit)
    assert np.allclose(pred, avg_func(_data, axis=0))
    # Calling again returns the locked fit
    pred2 = em_model.fit_predict(index=None)
    assert pred2 is pred


def test_factory_none_raises(setup_random_base_data):
    dataobj, affine, brainmask, motion, datahdr = setup_random_base_data
    dataset: BaseDataset = BaseDataset(
        dataobj=dataobj,
        affine=affine,
        brainmask=brainmask,
        motion=motion,
        datahdr=datahdr,
    )
    with pytest.raises(RuntimeError, match="No model identifier provided."):
        model.ModelFactory.init(None, dataset=dataset)


def test_model_factory_invalid_model():
    model_name = "not_a_model"
    with pytest.raises(
        NotImplementedError, match=UNSUPPORTED_MODEL_ERROR_MSG.format(model=model_name)
    ):
        model.ModelFactory.init(model_name, dataset=DummyDataset())


@pytest.mark.parametrize(
    "name, expected_cls, particular_case",
    [
        ("trivial", model.TrivialModel, "predicted"),
        ("trivial", model.TrivialModel, "reference"),
        ("trivial", model.TrivialModel, "bzero"),
        ("avg", model.ExpectationModel, None),
        ("average", model.ExpectationModel, None),
        ("mean", model.ExpectationModel, None),
    ],
)
def test_factory_variants(name, expected_cls, setup_random_base_data, particular_case):
    dataobj, affine, brainmask, motion, datahdr = setup_random_base_data

    class BaseDatasetRef(BaseDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            self.reference = kwargs["reference"]

    class BaseDatasetBzero(BaseDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            self.bzero = kwargs["bzero"]

    # Define a union of all possible dataset types
    DatasetType = Union[BaseDataset, BaseDatasetRef, BaseDatasetBzero]

    dataset: DatasetType = BaseDataset(
        dataobj=dataobj,
        affine=affine,
        brainmask=brainmask,
        motion=motion,
        datahdr=datahdr,
    )
    _kwargs = {}
    if name == "trivial":
        if particular_case == "reference":
            dataset = BaseDatasetRef(
                dataobj,
                affine,
                brainmask,
                motion,
                datahdr,
                reference=np.zeros(dataobj.shape[1:]),
            )
        elif particular_case == "bzero":
            dataset = BaseDatasetBzero(
                dataobj,
                affine,
                brainmask,
                motion,
                datahdr,
                bzero=np.zeros(dataobj.shape[1:]),
            )
        elif particular_case == "predicted":
            _kwargs = {"predicted": np.zeros(dataobj.shape[1:])}

    model_instance = model.ModelFactory.init(name, dataset=dataset, **_kwargs)
    assert isinstance(model_instance, expected_cls)


@pytest.mark.parametrize("name", ["avgdwi", "averagedwi", "meandwi"])
def test_factory_avgdwi_variants(monkeypatch, name, setup_random_dwi_data):
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    # Dummy class to simulate AverageDWIModel
    class DummyAvgDWI:
        def __init__(self, _dataset, **kwargs):
            self._dataset = _dataset
            self._kwargs = kwargs

    # Patch import for AverageDWIModel
    import sys
    import types as _types

    old_module = sys.modules.get("nifreeze.model.dmri")
    dmri_module = _types.ModuleType("nifreeze.model.dmri")
    dmri_module.AverageDWIModel = DummyAvgDWI  # type: ignore[attr-defined]
    sys.modules["nifreeze.model.dmri"] = dmri_module

    try:
        model_instance = model.ModelFactory.init(name, dataset=dataset)
        assert isinstance(model_instance, DummyAvgDWI)
    finally:
        # Restore previous state
        if old_module is not None:
            sys.modules["nifreeze.model.dmri"] = old_module
        else:
            del sys.modules["nifreeze.model.dmri"]


@pytest.mark.parametrize(
    "model_name, expected_cls",
    [
        ("gqi", DummyDMRIModel),
        ("dti", DummyDMRIModel),
        ("DTI", DummyDMRIModel),
        ("dki", DummyDMRIModel),
        ("pet", DummyPETModel),
        ("PET", DummyPETModel),
    ],
)
def test_model_factory_valid_models(monkeypatch, model_name, expected_cls):
    # Track which module names were requested by the factory
    imported_modules: List[str] = []

    # Monkeypatch import_module to return a dummy module with DTIModel, DKIModel, etc.
    class DummyDMRI:
        DTIModel = DummyDMRIModel
        DKIModel = DummyDMRIModel
        GQIModel = DummyDMRIModel

    def dummy_import_module(name):
        imported_modules.append(name)
        if name == "nifreeze.model.dmri":
            return DummyDMRI
        raise ImportError(f"Unexpected import: {name}")

    # The PET branch uses a ``from ... import`` statement, so also track
    # the module names passed to ``builtins.__import__``.
    real_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        imported_modules.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(model.pet, "BSplinePETModel", DummyPETModel)
    monkeypatch.setattr("importlib.import_module", dummy_import_module)
    monkeypatch.setattr(builtins, "__import__", tracking_import)
    model_instance = model.ModelFactory.init(model_name, dataset=DummyDataset(), extra="value")
    assert model_instance.__class__ is expected_cls
    assert isinstance(model_instance._dataset, DummyDataset)
    assert model_instance._kwargs.get("extra") == "value"

    # Check the imported modules
    if model_name.lower() == "pet":
        assert "nifreeze.model.pet" in imported_modules, (
            "Factory should import 'nifreeze.model.pet' when model_name is 'pet'"
        )
        assert "nifreeze.model.dmri" not in imported_modules, (
            "Factory should not import 'nifreeze.model.dmri' when resolving PET models"
        )
    else:
        assert "nifreeze.model.dmri" in imported_modules, (
            "Factory should import 'nifreeze.model.dmri' for dMRI model names"
        )
        assert "nifreeze.model.pet" not in imported_modules, (
            "Factory should not import 'nifreeze.model.pet' when resolving dMRI models"
        )


@pytest.mark.parametrize("name", ["pet", "PET"])
def test_factory_pet_model(name, setup_random_pet_data):
    """The factory resolves ``pet`` to :class:`~nifreeze.model.pet.BSplinePETModel`."""
    from nifreeze.data.pet import PET

    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data
    dataset = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model_instance = model.ModelFactory.init(name, dataset=dataset, n_ctrl=2, order=2)
    assert isinstance(model_instance, model.BSplinePETModel)
    assert model_instance._n_ctrl == 2
    assert model_instance._order == 2


@pytest.mark.parametrize("name", ["gp", "gpr", "gaussianprocess", "GP", "GaussianProcess"])
def test_factory_gp_variants(name, setup_random_dwi_data):
    """The factory resolves the GP aliases to :class:`~nifreeze.model.dmri.GPModel`."""
    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data

    dataset = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    # Dummy class to simulate GPModel (avoids constructing a real DIPY model)
    class DummyGP:
        def __init__(self, _dataset, **kwargs):
            self._dataset = _dataset
            self._kwargs = kwargs

    import sys
    import types as _types

    old_module = sys.modules.get("nifreeze.model.dmri")
    dmri_module = _types.ModuleType("nifreeze.model.dmri")
    dmri_module.GPModel = DummyGP  # type: ignore[attr-defined]
    sys.modules["nifreeze.model.dmri"] = dmri_module

    try:
        model_instance = model.ModelFactory.init(name, dataset=dataset, kernel_model="spherical")
        assert isinstance(model_instance, DummyGP)
        # ``kernel_model`` is forwarded through to the model constructor.
        assert model_instance._kwargs.get("kernel_model") == "spherical"
    finally:
        if old_module is not None:
            sys.modules["nifreeze.model.dmri"] = old_module
        else:
            del sys.modules["nifreeze.model.dmri"]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gpmodel_fit_predict(setup_random_dwi_data):
    """``GPModel`` fits/predicts through the wrapper (LOVO and single-fit)."""

    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data
    dwi = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    # LOVO: predict the held-out orientation.
    gp = model.dmri.GPModel(dwi, kernel_model="spherical")
    predicted = gp.fit_predict(0)
    assert predicted is not None
    assert predicted.shape == dwi_dataobj.shape[1:]
    assert np.all(np.isfinite(predicted))

    # Single-fit: locks the fit (returns None), then predicts from the locked fit.
    # GP single-fit is a self-consistency canary, so it warns.
    gp2 = model.dmri.GPModel(dwi, kernel_model="spherical")
    with pytest.warns(model.base.SingleFitCanaryWarning):
        assert gp2.fit_predict(None) is None
    assert gp2._locked_fit is True
    predicted2 = gp2.fit_predict(0)
    assert predicted2 is not None
    assert predicted2.shape == dwi_dataobj.shape[1:]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_single_fit_canary_warning(setup_random_dwi_data, setup_random_pet_data):
    """Canary models (GQI, GP) warn on single-fit; DTI, average and PET
    B-Spline do not."""
    import warnings

    dwi_dataobj, affine, brainmask_dataobj, gradients, _ = setup_random_dwi_data
    dwi = DWI(
        dataobj=dwi_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        gradients=gradients,
    )

    def warns(_model) -> bool:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _model.fit_predict(None)
        assert caught is not None
        return any(issubclass(w.category, model.base.SingleFitCanaryWarning) for w in caught)

    # Self-reconstructing models: single-fit is only a self-consistency canary.
    assert warns(model.dmri.GQIModel(dwi)) is True
    assert warns(model.dmri.GPModel(dwi, kernel_model="spherical")) is True
    # Constrained / averaging models: single-fit is a genuine operation.
    assert warns(model.dmri.DTIModel(dwi)) is False
    assert warns(model.dmri.AverageDWIModel(dwi)) is False

    # PET models
    pet_dataobj, pet_affine, pet_brainmask_dataobj, _, midframe, total_duration = (
        setup_random_pet_data
    )

    pet = PET(
        dataobj=pet_dataobj,
        affine=pet_affine,
        brainmask=pet_brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )

    assert warns(model.pet.BSplinePETModel(pet)) is False


def test_model_capability_contract():
    """The declarative capability attributes match each model's real constraints."""

    # single_fit_is_canary is modality-agnostic (lives on the base model); only
    # self-reconstructing models flip it on.
    assert model.base.BaseModel.single_fit_is_canary is False
    assert model.dmri.GQIModel.single_fit_is_canary is True
    assert model.dmri.GPModel.single_fit_is_canary is True
    assert model.pet.BasePETModel.single_fit_is_canary is False

    # The scheme/shell/b0 attributes are DWI-specific (live on BaseDWIModel).
    assert model.dmri.BaseDWIModel.requires_multishell is False
    assert model.dmri.BaseDWIModel.excludes_b0 is False
    assert model.dmri.BaseDWIModel.applicable_schemes == frozenset(
        {"single-shell", "multi-shell", "DSI"}
    )

    # DTI is a low-b tensor fit; DSI is out of scope.
    assert model.dmri.DTIModel.applicable_schemes == frozenset({"single-shell", "multi-shell"})

    # DKI needs >= 3 b-values (multi-shell only).
    assert model.dmri.DKIModel.requires_multishell is True
    assert model.dmri.DKIModel.applicable_schemes == frozenset({"multi-shell"})

    # GQI drops b=0 volumes.
    assert model.dmri.GQIModel.excludes_b0 is True

    # GP targets orientation data (kernel picks the concrete scheme).
    assert model.dmri.GPModel.applicable_schemes == frozenset({"single-shell", "multi-shell"})

    # Closed-form LOVO models never see the held-out volume, so single-fit is genuine.
    assert model.dmri.GPLOOModel.single_fit_is_canary is False
    assert model.dmri.GPLOOModel.applicable_schemes == model.dmri.GPModel.applicable_schemes
    assert model.dmri.GQIKRRModel.single_fit_is_canary is False
    assert model.dmri.GQIKRRModel.excludes_b0 is True
    assert "DSI" in model.dmri.GQIKRRModel.applicable_schemes


def test_factory_initializations(datadir):
    """Check that the two different initialisations result in the same models"""

    # Load test data
    dmri_dataset = DWI.from_filename(datadir / "dwi.h5")

    modelargs = {
        "atol_low": 25,
        "atol_high": 25,
        "detrend": True,
        "stat": "mean",
    }
    # Direct initialisation
    model1 = model.AverageDWIModel(dmri_dataset, **modelargs)  # type: ignore[arg-type]

    # Initialisation via ModelFactory
    model2 = model.ModelFactory.init(model="avgdwi", dataset=dmri_dataset, **modelargs)

    assert model1._dataset == model2._dataset
    assert model1._detrend == model2._detrend
    assert model1._atol_low == model2._atol_low
    assert model1._atol_high == model2._atol_high
    assert model1._stat == model2._stat
