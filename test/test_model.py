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

import contextlib
import re
import sys
from importlib import import_module
from types import MappingProxyType
from typing import Union

import numpy as np
import pytest

from nifreeze import model
from nifreeze.data.base import BaseDataset
from nifreeze.data.dmri import DWI
from nifreeze.data.dmri.utils import (
    DEFAULT_MAX_S0,
    DEFAULT_MIN_S0,
)
from nifreeze.model.base import (
    _CANONICAL_NAMES,
    _MODEL_CAPABILITIES,
    _MODEL_REGISTRY,
    MASK_ABSENCE_WARN_MSG,
    MISSING_DATASET_ERROR_MSG,
    NO_MODEL_IDENTIFIER_ERROR_MSG,
    PREDICTED_MAP_ERROR_MSG,
    SUPPORTED_MODELS_SUFFIX_MSG,
    UNSUPPORTED_MODEL_ERROR_MSG,
    ModelCapabilities,
    ModelFactory,
    _build_model_capabilities,
    _infer_modalities,
)


class _DummyModel:
    def __init__(self, dataset, **kwargs):
        self.dataset = dataset
        self.kwargs = kwargs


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


def test_registry_canonical_names():
    """Ensure canonical names and values are present in the model registry."""
    orphan_keys = set(_CANONICAL_NAMES) - set(_MODEL_REGISTRY)
    orphan_targets = set(_CANONICAL_NAMES.values()) - set(_MODEL_REGISTRY)

    assert not orphan_keys, f"Unregistered canonical keys: {sorted(orphan_keys)}"
    assert not orphan_targets, f"Unregistered canonical targets: {sorted(orphan_targets)}"


@pytest.mark.parametrize(("key", "target"), sorted(_MODEL_REGISTRY.items()))
def test_registry_targets_importable(key, target):
    """Verify every registered (module, class) target can be imported."""
    module_name, class_name = target
    module = import_module(module_name)

    assert hasattr(module, class_name), f"{key!r} missing {class_name} in {module_name}"


def test_registry_read_only_and_internal_mapping_match():
    """Verify ModelFactory.registry() returns a read-only copy of the registry."""
    reg = ModelFactory.registry()

    assert isinstance(reg, MappingProxyType)
    assert dict(reg) == _MODEL_REGISTRY
    with pytest.raises(TypeError):
        reg["custom"] = ("nifreeze.model.base", "TrivialModel")


def test_factory_supported_models_with_aliases():
    """Verify supported_models(include_aliases=True) matches all registry keys."""
    models = ModelFactory.supported_models(include_aliases=True)

    assert isinstance(models, tuple)
    assert tuple(sorted(models)) == models
    assert len(models) == len(_MODEL_REGISTRY)
    assert set(models) == set(_MODEL_REGISTRY)


def test_supported_models_canonical_exact_match():
    """Verify supported_models(include_aliases=False) returns canonical keys."""
    models = ModelFactory.supported_models(include_aliases=False)
    expected = tuple(sorted(set(_CANONICAL_NAMES.values())))

    assert isinstance(models, tuple)
    assert models == expected


def test_registry_aliases_by_class_exhaustive_partition():
    """Verify aliases_by_class() partitions every registry key without drift."""
    grouped = ModelFactory.aliases_by_class()
    expected_classes = {cls_name for _, cls_name in _MODEL_REGISTRY.values()}

    assert set(grouped) == expected_classes

    flattened = [key for keys in grouped.values() for key in keys]
    assert len(flattened) == len(_MODEL_REGISTRY)
    assert set(flattened) == set(_MODEL_REGISTRY)

    for keys in grouped.values():
        assert tuple(sorted(keys)) == keys


@pytest.mark.parametrize(
    ("class_name", "expected_aliases"),
    sorted(
        (
            cls_name,
            tuple(sorted(k for k, (_, c) in _MODEL_REGISTRY.items() if c == cls_name)),
        )
        for cls_name in {c for _, c in _MODEL_REGISTRY.values()}
    ),
)
def test_registry_aliases(class_name, expected_aliases):
    """Verify aliases_by_class() groups each class with its expected keys."""
    grouped = ModelFactory.aliases_by_class()

    assert grouped[class_name] == expected_aliases


@pytest.mark.parametrize(
    ("module_name", "expected"),
    [
        ("nifreeze.model.dmri", (True, False, False)),
        ("nifreeze.model.pet", (False, True, False)),
        ("nifreeze.model.fmri", (False, False, True)),
        ("nifreeze.model.base", (True, True, True)),
        ("nifreeze.model.other", (False, False, False)),
    ],
)
def test_infer_modalities(module_name, expected):
    """Verify modality inference across known, base, and unknown modules."""
    assert _infer_modalities(module_name) == expected


def test_build_model_capabilities(monkeypatch):
    """Verify capability builder deduplicates aliases and applies overrides."""
    registry = {
        "dti": ("nifreeze.model.dmri", "DTIModel"),
        "dti-alias": ("nifreeze.model.dmri", "DTIModel"),
        "base": ("nifreeze.model.base", "TrivialModel"),
        "lovo": ("nifreeze.model.dmri", "GPLOOModel"),
        "override": ("nifreeze.model.pet", "SpecialModel"),
    }
    monkeypatch.setattr(
        "nifreeze.model.base._MODALITY_OVERRIDES",
        {"SpecialModel": (True, False, True)},
    )
    monkeypatch.setattr(
        "nifreeze.model.base._CLOSED_FORM_LOVO_CLASSES",
        frozenset({"GPLOOModel"}),
    )

    caps = _build_model_capabilities(registry)

    assert set(caps) == {"DTIModel", "TrivialModel", "GPLOOModel", "SpecialModel"}
    assert caps["DTIModel"] == ModelCapabilities(dmri=True)
    assert caps["TrivialModel"] == ModelCapabilities(dmri=True, pet=True, fmri=True)
    assert caps["GPLOOModel"] == ModelCapabilities(dmri=True, closed_form_lovo=True)
    assert caps["SpecialModel"] == ModelCapabilities(dmri=True, fmri=True)


def test_registry_capabilities_exact_match():
    """Ensure capability metadata covers every registered model class without extras."""
    registered_classes = {cls_name for _, cls_name in _MODEL_REGISTRY.values()}
    capability_classes = set(_MODEL_CAPABILITIES)

    missing = sorted(registered_classes - capability_classes)
    extra = sorted(capability_classes - registered_classes)

    assert not missing, f"Missing capability metadata for classes: {missing}"
    assert not extra, f"Capability metadata for unregistered classes: {extra}"


@pytest.mark.parametrize("class_name", sorted(_MODEL_CAPABILITIES))
def test_registry_capabilities_valid_entries(class_name):
    """Verify every capability entry is well-typed and enables at least one modality."""
    caps = _MODEL_CAPABILITIES[class_name]

    assert isinstance(caps, ModelCapabilities), (
        f"{class_name}: expected ModelCapabilities, got {type(caps).__name__}"
    )
    assert caps.dmri or caps.pet or caps.fmri, (
        f"{class_name}: must enable at least one modality (dmri, pet, fmri)"
    )


def test_factory_none_raises(setup_random_base_data):
    with pytest.raises(RuntimeError, match=NO_MODEL_IDENTIFIER_ERROR_MSG):
        ModelFactory.init(None, dataset=object())

    dataobj, affine, brainmask, motion, datahdr = setup_random_base_data
    dataset: BaseDataset = BaseDataset(
        dataobj=dataobj,
        affine=affine,
        brainmask=brainmask,
        motion=motion,
        datahdr=datahdr,
    )
    with pytest.raises(RuntimeError, match=NO_MODEL_IDENTIFIER_ERROR_MSG):
        model.ModelFactory.init(None, dataset=dataset)


@pytest.mark.parametrize("model_key", ["not_a_model", "unknown", "s0_missing", "foo-bar"])
def test_factory_invalid_model(model_key):
    expected_prefix = UNSUPPORTED_MODEL_ERROR_MSG.format(model=model_key)
    expected_suffix = SUPPORTED_MODELS_SUFFIX_MSG.split(":", maxsplit=1)[0]

    with pytest.raises(NotImplementedError) as exc_info:
        ModelFactory.init(model_key, dataset=object())

    msg = str(exc_info.value)
    assert expected_prefix in msg
    assert expected_suffix in msg


@pytest.mark.parametrize("model_key", ["trivial", "s0", "gqi"])
def test_factory_missing_dataset_raises(model_key):
    with pytest.raises(KeyError, match=MISSING_DATASET_ERROR_MSG):
        ModelFactory.init(model_key)


@pytest.mark.parametrize("uppercase", [False, True])
@pytest.mark.parametrize(("model_key", "target"), sorted(_MODEL_REGISTRY.items()))
def test_factory_init_success(monkeypatch, model_key, target, uppercase):
    from types import SimpleNamespace

    expected_module, expected_class = target
    dataset = object()
    imported = []

    def fake_import(module_name):
        imported.append(module_name)
        return SimpleNamespace(**{expected_class: _DummyModel})

    monkeypatch.setattr("nifreeze.model.base.import_module", fake_import)

    key = model_key.upper() if uppercase else model_key
    instance = ModelFactory.init(key, dataset=dataset, extra=1)

    assert imported == [
        expected_module
    ]  # Check that the factory requests only the registered module
    assert isinstance(instance, _DummyModel)
    assert instance.dataset is dataset
    assert instance.kwargs == {"extra": 1}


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
def test_single_fit_canary_warning(setup_random_dwi_data):
    """Canary models (GQI, GP) warn on single-fit; DTI and average do not."""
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


def test_model_capability_contract():
    """The declarative capability attributes match each model's real constraints."""

    # single_fit_is_canary is modality-agnostic (lives on the base model); only
    # self-reconstructing models flip it on.
    assert model.base.BaseModel.single_fit_is_canary is False
    assert model.dmri.GQIModel.single_fit_is_canary is True
    assert model.dmri.GPModel.single_fit_is_canary is True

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
