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
"""Base infrastructure for nifreeze's models."""

from abc import ABC, ABCMeta, abstractmethod
from importlib import import_module
from types import MappingProxyType
from typing import Any, NamedTuple, Protocol
from warnings import warn

import numpy as np

from nifreeze.data.base import BaseDataset

NO_MODEL_IDENTIFIER_ERROR_MSG = "No model identifier provided."
"""Error message when no model identifier is passed to the factory."""
MISSING_DATASET_ERROR_MSG = "Missing required keyword argument 'dataset'."
"""Error message when the required dataset argument is omitted."""
SUPPORTED_MODELS_SUFFIX_MSG = "Supported keys: {supported}."
"""Suffix listing valid model identifiers in unsupported-model errors."""
MASK_ABSENCE_WARN_MSG = (
    "No mask provided; consider using a mask to avoid issues in model optimization."
)
"""Mask warning message."""
PREDICTED_MAP_ERROR_MSG = "This model requires the predicted map at initialization"
"""Oracle requirement error message."""
UNSUPPORTED_MODEL_ERROR_MSG = "Unsupported model <{model}>."
"""Unsupported model error message"""
SINGLE_FIT_CANARY_MSG = (
    "Single-fit for this model is a self-consistency check (canary): the held-out "
    "volume is also in the training set, so it is reproduced near-perfectly. It "
    "validates the implementation rather than being a genuine prediction."
)
"""Single-fit canary warning message."""

_MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "trivial": ("nifreeze.model.base", "TrivialModel"),
    "bzero": ("nifreeze.model.base", "TrivialModel"),
    "s0": ("nifreeze.model.base", "TrivialModel"),
    "avg": ("nifreeze.model.base", "ExpectationModel"),
    "average": ("nifreeze.model.base", "ExpectationModel"),
    "mean": ("nifreeze.model.base", "ExpectationModel"),
    "avgdwi": ("nifreeze.model.dmri", "AverageDWIModel"),
    "averagedwi": ("nifreeze.model.dmri", "AverageDWIModel"),
    "meandwi": ("nifreeze.model.dmri", "AverageDWIModel"),
    "dti": ("nifreeze.model.dmri", "DTIModel"),
    "dki": ("nifreeze.model.dmri", "DKIModel"),
    "gqi": ("nifreeze.model.dmri", "GQIModel"),
    "gp": ("nifreeze.model.dmri", "GPModel"),
    "gpr": ("nifreeze.model.dmri", "GPModel"),
    "gaussianprocess": ("nifreeze.model.dmri", "GPModel"),
    "gp-loo": ("nifreeze.model.dmri", "GPLOOModel"),
    "gploo": ("nifreeze.model.dmri", "GPLOOModel"),
    "gqi-krr": ("nifreeze.model.dmri", "GQIKRRModel"),
    "gqikrr": ("nifreeze.model.dmri", "GQIKRRModel"),
    "pet": ("nifreeze.model.pet", "BSplinePETModel"),
}

_CANONICAL_NAMES: dict[str, str] = {
    "trivial": "trivial",
    "avg": "avg",
    "avgdwi": "avgdwi",
    "dti": "dti",
    "dki": "dki",
    "gqi": "gqi",
    "gp": "gp",
    "gp-loo": "gp-loo",
    "gqi-krr": "gqi-krr",
    "pet": "pet",
}


class ModelCapabilities(NamedTuple):
    dmri: bool = False
    pet: bool = False
    fmri: bool = False
    closed_form_lovo: bool = False


def _infer_modalities(module_name: str) -> tuple[bool, bool, bool]:
    """Infer ``(dmri, pet, fmri)`` modality flags from a model module path.

    Parameters
    ----------
    module_name : :obj:`str`
        Importable module path of the model class.

    Returns
    -------
    :obj:`tuple`
        Boolean tuple ``(dmri, pet, fmri)`` inferred from ``module_name``.
    """
    if module_name.endswith(".dmri"):
        return True, False, False
    if module_name.endswith(".pet"):
        return False, True, False
    if module_name.endswith(".fmri"):
        return False, False, True
    if module_name.endswith(".base"):
        # Base models are cross-modality unless explicitly narrowed
        return True, True, True
    return False, False, False


def _build_model_capabilities(
    registry: dict[str, tuple[str, str]],
) -> dict[str, ModelCapabilities]:
    """Build deduplicated ``ModelCapabilities`` entries from a model registry.

    Parameters
    ----------
    registry : :obj:`dict`
        Mapping from model alias/key to ``(module_name, class_name)``.

    Returns
    -------
    :obj:`dict`
        Mapping from model class name to its inferred/overridden capabilities.
    """
    caps: dict[str, ModelCapabilities] = {}
    for module_name, class_name in registry.values():
        if class_name in caps:
            continue
        dmri, pet, fmri = _MODALITY_OVERRIDES.get(class_name, _infer_modalities(module_name))
        caps[class_name] = ModelCapabilities(
            dmri=dmri,
            pet=pet,
            fmri=fmri,
            closed_form_lovo=class_name in _CLOSED_FORM_LOVO_CLASSES,
        )
    return caps


_CLOSED_FORM_LOVO_CLASSES = frozenset({"GPLOOModel", "GQIKRRModel"})

_MODALITY_OVERRIDES: dict[str, tuple[bool, bool, bool]] = {
    "AverageDWIModel": (True, False, False),
}

_MODEL_CAPABILITIES: dict[str, ModelCapabilities] = _build_model_capabilities(_MODEL_REGISTRY)


class FittingModel(Protocol):
    """Interface for external models passed to the fitting helper.

    These models are distinct from NiFreeze's ``BaseModel``: they expose ``fit`` rather
    than ``fit_predict``.
    """

    def fit(self, data: np.ndarray, **kwargs: Any) -> Any:
        """Fit the model to data and return the fitted object."""
        ...


class PredictingModel(Protocol):
    """Interface for fitted external models passed to the prediction helper.

    These objects expose ``predict`` rather than NiFreeze's ``fit_predict``.
    """

    def predict(self, **kwargs: Any) -> Any:
        """Predict using the supplied model-specific arguments."""
        ...


class SingleFitCanaryWarning(UserWarning):
    """Single-fit for this model only makes sense as a self-consistency canary."""


class ModelFactory:
    """A factory for instantiating data models."""

    @staticmethod
    def init(model: str | None = None, **kwargs: Any) -> "BaseModel":
        """
        Instantiate a diffusion model.

        Parameters
        ----------
        model : :obj:`str` or :obj:`None`, optional
            Case-insensitive model identifier or alias. Call
            :meth:`supported_models` or :meth:`aliases_by_class` at runtime to
            discover available keys without risking stale documentation.
        **kwargs
            Keyword arguments forwarded to the target model constructor,
            including ``dataset`` (and model-specific options such as
            ``kernel_model`` for :obj:`~nifreeze.model.dmri.GPModel`).

        Return
        ------
        model : :obj:`~dipy.reconst.ReconstModel`
            A model object compliant with DIPY's interface.

        Raises
        ------
        :exc:`RuntimeError`
            If ``model`` is ``None`` (see :data:`NO_MODEL_IDENTIFIER_ERROR_MSG`).
        :exc:`NotImplementedError`
            If ``model`` is not registered in the factory (see
            :data:`UNSUPPORTED_MODEL_ERROR_MSG`).
        :exc:`KeyError`
            If ``dataset`` is missing from ``kwargs`` (see
            :data:`MISSING_DATASET_ERROR_MSG`).
        """
        if model is None:
            raise RuntimeError(NO_MODEL_IDENTIFIER_ERROR_MSG)

        key = model.lower()
        target = _MODEL_REGISTRY.get(key)
        if target is None:
            supported = ", ".join(ModelFactory.supported_models())
            raise NotImplementedError(
                f"{UNSUPPORTED_MODEL_ERROR_MSG.format(model=model)} "
                f"{SUPPORTED_MODELS_SUFFIX_MSG.format(supported=supported)}"
            )

        if "dataset" not in kwargs:
            raise KeyError(MISSING_DATASET_ERROR_MSG)

        dataset = kwargs.pop("dataset")

        module_name, class_name = target
        module = import_module(module_name)
        model_cls: type[BaseModel] = getattr(module, class_name)
        return model_cls(dataset, **kwargs)

    @staticmethod
    def registry() -> MappingProxyType[str, tuple[str, str]]:
        """Return a read-only view of the internal model registry.

        Returns
        -------
        :obj:`~types.MappingProxyType`
            Read-only mapping from lowercase model keys to
            ``(module_name, class_name)`` pairs.
        """
        return MappingProxyType(_MODEL_REGISTRY)

    @classmethod
    def supported_models(cls, *, include_aliases: bool = True) -> tuple[str, ...]:
        """Return supported model identifiers in sorted order.

        Parameters
        ----------
        include_aliases : :obj:`bool`, optional
            If ``True``, include all registered alias keys. If ``False``, return
            only canonical model identifiers.

        Returns
        -------
        :obj:`tuple` of :obj:`str`
            Sorted model identifiers accepted by :meth:`init`.
        """
        if include_aliases:
            return tuple(sorted(_MODEL_REGISTRY))
        return tuple(sorted(set(_CANONICAL_NAMES.values())))

    @classmethod
    def aliases_by_class(cls) -> dict[str, tuple[str, ...]]:
        """Group registered model identifiers by target class name.

        Returns
        -------
        :obj:`dict` of :obj:`str` to :obj:`tuple` of :obj:`str`
            Mapping from target model class name to a sorted tuple of
            registered keys and aliases.
        """
        grouped: dict[str, list[str]] = {}
        for key, (_, class_name) in _MODEL_REGISTRY.items():
            grouped.setdefault(class_name, []).append(key)
        return {name: tuple(sorted(keys)) for name, keys in sorted(grouped.items())}


class BaseModel(ABC):
    """
    Defines the interface and default methods.

    Implements the interface of :obj:`dipy.reconst.base.ReconstModel`.
    Instead of inheriting from the abstract base, this implementation
    follows type adaptation principles, as it is easier to maintain
    and to read (see https://www.youtube.com/watch?v=3MNVP9-hglc).

    """

    __metaclass__ = ABCMeta

    single_fit_is_canary: bool = False
    """Whether single-fit only makes sense as a self-consistency canary (see
    :meth:`_warn_single_fit_canary`)."""

    __slots__ = {
        "_dataset": "The NiFreeze dataset instance this model operates on",
        "_locked_fit": (
            "If resolves ``True`` as a boolean, indicates that the "
            "single-fit (locked) state is active. "
            "See :obj:`~nifreeze.model.base.BaseModel.fit_predict` "
            "for a description of the single-fit mode."
        ),
    }

    _locked_fit: np.ndarray | bool | None

    def __init__(self, dataset: BaseDataset[Any], **kwargs: Any) -> None:
        self._locked_fit = None
        self._dataset = dataset
        # Warn if mask not present
        if dataset.brainmask is None:
            warn(MASK_ABSENCE_WARN_MSG, stacklevel=2)

    @abstractmethod
    def fit_predict(self, index: int | None = None, **kwargs: Any) -> np.ndarray | None:
        """
        Fit and predict the indicated index of the dataset (abstract signature).

        In the default Leave-One-Volume-Out (LOVO) mode, ``index`` names the
        volume to hold out: the model is fit on every *other* volume and used to
        predict the held-out one. This held-out independence sets a base to
        claim that predictions are *unbiased*.

        If ``index`` is :obj:`None`, the model is executed in *single-fit mode*:
        it is fit **once** on all available data (no volume held out). The fit
        is *locked* (``_locked_fit`` evaluates to true), such that later calls
        reuse the fit object without refitting.

        Parameters
        ----------
        index : :obj:`int`, optional
            The volume index to hold out and predict (LOVO mode).
            If :obj:`None`, single-fit mode is used and no held-out prediction is
            produced.

        """
        return None

    def update(self, index: int) -> None:
        """
        Refresh what the model holds about volume ``index`` after the dataset changed it.

        The estimator calls this after writing a realigned volume (and b-vector)
        into the dataset the model was built on. Models that read the dataset on
        every fit need nothing; models that cache the data override this.

        Parameters
        ----------
        index : :obj:`int`
            The volume that changed.

        """
        return None

    def set_dataset(self, dataset: BaseDataset[Any]) -> None:
        """
        Read another version of the same volumes, such as the realigned view.

        The estimator calls this on a model instance built on the dataset it
        estimates, so that instances train on the realigned view as models given
        by name do. Cached data are refreshed with :meth:`update`.

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.base.BaseDataset`
            A dataset with the same volumes, in the same order.

        """
        self._dataset = dataset
        for index in range(len(dataset)):
            self.update(index)

    def _warn_single_fit_canary(self) -> None:
        """Warn if single-fit for this model is only a self-consistency canary."""
        if self.single_fit_is_canary:
            warn(SINGLE_FIT_CANARY_MSG, SingleFitCanaryWarning, stacklevel=3)


class TrivialModel(BaseModel):
    """A trivial model that returns a given map always."""

    def __init__(
        self, dataset: BaseDataset[Any], predicted: np.ndarray | None = None, **kwargs: Any
    ) -> None:
        super().__init__(dataset, **kwargs)
        self._locked_fit = (
            predicted
            if predicted is not None
            # Infer from dataset if not provided at initialization
            else getattr(dataset, "reference", getattr(dataset, "bzero", None))
        )

        if self._locked_fit is None:
            raise TypeError(PREDICTED_MAP_ERROR_MSG)

    def fit_predict(self, *_: Any, **kwargs: Any) -> np.ndarray | None:
        """Return the reference map."""

        # No need to check fit (if not fitted, has raised already)
        if isinstance(self._locked_fit, np.ndarray):
            return self._locked_fit
        return None


class ExpectationModel(BaseModel):
    """A trivial model that returns an expectation map (for example, average)."""

    __slots__ = ("_stat",)

    def __init__(self, dataset: BaseDataset[Any], stat: str = "median", **kwargs: Any) -> None:
        super().__init__(dataset, **kwargs)
        self._stat = stat

    def fit_predict(self, index: int | None = None, **kwargs: Any) -> np.ndarray:
        """
        Return the expectation map.

        Parameters
        ----------
        index : :obj:`int`
            The volume index that is left-out in fitting, and then predicted.

        """

        if self._locked_fit is not None:
            return np.asarray(self._locked_fit)

        # Select the summary statistic
        avg_func = getattr(np, kwargs.pop("stat", self._stat))

        # Create index mask
        index_mask = np.ones(len(self._dataset), dtype=bool)

        if index is not None:
            index_mask[index] = False
            # Calculate the average
            return np.asarray(avg_func(self._dataset[index_mask][0], axis=0))

        self._locked_fit = avg_func(self._dataset[index_mask][0], axis=0)
        return np.asarray(self._locked_fit)
