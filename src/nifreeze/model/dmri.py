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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY kIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#

from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
from dipy.core.gradients import check_multi_b, gradient_table_from_bvals_bvecs
from joblib import Parallel, delayed
from sklearn.gaussian_process.kernels import Kernel

from nifreeze.data.dmri import DWI
from nifreeze.data.dmri.utils import (
    DEFAULT_LOWB_THRESHOLD,
    DEFAULT_MIN_S0,
    DTI_MIN_ORIENTATIONS,
    find_shelling_scheme,
)
from nifreeze.data.filtering import BVAL_ATOL, dwi_select_shells, grand_mean_normalization
from nifreeze.model._dipy import GP_JITTER, GaussianProcessModel
from nifreeze.model.base import BaseModel, ExpectationModel
from nifreeze.model.gpr import uses_bvalue
from nifreeze.model.gqi import DEFAULT_RIDGE
from nifreeze.model.lovo import (
    DEFAULT_KRR_LAMBDA_GRID,
    ClosedFormLOVOMixin,
    fit_pooled_hyperparameters,
    kernel_with_hyperparameters,
    load_hyperparameters,
    select_krr_lambda,
)

DEFAULT_S0_CLIP_PERCENTILE = 98
"""Upper percentile threshold for non-diffusion-weighted signal estimation."""
DWI_OBJECT_ERROR_MSG = "Dataset MUST be a DWI object."
"""dMRI object error message."""
DWI_GTAB_ERROR_MSG = "Dataset MUST have a gradient table."
"""dMRI gradient table error message."""
DWI_SIZE_ERROR_MSG = "DWI dataset is too small ({directions} directions)."
"""dMRI dataset size error message."""
DWI_DKI_SHELL_ERROR_MSG = """\
DKI requires at least 3 b-values (which can include b=0)."""
"""dMRI dataset DKI model insufficient shells error message."""


def _exec_fit(model, data, chunk=None, **kwargs):
    return model.fit(data, **kwargs), chunk


def _exec_predict(model, chunk=None, **kwargs):
    """Propagate model parameters and call predict."""
    return np.squeeze(model.predict(**kwargs)), chunk


def _compute_data_mask(
    shape: tuple,
    brainmask: np.ndarray | None = None,
    bzero: np.ndarray | None = None,
    ignore_bzero: bool = False,
    default_min_S0: float = DEFAULT_MIN_S0,
) -> np.ndarray:
    """Compute the data mask for the given volume shape.

    If no ``brainmask`` is provided, a default mask (all :obj:`True`) is
    created. If ``b0`` data is not to be ignored, values where the ``b0`` is
    below ``default_min_S0`` are set to :obj:`False` in the mask.

    Parameters
    ----------
    shape : :obj:`tuple`
        DWI volume shape (3D).
    brainmask : :obj:`~numpy.ndarray`
        Brainmask.
    bzero : :obj:`~numpy.ndarray`
        ``b0`` data.
    ignore_bzero : :obj:`bool`, optional
        :obj:`True` to ignore ``b0``.
    default_min_S0 : :obj:`float`, optional
        Minimum S0 value to consider when ``b0`` data is not ignored.

    Returns
    -------
    :obj:`~numpy.ndarray`
        The computed data mask.
    """
    # Use a copy of the brainmask if available, else create a default mask
    data_mask = brainmask.copy() if brainmask is not None else np.ones(shape, dtype=bool)

    # Modify the mask if b0 is not ignored
    if not ignore_bzero and bzero is not None:
        data_mask[bzero < default_min_S0] = False

    return data_mask


def _compute_S0(
    dwi_dataobj: np.ndarray,
    data_mask: np.ndarray,
    bzero: np.ndarray | None = None,
    ignore_bzero: bool = False,
    default_percentile: int = DEFAULT_S0_CLIP_PERCENTILE,
) -> np.ndarray:
    """Compute the DWI ``S0`` value (non-diffusion-weighted signal).

    Generates an array of the same size as the number of voxels in the
    ``data_mask`` that are marked as ``True``. All values in the ``S0`` array
    are set to the rounded value of the specified percentile of the
    non-diffusion-weighted image data (``bzero``) within the region defined by
    the ``data_mask``.

    Parameters
    ----------
    dwi_dataobj : :obj:`~numpy.ndarray`
        DWI data, ``(N, X, Y, Z)``.
    data_mask : :obj:`~numpy.ndarray`
        The mask to apply on the data.
    bzero : :obj:`~numpy.ndarray`
        ``b0`` data.
    ignore_bzero : :obj:`bool`, optional
        :obj:`True` to ignore ``b0``.
    default_percentile : :obj:`int`, optional
        Percentile threshold for S0 computation.

    Returns
    -------
    :obj:`~numpy.ndarray`
        The S0 signal array.
    """

    # By default, set S0 to the q-th percentile of the DWI data within mask
    S0 = np.full(
        data_mask.sum(),
        np.round(np.percentile(dwi_dataobj[:, data_mask], default_percentile)),
    )

    # Modify S0 if b0 is not ignored
    if not ignore_bzero and bzero is not None:
        S0 = bzero[data_mask]

    return S0


def _masked_volumes(
    dataobj: np.ndarray, volumes: np.ndarray, voxels: np.ndarray | None = None
) -> np.ndarray:
    """Gather volumes at the selected voxels into a voxels-by-volumes array.

    Reads one volume at a time from the ``(N, X, Y, Z)`` data object, so the only
    allocation is the C-contiguous result, where each voxel's signal is contiguous
    (the volumes-last layout DIPY and the GP expect). Voxels follow the C order of
    ``volume[voxels]``.

    Parameters
    ----------
    dataobj : :obj:`~numpy.ndarray`
        The dataset's ``(N, X, Y, Z)`` data object.
    volumes : :obj:`~numpy.ndarray`
        Boolean mask of the ``N`` volumes to gather.
    voxels : :obj:`~numpy.ndarray`, optional
        Boolean ``(X, Y, Z)`` mask of the voxels to gather (all if :obj:`None`).

    Returns
    -------
    :obj:`~numpy.ndarray`
        Array of shape ``(n_voxels, n_volumes)``.

    """
    rows = np.flatnonzero(volumes)
    flat = dataobj.reshape(dataobj.shape[0], -1)
    cols = slice(None) if voxels is None else np.flatnonzero(voxels)
    n_voxels = flat.shape[1] if voxels is None else int(np.count_nonzero(voxels))
    out = np.empty((n_voxels, rows.size), dtype=dataobj.dtype)
    for j, i in enumerate(rows):
        out[:, j] = flat[i, cols]
    return out


def _append_bzero(dataobj, gtab, bzero=None):
    """Append a b-zero volume to diffusion data and update the gradient table.

    If provided, appends a b-zero (non-diffusion-weighted) volume to the
    diffusion data and updates the gradient table accordingly by adding
    a b-value of 0 and a corresponding zero vector.

    Parameters
    ----------
    dataobj : :obj:`~numpy.ndarray`
        Diffusion-weighted imaging data, with volumes on the last axis (as DIPY
        expects; e.g., the ``(n_voxels, n_volumes)`` output of
        :func:`_masked_volumes`).
    gtab : :obj:`~dipy.core.gradients.GradientTable`
        Gradient table object containing b-values and b-vectors corresponding
        to the input data.
    bzero : :obj:`~numpy.ndarray`, optional
        B-zero volume with shape matching ``dataobj[..., 0]``. If :obj:`None`,
        no volume is appended and the original data and gradient table are
        returned unchanged.

    Returns
    -------
    data : :obj:`~numpy.ndarray`
        Diffusion data with the b-zero volume appended (if ``bzero`` was not
        :obj:`None`).
    gtab : :obj:`~dipy.core.gradients.GradientTable`
        Updated gradient table with an additional b-value of 0 and zero vector
        if  ``bzero`` was not :obj:`None`, otherwise a new gradient table object
        with the same values.
    """

    data = dataobj
    bvals = gtab.bvals
    bvecs = gtab.bvecs
    if bzero is not None:
        data = np.concatenate([dataobj, bzero[..., np.newaxis]], axis=-1)
        bvals = np.concatenate([bvals, np.asarray([0])])
        bvecs = np.concatenate([bvecs, np.zeros([1, 3])])

    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)

    return data, gtab


class BaseDWIModel(BaseModel):
    """Interface and default methods for DWI models."""

    applicable_schemes: frozenset[str] = frozenset({"single-shell", "multi-shell", "DSI"})
    """Acquisition schemes (as labelled by
    :func:`~nifreeze.data.dmri.utils.find_shelling_scheme`) the model supports."""
    requires_multishell: bool = False
    """Whether the model requires more than one non-zero shell."""
    excludes_b0: bool = False
    """Whether ``b=0`` volumes are excluded from fitting/prediction."""
    predicts_with_fitted_S0: bool = False
    """Whether predictions use the ``S0`` estimated by the fit, not the measured ``b=0``."""

    __slots__ = {
        "_max_b": "The maximum b-value supported by the model",
        "_data_mask": "A mask for the voxels that will be fitted and predicted",
        "_S0": "The S0 (b=0 reference signal) that will be fed into DIPY models",
        "_model_class": "Defining a model class, DIPY models are instantiated automagically",
        "_modelargs": "Arguments acceptable by the underlying DIPY-like model",
        "_model_kwargs": "Construction kwargs (filtered by ``_modelargs``) forwarded to the model",
        "_models": "List with one or more (if parallel execution) model instances",
    }

    def __init__(self, dataset: DWI, max_b: float | int | None = None, **kwargs):
        """Initialization.

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.dmri.base.DWI`
            Reference to a DWI object.

        """

        # Duck typing, instead of explicitly testing for DWI type
        if not hasattr(dataset, "bzero"):
            raise TypeError(DWI_OBJECT_ERROR_MSG)

        if not hasattr(dataset, "gradients") or dataset.gradients is None:
            raise ValueError(DWI_GTAB_ERROR_MSG)

        if len(dataset) < DTI_MIN_ORIENTATIONS:
            raise ValueError(DWI_SIZE_ERROR_MSG.format(directions=dataset.gradients.shape[0]))

        model_str = getattr(self, "_model_class", "")
        if "DiffusionKurtosisModel" in model_str:
            bvals = dataset.gradients[:, -1]
            bvecs = dataset.gradients[:, :-1]
            # The fit appends the b0 (if any) as one more volume
            if dataset.bzero is not None:
                bvals = np.concatenate([bvals, np.asarray([0])])
                bvecs = np.concatenate([bvecs, np.zeros([1, 3])])
            gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
            enough_b = check_multi_b(gtab, 3, non_zero=False)
            if not enough_b:
                raise ValueError(DWI_DKI_SHELL_ERROR_MSG)

        if max_b is not None and max_b > DEFAULT_LOWB_THRESHOLD:
            self._max_b = max_b

        ignore_bzero = kwargs.pop("ignore_bzero", False)

        # Compute the data mask (ignores or uses b0 as specified)
        self._data_mask = _compute_data_mask(
            dataset.shape3d,
            dataset.brainmask,
            dataset.bzero,
            ignore_bzero=ignore_bzero,
        )

        # Compute S0 based on the mask and b0 ignore flag
        self._S0 = _compute_S0(
            dataset.dataobj, self._data_mask, dataset.bzero, ignore_bzero=ignore_bzero
        )

        # Fitted model instance(s); populated in ``_fit``.
        self._models: list[Any] = []

        # Persist the model-construction kwargs declared in ``_modelargs`` (e.g.
        # ``method``, ``sampling_length``, ``recursion_level``). ``BaseModel``
        # ignores ``**kwargs``, so without this they would be silently dropped and
        # never reach the underlying model at fit time.
        self._model_kwargs = {
            key: kwargs.pop(key) for key in getattr(self, "_modelargs", ()) if key in kwargs
        }

        super().__init__(dataset, **kwargs)

    def _fit(self, index: int | None = None, n_jobs: int | None = None, **kwargs) -> int:
        """Fit the model chunk-by-chunk asynchronously"""

        if self._locked_fit is not None:
            return len(self._models)

        idxmask = np.ones(len(self._dataset), dtype=bool)

        if index is not None:
            idxmask[index] = False
        else:
            self._locked_fit = True
            self._warn_single_fit_canary()

        gtab = self._dataset.gradients[idxmask]
        # Select the voxels of the data mask, which S0 and the predictions also use
        data = _masked_volumes(self._dataset.dataobj, idxmask, self._data_mask)

        # Replace the gradient table with a DIPY object
        gtab = gradient_table_from_bvals_bvecs(gtab[:, -1], gtab[:, :-1])

        model_str = getattr(self, "_model_class", "")

        # Append the b0 (if existing) to the gradients and the data for the
        # kurtosis model. A tensor fitted on a single shell also needs one, as
        # S0 cannot be told apart from an isotropic change of the tensor.
        # Appending instead of prepending avoids index manipulation.
        is_dki = "DiffusionKurtosisModel" in model_str
        if is_dki:
            bzero = self._dataset.bzero
            if bzero is not None:
                bzero = bzero[self._data_mask, ...]
            data, gtab = _append_bzero(data, gtab, bzero=bzero)
        elif self.predicts_with_fitted_S0 and not check_multi_b(gtab, 2):
            # ``_S0`` stands in when there is no b0 or it is ignored
            data, gtab = _append_bzero(data, gtab, bzero=self._S0)

        n_jobs = n_jobs or 1
        if not model_str:
            raise NotImplementedError(f"{model_str} not implemented.")

        module_name, class_name = model_str.rsplit(".", 1)
        # Model-construction kwargs come from ``__init__`` (filtered by
        # ``_modelargs``); allow fit-time overrides for those same keys.
        model_kwargs = {
            **self._model_kwargs,
            **{key: kwargs.pop(key) for key in getattr(self, "_modelargs", ()) if key in kwargs},
            **({"return_S0_hat": True} if self.predicts_with_fitted_S0 else {}),
        }
        model = getattr(import_module(module_name), class_name)(gtab, **model_kwargs)

        pargs = {} if n_jobs == 1 else {"engine": "joblib", "n_jobs": n_jobs}
        try:
            _modelfit, _ = _exec_fit(model, data, **pargs)
            self._models = [_modelfit]
            return 1
        except TypeError:
            if n_jobs == 1:
                raise

        # Fallback to nifreeze's parallelization if standard raised
        data_chunks = np.array_split(data, n_jobs)

        self._models = [None] * n_jobs

        # Parallelize process with joblib
        with Parallel(n_jobs=n_jobs) as executor:
            results = executor(
                delayed(_exec_fit)(model, dchunk, i) for i, dchunk in enumerate(data_chunks)
            )
        for submodel, rindex in results:
            self._models[rindex] = submodel

        return n_jobs

    def fit_predict(self, index: int | None = None, **kwargs) -> Union[np.ndarray, None]:
        """
        Predict asynchronously chunk-by-chunk the diffusion signal.

        Parameters
        ----------
        index : :obj:`int`
            The volume index that is left-out in fitting, and then predicted.

        """

        kwargs.pop("omp_nthreads", None)  # Drop omp_nthreads
        n_models = self._fit(
            index,
            n_jobs=kwargs.pop("n_jobs", None),
            **kwargs,
        )

        if index is None:
            return None

        # Model-construction kwargs (consumed by ``_fit``) must not leak into
        # ``predict``, which would raise an unexpected-keyword ``TypeError``.
        _modelargs = getattr(self, "_modelargs", ())
        kwargs = {key: value for key, value in kwargs.items() if key not in _modelargs}

        gradient = self._dataset.gradients[index, :]

        gradient = gradient_table_from_bvals_bvecs(
            gradient[np.newaxis, -1], gradient[np.newaxis, :-1]
        )

        # Given no S0, DIPY predicts with the one the fit estimated
        S0 = None if self.predicts_with_fitted_S0 else self._S0

        if n_models == 1:
            predicted, _ = _exec_predict(
                self._models[0], **(kwargs | {"gtab": gradient, "S0": S0})
            )
        else:
            predicted = [None] * n_models
            S0_chunks = [None] * n_models if S0 is None else np.array_split(S0, n_models)

            # Parallelize process with joblib
            with Parallel(n_jobs=n_models) as executor:
                results = executor(
                    delayed(_exec_predict)(
                        model,
                        chunk=i,
                        **(kwargs | {"gtab": gradient, "S0": S0_chunks[i]}),
                    )
                    for i, model in enumerate(self._models)
                )
            for subprediction, rindex in results:
                predicted[rindex] = subprediction

            predicted = np.hstack(predicted)

        out_dtype = np.result_type(predicted.dtype, np.float32)
        retval = np.zeros(self._data_mask.shape, dtype=out_dtype)
        retval[self._data_mask, ...] = predicted
        return retval


class AverageDWIModel(ExpectationModel):
    """A trivial model that returns an average DWI volume."""

    __slots__ = ("_atol_low", "_atol_high", "_detrend")

    def __init__(
        self,
        dataset: DWI,
        stat: str = "median",
        atol_low: float = BVAL_ATOL,
        atol_high: float = BVAL_ATOL,
        detrend: bool = False,
        **kwargs,
    ):
        r"""
        Implement object initialization.

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.dmri.base.DWI`
            Reference to a DWI object.
        stat : :obj:`str`, optional
            Whether the summary statistic to apply is ``"mean"`` or ``"median"``.
        atol_low : :obj:`float`, optional
            A lower bound for the b-value corresponding to the diffusion weighted images
            that will be averaged.
        atol_low : :obj:`float`, optional
            An upper bound for the b-value corresponding to the diffusion weighted images
            that will be averaged.
        detrend : :obj:`bool`, optional
            Whether the overall distribution of each diffusion weighted image will be
            standardized and centered around the
            :data:`src.nifreeze.model.base.DEFAULT_CLIP_PERCENTILE` percentile.

        """
        super().__init__(dataset, stat=stat, **kwargs)

        self._atol_low = atol_low
        self._atol_high = atol_high
        self._detrend = detrend

    def fit_predict(self, index: int | None = None, *_, **kwargs) -> np.ndarray:
        """Return the average map."""

        if index is None:
            # Single-fit: average across all volumes.
            shelldata = self._dataset.dataobj
        else:
            shellmask = dwi_select_shells(
                self._dataset.gradients,
                index,
                atol_low=self._atol_low,
                atol_high=self._atol_high,
            )
            shelldata = self._dataset.dataobj[shellmask]

        # Regress out global signal differences
        if self._detrend:
            shelldata = grand_mean_normalization(shelldata, mask=None)

        # Select the summary statistic
        avg_func = np.median if self._stat == "median" else np.mean

        # Calculate the average
        return avg_func(shelldata, axis=0)


class DTIModel(BaseDWIModel):
    """A wrapper of :obj:`dipy.reconst.dti.TensorModel`."""

    applicable_schemes = frozenset({"single-shell", "multi-shell"})
    predicts_with_fitted_S0 = True

    _modelargs = (
        "min_signal",
        "return_S0_hat",
        "fit_method",
        "weighting",
        "sigma",
        "jac",
    )
    _model_class = "dipy.reconst.dti.TensorModel"


class DKIModel(BaseDWIModel):
    """A wrapper of :obj:`~nifreeze.model.dki.DiffusionKurtosisModel`."""

    requires_multishell = True
    applicable_schemes = frozenset({"multi-shell"})

    _modelargs = DTIModel._modelargs
    _model_class = "nifreeze.model.dki.DiffusionKurtosisModel"


class GQIModel(BaseDWIModel):
    """A wrapper of :obj:`nifreeze.model.gqi.GeneralizedQSamplingModel`."""

    # GQI fitting/prediction drops b=0 volumes (see :mod:`nifreeze.model.gqi`).
    excludes_b0 = True
    # GQI reconstructs the signal itself, so single-fit only self-consistency-checks.
    single_fit_is_canary = True

    _modelargs = (
        "method",
        "sampling_length",
        "sphere",
        "recursion_level",
        "ridge",
    )
    _model_class = "nifreeze.model.gqi.GeneralizedQSamplingModel"


class GPModel(BaseDWIModel):
    """A wrapper of :obj:`~nifreeze.model.dipy.GaussianProcessModel`.

    The Gaussian process does not follow the DIPY ``Model(gtab).fit(data)``
    convention that :class:`BaseDWIModel` implements: it is constructed from a
    ``kernel_model`` and receives the gradient table at ``fit`` time, fitting all
    voxels at once (vectorized across GP targets). ``_fit``/``fit_predict`` are
    therefore overridden here rather than reusing the chunked DIPY path.
    """

    applicable_schemes = frozenset({"single-shell", "multi-shell"})
    # The GP smooths over all volumes it was fitted on, so in single-fit the
    # held-in volume leaks into its own prediction (a self-consistency check).
    single_fit_is_canary = True

    _modelargs = ("kernel_model", "beta_l", "beta_a", "sigma_sq", "ell", "nvox_prefit")
    _model_class = "nifreeze.model._dipy.GaussianProcessModel"

    def _fit(self, index: int | None = None, n_jobs: int | None = None, **kwargs) -> int:
        """Fit a single Gaussian process over all masked voxels."""

        if self._locked_fit is not None:
            return len(self._models)

        idxmask = np.ones(len(self._dataset), dtype=bool)
        if index is not None:
            idxmask[index] = False
        else:
            self._locked_fit = True
            self._warn_single_fit_canary()

        gtab = self._dataset.gradients[idxmask]
        # Restrict to the fitted voxels so predictions align with the scatter
        # mask used in ``fit_predict``.
        train = _masked_volumes(self._dataset.dataobj, idxmask, self._data_mask)
        gtab = gradient_table_from_bvals_bvecs(gtab[:, -1], gtab[:, :-1])

        module_name, class_name = self._model_class.rsplit(".", 1)
        gp = getattr(import_module(module_name), class_name)(**self._model_kwargs)
        # ``GaussianProcessModel.fit`` takes ``(data, gtab)`` and returns a fit
        # container whose ``predict(gtab)`` yields the signal at new orientations.
        self._models = [gp.fit(train, gtab)]
        return 1

    def fit_predict(self, index: int | None = None, **kwargs) -> Union[np.ndarray, None]:
        """Fit the GP (LOVO or single-fit) and predict the held-out orientation."""

        kwargs.pop("omp_nthreads", None)
        self._fit(index, n_jobs=kwargs.pop("n_jobs", None))

        if index is None:
            return None

        gradient = self._dataset.gradients[index, :]
        gtab = gradient_table_from_bvals_bvecs(gradient[np.newaxis, -1], gradient[np.newaxis, :-1])
        predicted = np.squeeze(self._models[0].predict(gtab))

        out_dtype = np.result_type(predicted.dtype, np.float32)
        retval = np.zeros(self._data_mask.shape, dtype=out_dtype)
        retval[self._data_mask, ...] = predicted
        return retval


class GPLOOModel(ClosedFormLOVOMixin, GPModel):
    """A Gaussian process with exact, closed-form leave-one-volume-out prediction.

    With hyperparameters held fixed across folds, the GP posterior mean is a
    linear smoother of the other volumes (see :mod:`nifreeze.model.lovo`), so
    all LOVO predictions come from one matrix instead of one GP fit per volume.
    Hyperparameters are either loaded (``hyperparameters``), e.g., pooled across
    the subjects of an acquisition protocol, or fitted once on a random voxel
    subsample of all volumes.
    """

    _center = True  # ``DiffusionGPR`` normalizes the targets (``normalize_y=True``)

    def __init__(
        self,
        dataset: DWI,
        hyperparameters: str | Path | Mapping[str, Any] | None = None,
        **kwargs,
    ):
        """Initialization.

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.dmri.base.DWI`
            Reference to a DWI object.
        hyperparameters : :obj:`os.pathlike` or :obj:`~typing.Mapping`, optional
            A hyperparameter record (see
            :func:`~nifreeze.model.lovo.save_hyperparameters`). When given, no
            hyperparameter is fitted at run time.
        nvox_prefit : :obj:`int`, optional
            Number of voxels used to fit the hyperparameters (all if :obj:`None`).
        random_state : :obj:`int`, optional
            Seed for the voxel subsample.

        """
        super().__init__(dataset, **kwargs)
        self._hyperparameters = (
            None if hyperparameters is None else load_hyperparameters(hyperparameters)
        )
        self._kernel: Kernel | None = None

    def _resolve_kernel(self, gradients: np.ndarray) -> Kernel:
        record = self._hyperparameters
        kernel_model = self._model_kwargs.get("kernel_model")
        if record is not None:
            if kernel_model is not None and kernel_model != record["kernel_model"]:
                raise ValueError(
                    f"Requested kernel_model={kernel_model!r}, but the hyperparameters "
                    f"were fitted for {record['kernel_model']!r}."
                )
            kernel_model = record["kernel_model"]
        if kernel_model is None:
            bvals = np.concatenate(([0.0], gradients[:, -1]))
            scheme = find_shelling_scheme(bvals)[0]
            kernel_model = "multishell" if scheme == "multi-shell" else "spherical"

        kernel = GaussianProcessModel(
            **{**self._model_kwargs, "kernel_model": kernel_model}
        ).kernel
        if record is not None:
            return kernel_with_hyperparameters(kernel, record["hyperparameters"])
        return fit_pooled_hyperparameters(
            kernel, [_gp_design(gradients, kernel)], [self._hyperparameter_signals()]
        )

    def _covariance(self, gradients: np.ndarray) -> np.ndarray:
        if self._kernel is None:
            self._kernel = self._resolve_kernel(gradients)
        covariance = self._kernel(_gp_design(gradients, self._kernel))
        covariance[np.diag_indices_from(covariance)] += GP_JITTER
        return covariance


class GQIKRRModel(ClosedFormLOVOMixin, GQIModel):
    """GQI with closed-form leave-one-volume-out prediction.

    The prediction of :class:`GQIModel` is kernel ridge regression on the GQI
    basis, around a mean per shell (see
    :meth:`~nifreeze.model.gqi.GeneralizedQSamplingFit.predict`). With the same
    ridge :math:`\\lambda`, the predictions of all volumes come from one matrix,
    built from :math:`\\mathbf{A} = \\mathbf{G} + \\lambda \\mathbf{I}`, instead of
    one fit per volume. Both models share their default ridge.
    """

    def __init__(
        self,
        dataset: DWI,
        krr_lambda: float | None = DEFAULT_RIDGE,
        krr_lambda_grid: Sequence[float] = DEFAULT_KRR_LAMBDA_GRID,
        **kwargs,
    ):
        """Initialization.

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.dmri.base.DWI`
            Reference to a DWI object.
        krr_lambda : :obj:`float`, optional
            Ridge :math:`\\lambda`, the ``ridge`` of :class:`GQIModel` (which takes
            precedence when given). Defaults to
            :data:`~nifreeze.model.gqi.DEFAULT_RIDGE`. If :obj:`None`, it is chosen
            from ``krr_lambda_grid`` by closed-form LOVO error on a random voxel
            subsample, on the dataset the model is built on; the ridge chosen then
            changes with the motion in the data.
        krr_lambda_grid : :obj:`~typing.Sequence` of :obj:`float`, optional
            Candidate ridge strengths.
        nvox_prefit : :obj:`int`, optional
            Number of voxels used to choose the ridge strength, when ``krr_lambda``
            is :obj:`None` (all if :obj:`None`).
        random_state : :obj:`int`, optional
            Seed for the voxel subsample.

        """
        super().__init__(dataset, **kwargs)
        self._krr_lambda = self._model_kwargs.get("ridge", krr_lambda)
        self._krr_lambda_grid = tuple(krr_lambda_grid)

    def _covariance(self, gradients: np.ndarray) -> np.ndarray:
        from nifreeze.model.gqi import GeneralizedQSamplingModel, sphere_gram

        gtab = gradient_table_from_bvals_bvecs(gradients[:, -1], gradients[:, :-1])
        gram = sphere_gram(GeneralizedQSamplingModel(gtab, **self._model_kwargs).kernel)
        if self._krr_lambda is None:
            self._krr_lambda = select_krr_lambda(
                [gram],
                [self._hyperparameter_signals()],
                self._krr_lambda_grid,
                shells=[self._shells(gradients)],
            )
        return gram + self._krr_lambda * np.eye(len(gram))

    def _shells(self, gradients: np.ndarray) -> np.ndarray:
        from nifreeze.model.gqi import shell_bvalues

        return shell_bvalues(gradients[:, -1])

    def _postprocess(self, predicted: np.ndarray) -> np.ndarray:
        # Diffusion signals are non-negative (as in GQI's own prediction)
        return np.maximum(predicted, 0)


def _gp_design(gradients: np.ndarray, kernel: Kernel) -> np.ndarray:
    """Return the GP design matrix (the b-value column is kept only for multi-shell)."""
    return gradients if uses_bvalue(kernel) else gradients[:, :3]
