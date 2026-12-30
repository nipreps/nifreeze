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
"""DIPY-like models (a sandbox to trial them out before upstreaming to DIPY)."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
from dipy.core.gradients import GradientTable
from dipy.reconst.base import ReconstModel
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Kernel, WhiteKernel

from nifreeze.model.gpr import (
    DiffusionGPR,
    ExponentialKriging,
    MultiShellKernel,
    SphericalKriging,
    uses_bvalue,
)

GP_JITTER = 1e-10
"""Small nugget kept on ``alpha`` for numerical stability."""

DEFAULT_NVOX_PREFIT = 1000
"""Default number of voxels used to fit the hyperparameters."""


def _btable_asarray(gtab: GradientTable | np.ndarray) -> np.ndarray:
    """Return the design matrix ``[gx, gy, gz, bval]``."""
    if hasattr(gtab, "bvecs"):
        gtab = cast(GradientTable, gtab)
        return np.column_stack([gtab.bvecs, np.asarray(gtab.bvals)])

    components = np.asarray(gtab)
    if components.ndim == 1:
        components = components[np.newaxis, :]
    return components


def gp_prediction(
    model: GaussianProcessRegressor,
    gtab: GradientTable | np.ndarray,
    mask: np.ndarray | None = None,
    return_std: bool = False,
) -> np.ndarray:
    """
    Predicts one or more DWI orientations given a model.

    This function checks if the model is fitted and then extracts
    orientations and potentially b-values from the X. It predicts the mean
    and standard deviation of the DWI signal using the model.

    Parameters
    ----------
    model : :obj:`~sklearn.gaussian_process.GaussianProcessRegressor`
        A fitted GaussianProcessRegressor model.
    gtab : :obj:`~dipy.core.gradients.GradientTable` or :obj:`~np.ndarray`
        Gradient table with one or more orientations at which the GP will be evaluated.
    mask : :obj:`~numpy.ndarray`, optional
        A boolean mask indicating which voxels to use (optional).
    return_std : bool, optional
        Whether to return the standard deviation of the predicted signal.

    Returns
    -------
    :obj:`~numpy.ndarray`
        A 3D or 4D array with the simulated gradient(s).

    """

    X = _btable_asarray(gtab)
    # Single-shell kernels consume orientations only; drop the b-value column.
    kernel = getattr(model, "kernel", None)
    if kernel is None or not uses_bvalue(kernel):
        X = X[:, :3]

    # Check it's fitted as they do in sklearn internally
    # https://github.com/scikit-learn/scikit-learn/blob/972e17fe1aa12d481b120ad4a3dc076bae736931/\
    # sklearn/gaussian_process/_gpr.py#L410C9-L410C42
    if not hasattr(model, "X_train_"):
        raise RuntimeError("Model is not yet fitted.")

    # X holds the gradient orientations (and the b-value too, for multi-shell).
    orientations = model.predict(X, return_std=return_std)
    assert isinstance(orientations, np.ndarray)
    return orientations


class GaussianProcessModel(ReconstModel):
    """A Gaussian Process (GP) model to simulate single- and multi-shell DWI data."""

    __slots__ = (
        "kernel",
        "_modelfit",
        "nvox_prefit",
        "sigma_sq",
    )

    def __init__(
        self,
        kernel_model: str = "spherical",
        beta_l: float | None = None,
        beta_a: float | None = None,
        sigma_sq: float = 1.0,
        ell: float = 1.0,
        nvox_prefit: int | None = DEFAULT_NVOX_PREFIT,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """A GP-based DWI model.

        Implements a GP-based model :footcite:p:`andersson_non-parametric_2015`
        to reconstruct DWI data employing a given DWI fitting model.

        Parameters
        ----------
        kernel_model : :obj:`str`, optional
            Angular covariance model. One of ``"spherical"`` (default),
            ``"exponential"``, or ``"multishell"``. ``"multishell"`` builds a
            :obj:`~nifreeze.model.gpr.MultiShellKernel` as the product of a
            **spherical** angular covariance and a radial (log-b) kernel
            (Eqs. 14–15), and expects the b-value to be preserved in the design
            matrix. :footcite:t:`andersson_non-parametric_2015` only investigated
            the multi-shell model with the spherical covariance; the exponential
            covariance was characterized for the single-shell case, so it is not
            wired into the multi-shell kernel here.
        beta_l : :obj:`float`, optional
            Initial signal scale parameter determining the variability of the
            signal. Defaults to the angular kernel's own default.
        beta_a : :obj:`float`, optional
            Initial distance scale parameter determining how fast the covariance
            decreases as one moves along the surface of the sphere. Must have a
            positive value within the kernel bounds. Defaults to the angular
            kernel's own default: the spherical covariance is exactly zero beyond
            ``a``, so a start near the lower bound leaves the marginal likelihood
            flat in ``a`` and the optimizer cannot move.
        sigma_sq : :obj:`float`, optional
            Initial measurement-noise variance (:math:`\\sigma^2`). It is the
            starting ``noise_level`` of a
            :obj:`~sklearn.gaussian_process.kernels.WhiteKernel` added to the
            covariance kernel (for every ``kernel_model``), and is *optimized* along with the other
            hyperparameters (rather than held fixed as in a plain ``alpha``).
        ell : :obj:`float`, optional
            Radial (log-b) length scale for the multi-shell kernel (:math:`\\ell`
            in Eq. 15). Only used when ``kernel_model == "multishell"``.
        nvox_prefit : :obj:`int`, optional
            Number of randomly sampled voxels used to fit the hyperparameters;
            the fitted GP then predicts every voxel.
            The likelihood gradient needs memory proportional to
            :math:`N^2 \\times` voxels, so fitting on all voxels of a brain does
            not scale. :obj:`None` fits the hyperparameters on all voxels.

        References
        ----------
        .. footbibliography::

        """

        ReconstModel.__init__(self, None)  # type: ignore[no-untyped-call]

        self.sigma_sq = sigma_sq
        self.nvox_prefit = nvox_prefit

        KernelType = (
            SphericalKriging if kernel_model in ("spherical", "multishell") else ExponentialKriging
        )
        # Unset starting values fall back to the angular kernel's own defaults
        defaults = KernelType()
        angular = KernelType(
            beta_a=defaults.beta_a if beta_a is None else beta_a,
            beta_l=defaults.beta_l if beta_l is None else beta_l,
        )

        self.kernel: Kernel = (
            MultiShellKernel(orientation_kernel=angular, radial_kernel=RBF(length_scale=ell))
            if kernel_model == "multishell"
            else angular
        )
        # Add the :math:`\sigma^2` term of Andersson et al. (2015) as a WhiteKernel.
        # Without it, the multi-shell GP must interpolate noisy data and its
        # hyperparameters collapse to an uncorrelated (mean-predicting) kernel.
        self.kernel = self.kernel + WhiteKernel(noise_level=sigma_sq)

    def fit(
        self,
        data: np.ndarray,
        gtab: GradientTable | np.ndarray,
        mask: np.ndarray | None = None,
        random_state: int = 0,
    ) -> GPFit:
        """Fit method of the DTI model class

        Parameters
        ----------
        gtab : :obj:`~dipy.core.gradients.GradientTable` or :obj:`~np.ndarray`
            The gradient table corresponding to the training data.
        data : :obj:`~numpy.ndarray`
            The measured signal from one voxel.
        mask : :obj:`~numpy.ndarray`
            A boolean array used to mark the coordinates in the data that
            should be analyzed that has the shape data.shape[:-1]
        random_state: :obj:`int`, optional
            Determines random number generation used to initialize the centers
            of the kernel bounds.

        Returns
        -------
        :obj:`~nifreeze.model.dipy.GPFit`
            A model fit container object.

        """

        # scikit-learn wants (n_samples, n_features), where n_samples is the
        # number of diffusion-encoding gradient orientations. n_features is 4
        # ([gx, gy, gz, bval]) for the multi-shell kernel; single-shell kernels
        # consume orientations only, so the b-value column is dropped.
        X = _btable_asarray(gtab)
        if not uses_bvalue(self.kernel):
            X = X[:, :3]

        # Data must have shape (n_samples, n_targets) where n_samples is
        # the number of diffusion-encoding gradient orientations, and n_targets
        # is number of voxels.
        y = (
            data[mask[..., None]] if mask is not None else np.reshape(data, (-1, data.shape[-1]))
        ).T

        if (grad_dirs := X.shape[0]) != (signal_dirs := y.shape[0]):
            raise ValueError(
                f"Mismatched gradient directions in data ({signal_dirs}) "
                f"and gradient table ({grad_dirs})."
            )

        n_targets = y.shape[1]
        kernel = self.kernel
        optimizer: Literal["fmin_l_bfgs_b"] | None = "fmin_l_bfgs_b"
        if self.nvox_prefit is not None and n_targets > self.nvox_prefit:
            # Fit the hyperparameters on a voxel subsample, then keep them fixed
            columns = np.random.default_rng(random_state).choice(
                n_targets, size=self.nvox_prefit, replace=False
            )
            kernel = (
                DiffusionGPR(
                    kernel=kernel,
                    random_state=random_state,
                    n_targets=self.nvox_prefit,
                    alpha=GP_JITTER,
                )
                .fit(X, y[:, columns])
                .kernel_
            )
            optimizer = None

        gpr = DiffusionGPR(
            kernel=kernel,
            optimizer=optimizer,
            random_state=random_state,
            n_targets=n_targets,
            alpha=GP_JITTER,
        )
        self._modelfit = GPFit(
            model=gpr.fit(X, y),
            mask=mask,
        )
        return self._modelfit

    def predict(self, gtab: GradientTable | np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Predict using the Gaussian process model of the DWI signal for one or more gradients.

        Parameters
        ----------
        gtab : :obj:`~dipy.core.gradients.GradientTable` or :obj:`~np.ndarray`
            Gradient table with one or more orientations at which the GP will be evaluated.

        Returns
        -------
        :obj:`~numpy.ndarray`
            A 3D or 4D array with the simulated gradient(s).

        """
        return self._modelfit.predict(gtab)


class GPFit:
    """
    A container class to store the fitted Gaussian process model and mask information.

    This class is typically returned by the `fit` and `multi_fit` methods of the
    `GaussianProcessModel` class. It holds the fitted model and the mask used during fitting.

    Attributes
    ----------
    model : :obj:`~sklearn.gaussian_process.GaussianProcessRegressor`
        The fitted Gaussian process regressor object.
    mask : :obj:`~numpy.ndarray`
        The boolean mask used during fitting (can be :obj:`None`).

    """

    def __init__(
        self,
        model: GaussianProcessRegressor,
        mask: np.ndarray | None = None,
    ) -> None:
        """
        Initialize a Gaussian Process fit container.

        Parameters
        ----------
        model : :obj:`~sklearn.gaussian_process.GaussianProcessRegressor`
            The fitted Gaussian process regressor object.
        mask : :obj:`~numpy.ndarray`, optional
            The boolean mask used during fitting.

        """
        self.model = model
        self.mask = mask

    def predict(
        self,
        gtab: GradientTable | np.ndarray,
    ) -> np.ndarray:
        """
        Generate DWI signal based on a fitted Gaussian Process.

        Parameters
        ----------
        gtab : :obj:`~dipy.core.gradients.GradientTable` or :obj:`~np.ndarray`
            Gradient table with one or more orientations at which the GP will be evaluated.

        Returns
        -------
        :obj:`~numpy.ndarray`
            A 3D or 4D array with the simulated gradient(s).

        """
        return gp_prediction(self.model, gtab, mask=self.mask)
