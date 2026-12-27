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
"""Derivations from scikit-learn for Gaussian Processes."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, cast

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy.optimize import Bounds
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    Hyperparameter,
    Kernel,
    KernelOperator,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils._param_validation import Interval, StrOptions

# The import is only available to static type checkers, not at runtime
if TYPE_CHECKING:  # pragma: no cover
    from scipy.optimize._minimize import _MinimizeOptions  # pragma: no cover

__all__ = [
    "DiffusionGPR",
    "ExponentialKriging",
    "SphericalKriging",
    "MultiShellKernel",
    "exponential_covariance",
    "spherical_covariance",
    "compute_pairwise_angles",
]

BOUNDS_A: tuple[float, float] = (0.1, 2.35)
"""The limits for the parameter *a* (angular distance in rad)."""
BOUNDS_A_SPHERICAL: tuple[float, float] = (0.1, np.pi / 2)
r"""The limits for the parameter *a* of the spherical covariance.

Angles are folded onto :math:`[0, \pi/2]` (``closest_polarity``). For
:math:`a \leq \pi/2`, the folded spherical covariance equals
:math:`C(\theta) + C(\pi - \theta)`, which keeps only the even Legendre terms of a
positive-definite covariance and is therefore positive definite. Beyond
:math:`\pi/2` this no longer holds, and dense schemes yield indefinite matrices.
"""
BOUNDS_LAMBDA: tuple[float, float] = (1e-3, 1000)
"""The limits for the parameter λ (signal scaling factor)."""
THETA_EPSILON: float = 1e-5
"""Minimum nonzero angle."""
LBFGS_CONFIGURABLE_OPTIONS = {"disp", "maxiter", "ftol", "gtol"}
"""The set of extended options that can be set on the default BFGS."""
LBFGS_DEFAULT_GTOL: float = 1e-5
"""SciPy's default L-BFGS-B projected-gradient tolerance."""
CONFIGURABLE_OPTIONS: Mapping[str, set[str]] = {
    "Nelder-Mead": {"disp", "maxiter", "adaptive", "fatol"},
    "CG": {"disp", "maxiter", "gtol"},
}
"""
A mapping from optimizer names to the option set they allow.

Add new optimizers to this list, including what options may be
configured.
"""
NONGRADIENT_METHODS = {"Nelder-Mead"}
"""A set of gradients that do not allow analytical gradients."""
SUPPORTED_OPTIMIZERS = set(CONFIGURABLE_OPTIONS.keys()) | {"fmin_l_bfgs_b"}
"""A set of supported optimizers (automatically created)."""

UNKNOWN_OPTIMIZER_ERROR_MSG = "Unknown optimizer {optimizer}."
"""Unknown optimizer error message."""

NONPOSITIVE_BVAL_ERROR_MSG = (
    "MultiShellKernel requires strictly positive b-values (the radial covariance "
    "is a squared-exponential on log-b); b0/non-positive volumes must be excluded "
    "before fitting."
)
"""Error raised when a non-positive b-value reaches the multi-shell kernel."""


class DiffusionGPR(GaussianProcessRegressor):
    r"""
    A Gaussian process (GP) regressor specialized for nifreeze.

    This specialization of the default GP regressor is created to allow
    the following extended behaviors:

    * Pacify Scikit-learn's estimator parameter checker to allow optimizers
      given by name (as a string) other than the default BFGS.
    * Enable custom options of optimizers.
      See :obj:`~scipy.optimize.minimize` for the available options.
      Please note that only a few of them are currently supported.

    In the future, this specialization would be the right place for hyperparameter
    optimization using cross-validation and such.

    In principle, Scikit-Learn's implementation normalizes the training data
    as in :footcite:p:`andersson_non-parametric_2015` (see
    `FSL's source code <https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2480dda293d4cec83014454db3a193b87921f6b0/DiffusionGP.cpp#L218>`__).
    From their paper (p. 167, end of first column):

        Typically one just subtracts the mean (:math:`\bar{\mathbf{f}}`)
        from :math:`\mathbf{f}` and then add it back to
        :math:`f^{*}`, which is analogous to what is often done in
        "traditional" regression.

    Finally, the parameter :math:`\sigma^2` (the measurement noise) is modeled by
    adding a :obj:`~sklearn.gaussian_process.kernels.WhiteKernel` to the covariance
    kernel (see :obj:`~nifreeze.model._dipy.GaussianProcessModel`), in order to
    estimate :math:`\sigma^2` :footcite:t:`andersson_non-parametric_2015`:

        *A note on optimisation*

        It is suggested, for example in Rasmussen and Williams (2006), that
        an optimisation method that uses derivative information should be
        used when finding the hyperparameters that maximise Eq. (12).
        The reason for that is that such methods typically use fewer steps, and
        when the cost of calculating the derivatives is small/moderate compared
        to calculating the functions itself (as is the case for Eq. (12)) then
        execution time can be much shorter.
        However, we found that for the multi-shell case a heuristic optimisation
        method such as the Nelder-Mead simplex method (Nelder and Mead, 1965) was
        frequently better at avoiding local maxima.
        Hence, that was the method we used for all optimisations in the present
        paper.

    **Multi-shell regression.**
    For multi-shell modeling, use :obj:`~nifreeze.model.gpr.MultiShellKernel`,
    which updates the kernel :math:`k(\textbf{x}, \textbf{x'})` following Eq. (14)
    in :footcite:p:`andersson_non-parametric_2015`.

    .. math::
        k(\textbf{x}, \textbf{x'}) = C_{\theta}(\mathbf{g}, \mathbf{g'}; a) C_{b}(|b - b'|; \ell)

    and :math:`C_{b}` is based the log of the b-values ratio, a measure of distance along the
    b-direction, according to Eq. (15) given by:

    .. math::
        C_{b}(b, b'; \ell) = \exp\left( - \frac{(\log b - \log b')^2}{2 \ell^2} \right),

    :math:`b` and :math:`b'` being the b-values, and :math:`\mathbf{g}` and
    :math:`\mathbf{g'}` the unit diffusion-encoding gradient unit vectors of the
    shells; and :math:`{a, \ell}` some hyperparameters.

    The full GP regression kernel :math:`\mathbf{K}` is then updated for a 2-shell case as
    follows (Eq. (16) in :footcite:p:`andersson_non-parametric_2015`):

    .. math::
        \mathbf{K} = \left[
        \begin{matrix}
            \lambda C_{\theta}(\theta (\mathbf{G}_{1}); a) + \sigma_{1}^{2} \mathbf{I} &
            \lambda C_{\theta}(\theta (\mathbf{G}_{2},
              \mathbf{G}_{1}); a) C_{b}(b_{2}, b_{1}; \ell) \\
            \lambda C_{\theta}(\theta (\mathbf{G}_{1}, \mathbf{G}_{2});
              a) C_{b}(b_{1}, b_{2}; \ell) &
            \lambda C_{\theta}(\theta (\mathbf{G}_{2}); a) + \sigma_{2}^{2} \mathbf{I} \\
        \end{matrix}
        \right]

    References
    ----------
    .. footbibliography::

    """

    optimizer: str | Callable[..., Any] | None = None

    _parameter_constraints = {
        "kernel": [None, Kernel],
        "alpha": [Interval(Real, 0, None, closed="left"), np.ndarray],  # type: ignore[abstract]
        "optimizer": [StrOptions(SUPPORTED_OPTIMIZERS), callable, None],  # type: ignore[abstract]
        "n_restarts_optimizer": [Interval(Integral, 0, None, closed="left")],  # type: ignore[abstract]
        "copy_X_train": ["boolean"],
        "normalize_y": ["boolean"],
        "n_targets": [Interval(Integral, 1, None, closed="left"), None],  # type: ignore[abstract]
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        kernel: Kernel | None = None,
        *,
        alpha: float = 0.5,
        optimizer: str | Callable[..., Any] | None = "fmin_l_bfgs_b",
        n_restarts_optimizer: int = 0,
        copy_X_train: bool = True,
        normalize_y: bool = True,
        n_targets: int | None = None,
        random_state: int | None = None,
        eval_gradient: bool = True,
        tol: float | None = None,
        disp: bool | int | None = None,
        maxiter: int | None = None,
        ftol: float | None = None,
        gtol: float | None = None,
        adaptive: bool | int | None = None,
        fatol: float | None = None,
    ):
        super().__init__(
            kernel,
            alpha=alpha,
            optimizer=cast(Literal["fmin_l_bfgs_b"] | Callable[..., Any] | None, optimizer),
            n_restarts_optimizer=n_restarts_optimizer,
            normalize_y=normalize_y,
            copy_X_train=copy_X_train,
            n_targets=n_targets,
            random_state=random_state,
        )

        self.tol = tol
        self.eval_gradient = eval_gradient if optimizer not in NONGRADIENT_METHODS else False
        self.maxiter = maxiter
        self.disp = disp
        self.ftol = ftol
        self.gtol = gtol
        self.adaptive = adaptive
        self.fatol = fatol

    def _constrained_optimization(
        self,
        obj_func: Callable[..., Any],
        initial_theta: np.ndarray,
        bounds: Sequence[tuple[float, float]] | Bounds,
    ) -> tuple[npt.NDArray[np.float64], float]:
        options: dict[str, Any] = {}
        if self.optimizer == "fmin_l_bfgs_b":
            from sklearn.utils.optimize import _check_optimize_result  # type: ignore[attr-defined]

            for name in LBFGS_CONFIGURABLE_OPTIONS:
                if (value := getattr(self, name, None)) is not None:
                    options[name] = value

            # Optimize the mean log marginal likelihood per observation: the sum
            # grows with the number of targets (voxels), and so does the first,
            # bounded L-BFGS-B step, which can then land on a corner of the bounds
            # where the covariance is singular and stop at the starting values.
            scale = 1.0 / np.size(self.y_train_)
            # Keep the (absolute) projected-gradient tolerance in unscaled units
            options["gtol"] = options.get("gtol", LBFGS_DEFAULT_GTOL) * scale

            def scaled_obj_func(
                theta: np.ndarray, eval_gradient: bool = True
            ) -> float | tuple[float, np.ndarray]:
                if eval_gradient:
                    value, gradient = obj_func(theta, eval_gradient)
                    return value * scale, gradient * scale
                return float(obj_func(theta, eval_gradient) * scale)

            opt_res = optimize.minimize(
                scaled_obj_func,
                initial_theta,
                method="L-BFGS-B",
                bounds=bounds,
                jac=self.eval_gradient,
                options=options,
                args=(self.eval_gradient,),
                tol=self.tol,
            )  # type: ignore[call-overload]
            _check_optimize_result("lbfgs", opt_res)
            return opt_res.x, opt_res.fun / scale

        if isinstance(self.optimizer, str) and self.optimizer in CONFIGURABLE_OPTIONS:
            for name in CONFIGURABLE_OPTIONS[self.optimizer]:
                if (value := getattr(self, name, None)) is not None:
                    options[name] = value

            method = cast(Literal["Nelder-Mead", "CG"], self.optimizer)
            typed_options = cast("_MinimizeOptions", options)
            if self.eval_gradient:
                opt_res = optimize.minimize(
                    obj_func,
                    initial_theta,
                    method=method,
                    bounds=bounds,
                    jac=self.eval_gradient,
                    options=typed_options,
                    args=(self.eval_gradient,),
                    tol=self.tol,
                )
            else:
                opt_res = optimize.minimize(
                    obj_func,
                    initial_theta,
                    method=method,
                    bounds=bounds,
                    jac=False,
                    options=typed_options,
                    args=(self.eval_gradient,),
                    tol=self.tol,
                )
            return opt_res.x, opt_res.fun

        if callable(self.optimizer):
            result: tuple[npt.NDArray[np.float64], float] = self.optimizer(
                obj_func, initial_theta, bounds=bounds
            )
            return result

        raise ValueError(UNKNOWN_OPTIMIZER_ERROR_MSG.format(optimizer=self.optimizer))


class ExponentialKriging(Kernel):
    """A scikit-learn's kernel for DWI signals."""

    def __init__(
        self,
        beta_a: float = 0.5,
        beta_l: float = 2.0,
        a_bounds: tuple[float, float] = BOUNDS_A,
        l_bounds: tuple[float, float] = BOUNDS_LAMBDA,
    ):
        r"""

        Parameters
        ----------
        beta_a : :obj:`float`, optional
            Minimum angle in rads.
        beta_l : :obj:`float`, optional
            The :math:`\lambda` hyperparameter.
        a_bounds : :obj:`tuple`, optional
            Bounds for the ``a`` parameter.
        l_bounds : :obj:`tuple`, optional
            Bounds for the :math:`\lambda` hyperparameter.

        """
        self.beta_a = beta_a
        self.beta_l = beta_l
        self.a_bounds = a_bounds
        self.l_bounds = l_bounds

    @property
    def hyperparameter_a(self) -> Hyperparameter:
        return Hyperparameter("beta_a", "numeric", self.a_bounds)  # type: ignore[arg-type, call-arg]

    @property
    def hyperparameter_l(self) -> Hyperparameter:
        return Hyperparameter("beta_l", "numeric", self.l_bounds)  # type: ignore[arg-type, call-arg]

    def __call__(
        self, X: np.ndarray, Y: np.ndarray | None = None, eval_gradient: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Return the kernel K(X, Y) and optionally its gradient.

        Parameters
        ----------
        X : :obj:`~numpy.ndarray`
            Gradient table (X)
        Y : :obj:`~numpy.ndarray`, optional
            Gradient table (Y, optional)
        eval_gradient : :obj:`bool`, optional
            Determines whether the gradient with respect to the log of
            the kernel hyperparameter is computed.
            Only supported when Y is :obj:`None`.

        Returns
        -------
        K : :obj:`~numpy.ndarray` of shape (n_samples_X, n_samples_Y)
            Kernel k(X, Y)

        K_gradient : :obj:`~numpy.ndarray` of shape (n_samples_X, n_samples_X, n_dims),\
                optional
            The gradient of the kernel k(X, X) with respect to the log of the
            hyperparameter of the kernel. Only returned when `eval_gradient`
            is :obj:`True`.

        """
        thetas = compute_pairwise_angles(X, Y)
        C_theta = exponential_covariance(thetas, self.beta_a)

        if not eval_gradient:
            return np.asarray(self.beta_l * C_theta)

        # scikit-learn expects gradients w.r.t. the *log* of each hyperparameter.
        K_gradient = np.zeros((*thetas.shape, 2))
        K_gradient[..., 0] = self.beta_l * C_theta * thetas / self.beta_a  # d/d(log a)
        K_gradient[..., 1] = self.beta_l * C_theta  # d/d(log lambda)

        return self.beta_l * C_theta, K_gradient

    def diag(self, X: npt.ArrayLike) -> np.ndarray:
        """Returns the diagonal of the kernel k(X, X).

        The result of this method is identical to np.diag(self(X)); however,
        it can be evaluated more efficiently since only the diagonal is
        evaluated.

        Parameters
        ----------
        X : :obj:`~numpy.ndarray` of shape (n_samples_X, n_features)
            Left argument of the returned kernel k(X, Y)

        Returns
        -------
        K_diag : :obj:`~numpy.ndarray` of shape (n_samples_X,)
            Diagonal of kernel k(X, X)
        """
        return self.beta_l * np.ones(np.asanyarray(X).shape[0])

    def is_stationary(self) -> bool:
        """Returns whether the kernel is stationary."""
        return True

    def __repr__(self) -> str:
        return f"ExponentialKriging (a={self.beta_a}, λ={self.beta_l})"


class SphericalKriging(Kernel):
    """A scikit-learn's kernel for DWI signals."""

    def __init__(
        self,
        beta_a: float = 1.38,
        beta_l: float = 0.5,
        a_bounds: tuple[float, float] = BOUNDS_A_SPHERICAL,
        l_bounds: tuple[float, float] = BOUNDS_LAMBDA,
    ):
        r"""

        Parameters
        ----------
        beta_a : :obj:`float`, optional
            Minimum angle in rads.
        beta_l : :obj:`float`, optional
            The :math:`\lambda` hyperparameter.
        a_bounds : :obj:`tuple`, optional
            Bounds for the ``a`` parameter (see :data:`BOUNDS_A_SPHERICAL`).
        l_bounds : :obj:`tuple`, optional
            Bounds for the :math:`\lambda` hyperparameter.

        """
        self.beta_a = beta_a
        self.beta_l = beta_l
        self.a_bounds = a_bounds
        self.l_bounds = l_bounds

    @property
    def hyperparameter_a(self) -> Hyperparameter:
        return Hyperparameter("beta_a", "numeric", self.a_bounds)  # type: ignore[arg-type, call-arg]

    @property
    def hyperparameter_l(self) -> Hyperparameter:
        return Hyperparameter("beta_l", "numeric", self.l_bounds)  # type: ignore[arg-type, call-arg]

    def __call__(
        self, X: np.ndarray, Y: np.ndarray | None = None, eval_gradient: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Return the kernel K(X, Y) and optionally its gradient.

        Parameters
        ----------
        X : :obj:`~numpy.ndarray`
            Gradient table (X)
        Y : :obj:`~numpy.ndarray`, optional
            Gradient table (Y, optional)
        eval_gradient : :obj:`bool`, optional
            Determines whether the gradient with respect to the log of
            the kernel hyperparameter is computed.
            Only supported when Y is :obj:`None`.

        Returns
        -------
        K : :obj:`~numpy.ndarray` of shape (n_samples_X, n_samples_Y)
            Kernel k(X, Y)

        K_gradient : :obj:`~numpy.ndarray` of shape (n_samples_X, n_samples_X, n_dims),\
                optional
            The gradient of the kernel k(X, X) with respect to the log of the
            hyperparameter of the kernel. Only returned when ``eval_gradient``
            is :obj:`True`.

        """
        thetas = compute_pairwise_angles(X, Y)
        C_theta = spherical_covariance(thetas, self.beta_a)

        if not eval_gradient:
            return np.array(self.beta_l * C_theta)

        # scikit-learn expects gradients w.r.t. the *log* of each hyperparameter.
        deriv_a = np.zeros_like(thetas)
        nonzero = thetas <= self.beta_a
        deriv_a[nonzero] = (
            1.5
            * self.beta_l
            * (thetas[nonzero] / self.beta_a - thetas[nonzero] ** 3 / self.beta_a**3)
        )
        K_gradient = np.dstack((deriv_a, self.beta_l * C_theta))

        return self.beta_l * C_theta, K_gradient

    def diag(self, X: npt.ArrayLike) -> np.ndarray:
        """Returns the diagonal of the kernel k(X, X).

        The result of this method is identical to np.diag(self(X)); however,
        it can be evaluated more efficiently since only the diagonal is
        evaluated.

        Parameters
        ----------
        X : :obj:`~numpy.ndarray` of shape (n_samples_X, n_features)
            Left argument of the returned kernel k(X, Y)

        Returns
        -------
        K_diag : :obj:`~numpy.ndarray` of shape (n_samples_X,)
            Diagonal of kernel k(X, X)
        """
        return self.beta_l * np.ones(np.asanyarray(X).shape[0])

    def is_stationary(self) -> bool:
        """Returns whether the kernel is stationary."""
        return True

    def __repr__(self) -> str:
        return f"SphericalKriging (a={self.beta_a}, λ={self.beta_l})"


class MultiShellKernel(KernelOperator):
    r"""Composite kernel for multi-shell diffusion data.

    Implements the multi-shell covariance of :footcite:p:`andersson_non-parametric_2015`
    (Eq. 14) as the product of an angular (orientation) kernel and a radial
    (b-value) kernel,

    .. math::
        k(\mathbf{x}, \mathbf{x'}) =
        C_{\theta}(\mathbf{g}, \mathbf{g'}; a)\, C_{b}(b, b'; \ell),

    where the design matrix ``X`` is expected to hold the diffusion-encoding
    gradient components in ``orientation_dims`` and the b-value in ``bval_index``
    (default layout ``[gx, gy, gz, bval]``). The default ``radial_kernel``
    (:obj:`~sklearn.gaussian_process.kernels.RBF`) applied to :math:`\log b`
    reproduces Eq. (15),

    .. math::
        C_{b}(b, b'; \ell) = \exp\!\left(-\frac{(\log b - \log b')^2}{2\ell^2}\right).

    The b-value column must be strictly positive: :math:`\log b` is undefined for
    b0 volumes, which must be handled/excluded upstream.

    References
    ----------
    .. footbibliography::

    """

    def __init__(
        self,
        orientation_kernel: Kernel | None = None,
        radial_kernel: Kernel | None = None,
        orientation_dims: Sequence[int] = (0, 1, 2),
        bval_index: int = 3,
    ) -> None:
        # Store init params for sklearn cloning
        self.orientation_kernel = (
            orientation_kernel if orientation_kernel is not None else SphericalKriging()
        )
        self.radial_kernel = radial_kernel if radial_kernel is not None else RBF(length_scale=1.0)
        self.orientation_dims = tuple(orientation_dims)
        self.bval_index = bval_index

        super().__init__(self.orientation_kernel, self.radial_kernel)

    def _get_k1(self) -> Kernel:
        """:class:`~sklearn.gaussian_process.kernels.Kernel`: First base kernel
        (set by :class:`~sklearn.gaussian_process.kernels.KernelOperator` initialization).
        """
        return self._k1

    def _set_k1(self, value: Kernel) -> None:
        self._k1 = value

    k1 = property(_get_k1, _set_k1)

    def _get_k2(self) -> Kernel:
        """:class:`~sklearn.gaussian_process.kernels.Kernel`: Second base kernel
        (set by :class:`~sklearn.gaussian_process.kernels.KernelOperator` initialization).
        """
        return self._k2

    def _set_k2(self, value: Kernel) -> None:
        self._k2 = value

    k2 = property(_get_k2, _set_k2)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        # ``clone()`` calls ``get_params(deep=False)`` and re-invokes ``__init__``,
        # so the shallow keys must match the constructor signature (not the
        # inherited ``k1``/``k2``). With ``deep=True`` we also surface the
        # sub-kernels' parameters, keeping ``get_params``/``set_params`` and
        # ``hyperparameters`` consistent under the constructor's names.
        params: dict[str, Any] = {
            "orientation_kernel": self.orientation_kernel,
            "radial_kernel": self.radial_kernel,
            "orientation_dims": self.orientation_dims,
            "bval_index": self.bval_index,
        }
        if deep:
            for prefix, kernel in (
                ("orientation_kernel", self.orientation_kernel),
                ("radial_kernel", self.radial_kernel),
            ):
                params.update(
                    (f"{prefix}__{name}", value) for name, value in kernel.get_params().items()
                )
        return params

    @property
    def hyperparameters(self) -> list[Hyperparameter]:  # type: ignore[override]
        """Expose sub-kernel hyperparameters under the constructor's names."""
        r = []
        for prefix, kernel in (
            ("orientation_kernel", self.orientation_kernel),
            ("radial_kernel", self.radial_kernel),
        ):
            for hp in kernel.hyperparameters:  # type: ignore[attr-defined]
                # ``Hyperparameter`` is a namedtuple; ``_replace`` re-prefixes the
                # name while preserving value_type/bounds/n_elements/fixed.
                r.append(hp._replace(name=f"{prefix}__{hp.name}"))
        return r

    def _split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X)
        bvals = X[:, self.bval_index]
        if np.any(bvals <= 0):
            raise ValueError(NONPOSITIVE_BVAL_ERROR_MSG)
        orient = X[:, self.orientation_dims]
        log_bvals = np.log(bvals).reshape(-1, 1)
        return orient, log_bvals

    def __call__(
        self,
        X: np.ndarray,
        Y: np.ndarray | None = None,
        eval_gradient: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        X_o, X_b = self._split(X)
        Y_o: np.ndarray | None
        Y_b: np.ndarray | None
        if Y is not None:
            Y_o, Y_b = self._split(Y)
        else:
            Y_o = None
            Y_b = None

        if eval_gradient:
            K1, g1 = self.k1(X_o, Y_o, eval_gradient=True)
            K2, g2 = self.k2(X_b, Y_b, eval_gradient=True)
            return K1 * K2, np.dstack((g1 * K2[:, :, np.newaxis], g2 * K1[:, :, np.newaxis]))

        return np.asarray(self.k1(X_o, Y_o) * self.k2(X_b, Y_b))

    def diag(self, X: npt.ArrayLike) -> np.ndarray:
        X_o, X_b = self._split(np.asarray(X))
        return np.asarray(self.k1.diag(X_o) * self.k2.diag(X_b))

    def __repr__(self) -> str:
        return f"MultiShellKernel({self.k1} * {self.k2})"


def uses_bvalue(kernel: Kernel) -> bool:
    """Whether ``kernel`` (possibly composite) consumes the b-value column.

    Examples
    --------
    >>> from sklearn.gaussian_process.kernels import WhiteKernel
    >>> uses_bvalue(SphericalKriging() + WhiteKernel())
    False
    >>> uses_bvalue(MultiShellKernel() + WhiteKernel())
    True

    """
    if isinstance(kernel, MultiShellKernel):
        return True
    if isinstance(kernel, KernelOperator):
        # ``get_params()`` is the typed-safe way to reach a KernelOperator's operands.
        operands = kernel.get_params(deep=False)
        return uses_bvalue(operands["k1"]) or uses_bvalue(operands["k2"])
    return False


def exponential_covariance(theta: np.ndarray, a: float) -> np.ndarray:
    r"""
    Compute the exponential covariance for given distances and scale parameter.

    Implements :math:`C_{\theta}`, following Eq. (9) in
    :footcite:p:`andersson_non-parametric_2015`:

    .. math::
        C(\theta) = e^{-\theta/a} \,\, \text{for} \, 0 \leq \theta \leq \pi,

    :math:`\theta` being computed as:

    .. math::
        \theta(\mathbf{g}, \mathbf{g'}) = \arccos(|\langle \mathbf{g}, \mathbf{g'} \rangle|)

    Parameters
    ----------
    theta : :obj:`~numpy.ndarray`
        Array of distances between points.
    a : :obj:`float`
        Scale parameter that controls the range of the covariance function.

    Returns
    -------
    :obj:`~numpy.ndarray`
        Exponential covariance values for the input distances.

    References
    ----------
    .. footbibliography::

    """
    return np.array(np.exp(-theta / a))


def spherical_covariance(theta: np.ndarray, a: float) -> np.ndarray:
    r"""
    Compute the spherical covariance for given distances and scale parameter.

    Implements :math:`C_{\theta}`, following Eq. (10) in
    :footcite:p:`andersson_non-parametric_2015`:

    .. math::
        C(\theta) =
        \begin{cases}
        1 - \frac{3 \theta}{2 a} + \frac{\theta^3}{2 a^3} & \textnormal{if} \; \theta \leq a \\
        0 & \textnormal{if} \; \theta > a
        \end{cases}

    :math:`\theta` being computed as:

    .. math::
        \theta(\mathbf{g}, \mathbf{g'}) = \arccos(|\langle \mathbf{g}, \mathbf{g'} \rangle|)

    Parameters
    ----------
    theta : :obj:`~numpy.ndarray`
        Array of distances between points.
    a : :obj:`float`
        Scale parameter that controls the range of the covariance function.

    Returns
    -------
    :obj:`~numpy.ndarray`
        Spherical covariance values for the input distances.

    References
    ----------
    .. footbibliography::

    """
    return np.asarray(np.where(theta <= a, 1 - 1.5 * theta / a + 0.5 * (theta**3) / (a**3), 0.0))


def compute_pairwise_angles(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    closest_polarity: bool = True,
    dense_output: bool = True,
) -> np.ndarray:
    r"""Compute pairwise angles across diffusion gradient encoding directions.

    Following :footcite:p:`andersson_non-parametric_2015`, it computes the
    smallest of the angles between each pair if ``closest_polarity`` is ``True``,
    i.e.,

    .. math::

        \theta(\mathbf{g}, \mathbf{g'}) = \arccos(|\langle \mathbf{g}, \mathbf{g'} \rangle|)

    Parameters
    ----------
    X : {array-like, sparse matrix} of shape (n_samples_X, n_features)
        Input data.
    Y : {array-like, sparse matrix} of shape (n_samples_Y, n_features), optional
        Input data. If :obj:`None`, the output will be the pairwise
        similarities between all samples in ``X``.
    dense_output : :obj:`bool`, optional
        Whether to return dense output even when the input is sparse. If
        :obj:`False`, the output is sparse if both input arrays are sparse.
    closest_polarity : :obj:`bool`, optional
        :obj:`True` to consider the smallest of the two angles between the
        crossing lines resulting from reversing each vector pair.

    Returns
    -------
    :obj:`~numpy.ndarray`
        Pairwise angles across diffusion gradient encoding directions.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> X = np.asarray([(1.0, -1.0), (0.0, 0.0), (0.0, 0.0)]).T
    >>> bool(np.isclose(
    ...     compute_pairwise_angles(X, closest_polarity=False)[0, 1],
    ...     np.pi,
    ... ))
    True
    >>> X = np.asarray([(1.0, -1.0), (0.0, 0.0), (0.0, 0.0)]).T
    >>> Y = np.asarray([(1.0, -1.0), (0.0, 0.0), (0.0, 0.0)]).T
    >>> bool(np.isclose(
    ...     compute_pairwise_angles(X, Y, closest_polarity=False)[0, 1],
    ...     np.pi,
    ... ))
    True
    >>> X = np.asarray([(1.0, -1.0), (0.0, 0.0), (0.0, 0.0)]).T
    >>> float(compute_pairwise_angles(X)[0, 1])
    0.0

    """

    cosines = np.clip(cosine_similarity(X, Y, dense_output=dense_output), -1.0, 1.0)
    thetas = np.arccos(np.abs(cosines)) if closest_polarity else np.arccos(cosines)
    thetas[np.abs(thetas) < THETA_EPSILON] = 0.0
    return np.array(thetas)
