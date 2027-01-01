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

from typing import cast

import numpy as np
import pytest
from dipy.io import read_bvals_bvecs
from sklearn.gaussian_process.kernels import RBF

from nifreeze.model import gpr

THETAS = np.linspace(0, np.pi / 2, num=50)
EXPECTED_EXPONENTIAL = [
    1.0,
    0.93789795,
    0.87965256,
    0.82502433,
    0.77378862,
    0.72573476,
    0.68066514,
    0.63839443,
    0.59874883,
    0.5615653,
    0.52669094,
    0.49398235,
    0.46330503,
    0.43453284,
    0.40754745,
    0.38223792,
    0.35850016,
    0.33623656,
    0.31535558,
    0.29577135,
    0.27740334,
    0.26017603,
    0.24401856,
    0.22886451,
    0.21465155,
    0.20132125,
    0.18881879,
    0.17709275,
    0.16609493,
    0.15578009,
    0.14610583,
    0.13703236,
    0.12852236,
    0.12054086,
    0.11305503,
    0.10603408,
    0.09944914,
    0.09327315,
    0.08748069,
    0.08204796,
    0.07695262,
    0.0721737,
    0.06769156,
    0.06348778,
    0.05954506,
    0.05584719,
    0.05237896,
    0.04912612,
    0.04607529,
    0.04321392,
]
EXPECTED_SPHERICAL = [
    1.00000000e00,
    9.60914866e-01,
    9.21882843e-01,
    8.82957040e-01,
    8.44190567e-01,
    8.05636535e-01,
    7.67348053e-01,
    7.29378232e-01,
    6.91780182e-01,
    6.54607013e-01,
    6.17911835e-01,
    5.81747758e-01,
    5.46167893e-01,
    5.11225349e-01,
    4.76973237e-01,
    4.43464666e-01,
    4.10752747e-01,
    3.78890590e-01,
    3.47931306e-01,
    3.17928003e-01,
    2.88933793e-01,
    2.61001786e-01,
    2.34185091e-01,
    2.08536818e-01,
    1.84110079e-01,
    1.60957982e-01,
    1.39133639e-01,
    1.18690159e-01,
    9.96806519e-02,
    8.21582285e-02,
    6.61759987e-02,
    5.17870726e-02,
    3.90445603e-02,
    2.80015720e-02,
    1.87112177e-02,
    1.12266077e-02,
    5.60085192e-03,
    1.88706063e-03,
    1.38343910e-04,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
]


def _unit_vectors_nd(n_samples: int, n_features: int) -> np.ndarray:
    # Orthogonal unit vectors as rows
    if n_samples < 1 or n_features < 1:
        raise ValueError("n_samples and n_features must be >= 1")
    if n_samples > n_features:
        # In R^d we can have at most d mutually orthogonal non‑zero vectors
        raise ValueError("n_samples must be <= n_features to produce orthogonal vectors")

    return np.eye(n_features, dtype=float)[:n_samples]


def _make_multishell_X(n_samples: int) -> np.ndarray:
    """Create X = [gx, gy, gz, bval] for MultiShellKernel tests (deterministic).

    We do not require orthogonality (and cannot have >3 orthogonal vectors in R^3).
    We just need unit vectors with some diversity.
    """
    dirs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    orient = dirs[np.arange(n_samples) % dirs.shape[0], :]

    shells = np.array([1000.0, 2000.0, 3000.0], dtype=float)
    bvals = shells[np.arange(n_samples) % shells.size].reshape(-1, 1)

    return np.hstack((orient, bvals))


# No need to use normalized vectors: compute_pairwise_angles takes care of it.
# The [-1, 0, 1].T vector serves as a case where e.g. the angle between vector
# [1, 0, 0] and the former is 135 unless the closest polarity flag is set to
# True, in which case it yields 45
@pytest.mark.parametrize(
    ("bvecs1", "bvecs2", "closest_polarity", "expected"),
    [
        (
            np.array(
                [
                    [1, 0, 0, 1, 1, 0, -1],
                    [0, 1, 0, 1, 0, 1, 0],
                    [0, 0, 1, 0, 1, 1, 1],
                ]
            ),
            None,
            True,
            np.array(
                [
                    [0.0, np.pi / 2, np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 2, np.pi / 4],
                    [np.pi / 2, 0.0, np.pi / 2, np.pi / 4, np.pi / 2, np.pi / 4, np.pi / 2],
                    [np.pi / 2, np.pi / 2, 0.0, np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 4],
                    [np.pi / 4, np.pi / 4, np.pi / 2, 0.0, np.pi / 3, np.pi / 3, np.pi / 3],
                    [np.pi / 4, np.pi / 2, np.pi / 4, np.pi / 3, 0.0, np.pi / 3, np.pi / 2],
                    [np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 3, np.pi / 3, 0.0, np.pi / 3],
                    [np.pi / 4, np.pi / 2, np.pi / 4, np.pi / 3, np.pi / 2, np.pi / 3, 0.0],
                ]
            ),
        ),
        (
            np.array(
                [
                    [1, 0, 0, 1, 1, 0, -1],
                    [0, 1, 0, 1, 0, 1, 0],
                    [0, 0, 1, 0, 1, 1, 1],
                ]
            ),
            None,
            False,
            np.array(
                [
                    [0.0, np.pi / 2, np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                    [np.pi / 2, 0.0, np.pi / 2, np.pi / 4, np.pi / 2, np.pi / 4, np.pi / 2],
                    [np.pi / 2, np.pi / 2, 0.0, np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 4],
                    [np.pi / 4, np.pi / 4, np.pi / 2, 0.0, np.pi / 3, np.pi / 3, 2 * np.pi / 3],
                    [np.pi / 4, np.pi / 2, np.pi / 4, np.pi / 3, 0.0, np.pi / 3, np.pi / 2],
                    [np.pi / 2, np.pi / 4, np.pi / 4, np.pi / 3, np.pi / 3, 0.0, np.pi / 3],
                    [
                        3 * np.pi / 4,
                        np.pi / 2,
                        np.pi / 4,
                        2 * np.pi / 3,
                        np.pi / 2,
                        np.pi / 3,
                        0.0,
                    ],
                ]
            ),
        ),
        (
            np.array(
                [
                    [1, 0, 0, 1, 1, 0, -1],
                    [0, 1, 0, 1, 0, 1, 0],
                    [0, 0, 1, 0, 1, 1, 1],
                ]
            ),
            np.array(
                [
                    [1, -1],
                    [0, 0],
                    [0, 1],
                ]
            ),
            True,
            np.array(
                [
                    [0.0, np.pi / 4],
                    [np.pi / 2, np.pi / 2],
                    [np.pi / 2, np.pi / 4],
                    [np.pi / 4, np.pi / 3],
                    [np.pi / 4, np.pi / 2],
                    [np.pi / 2, np.pi / 3],
                    [np.pi / 4, 0.0],
                ]
            ),
        ),
        (
            np.array(
                [
                    [1, 0, 0, 1, 1, 0, -1],
                    [0, 1, 0, 1, 0, 1, 0],
                    [0, 0, 1, 0, 1, 1, 1],
                ]
            ),
            np.array(
                [
                    [1, -1],
                    [0, 0],
                    [0, 1],
                ]
            ),
            False,
            np.array(
                [
                    [0.0, 3 * np.pi / 4],
                    [np.pi / 2, np.pi / 2],
                    [np.pi / 2, np.pi / 4],
                    [np.pi / 4, 2 * np.pi / 3],
                    [np.pi / 4, np.pi / 2],
                    [np.pi / 2, np.pi / 3],
                    [3 * np.pi / 4, 0.0],
                ]
            ),
        ),
    ],
)
def test_compute_pairwise_angles(bvecs1, bvecs2, closest_polarity, expected):
    # DIPY requires the vectors to be normalized
    _bvecs1 = (bvecs1 / np.linalg.norm(bvecs1, axis=0)).T
    _bvecs2 = None

    if bvecs2 is not None:
        _bvecs2 = (bvecs2 / np.linalg.norm(bvecs2, axis=0)).T

    obtained = gpr.compute_pairwise_angles(_bvecs1, _bvecs2, closest_polarity)

    if _bvecs2 is not None:
        assert (_bvecs1.shape[0], _bvecs2.shape[0]) == obtained.shape
    assert obtained.shape == expected.shape
    np.testing.assert_array_almost_equal(obtained, expected, decimal=2)


@pytest.mark.parametrize("covariance", ["Spherical", "Exponential"])
def test_kernel(repodata, covariance):
    """Check kernel construction."""

    bvals, bvecs = read_bvals_bvecs(
        str(repodata / "ds000114_singleshell.bval"),
        str(repodata / "ds000114_singleshell.bvec"),
    )

    bvecs = bvecs[bvals > 10]

    KernelType = getattr(gpr, f"{covariance}Kriging")
    kernel = KernelType()
    K = kernel(bvecs)

    assert K.shape == (bvecs.shape[0],) * 2

    assert np.allclose(np.diagonal(K), kernel.diag(bvecs))

    K_predict = kernel(bvecs, [bvecs[10, ...]])

    assert K_predict.shape == (K.shape[0], 1)

    K_predict = kernel(bvecs, bvecs[10:14, ...])
    assert K_predict.shape == (K.shape[0], 4)


def test_unknown_optimizer():
    # Create a GPR with an optimizer string that is not supported
    optimizer = "bad-optimizer"
    gp = gpr.DiffusionGPR(optimizer=optimizer)  # type: ignore[arg-type]

    # A minimal objective function (will not be called by this test path)
    def obj_func(theta, eval_gradient):
        return 0.0

    initial_theta = np.array([0.1])
    bounds = [(0.0, 1.0)]

    # Expect the specific ValueError message including the optimizer name
    with pytest.raises(
        ValueError, match=gpr.UNKNOWN_OPTIMIZER_ERROR_MSG.format(optimizer=optimizer)
    ):
        gp._constrained_optimization(obj_func, initial_theta, bounds)


@pytest.mark.parametrize(
    ("optimizer", "eval_gradient"),
    [("CG", True), ("CG", False), ("Nelder-Mead", True), ("Nelder-Mead", False)],
)
@pytest.mark.filterwarnings("ignore:Method CG cannot handle bounds:RuntimeWarning")
def test_configured_optimizer_gradient_modes(optimizer, eval_gradient):
    gradient_modes = []

    def objective(theta, with_gradient):
        gradient_modes.append(with_gradient)
        value = float(np.sum((theta - 0.5) ** 2))
        return (value, 2 * (theta - 0.5)) if with_gradient else value

    gp = gpr.DiffusionGPR(
        optimizer=optimizer, eval_gradient=eval_gradient, maxiter=200, disp=False
    )
    theta, value = gp._constrained_optimization(objective, np.array([0.0]), [(0.0, 1.0)])

    assert gradient_modes and all(mode == gp.eval_gradient for mode in gradient_modes)
    np.testing.assert_allclose(theta, [0.5], atol=1e-3)
    assert value < 1e-6


@pytest.mark.parametrize(
    "beta_a, beta_l, a_bounds, l_bounds, eval_gradient",
    [
        (0.5, 2.0, (0.1, 1.0), (0.1, 10.0), False),
        (1.0, 1.0, (0.1, 2.0), (0.01, 5.0), True),
    ],
)
def test_exponential_kriging_properties(beta_a, beta_l, a_bounds, l_bounds, eval_gradient):
    ek = gpr.ExponentialKriging(beta_a=beta_a, beta_l=beta_l, a_bounds=a_bounds, l_bounds=l_bounds)

    # Hyperparameter properties
    hp_a = ek.hyperparameter_a
    hp_l = ek.hyperparameter_l
    assert getattr(hp_a, "name", None) == "beta_a"
    assert getattr(hp_l, "name", None) == "beta_l"
    # Bounds should match what we passed (fallback to instance attr if absent)
    hp_a_bounds = np.asarray(getattr(hp_a, "bounds", ek.a_bounds), dtype=float)
    expected_a_bounds = np.asarray(ek.a_bounds, dtype=float)
    assert np.allclose(hp_a_bounds, expected_a_bounds)
    hp_l_bounds = np.asarray(getattr(hp_l, "bounds", ek.l_bounds), dtype=float)
    expected_l_bounds = np.asarray(ek.l_bounds, dtype=float)
    assert np.allclose(hp_l_bounds, expected_l_bounds)

    X = _unit_vectors_nd(2, 2)
    K2, _ = ek(X, eval_gradient=eval_gradient)

    # stationarity and repr
    assert ek.is_stationary() is True
    assert "ExponentialKriging" in repr(ek)
    assert f"a={ek.beta_a}" in repr(ek) or "beta_a" in repr(ek)


@pytest.mark.parametrize(
    "beta_a, beta_l, a_bounds, l_bounds, eval_gradient",
    [
        (10.0, 0.5, (0.1, 20.0), (0.1, 5.0), False),  # large a to trigger deriv_a active
        (1.5, 2.0, (0.1, 5.0), (0.1, 10.0), True),
    ],
)
def test_spherical_kriging_properties(beta_a, beta_l, a_bounds, l_bounds, eval_gradient):
    sk = gpr.SphericalKriging(beta_a=beta_a, beta_l=beta_l, a_bounds=a_bounds, l_bounds=l_bounds)

    hp_a = sk.hyperparameter_a
    hp_l = sk.hyperparameter_l
    assert getattr(hp_a, "name", None) == "beta_a"
    assert getattr(hp_l, "name", None) == "beta_l"
    hp_a_bounds = np.asarray(getattr(hp_a, "bounds", sk.a_bounds), dtype=float)
    expected_a_bounds = np.asarray(sk.a_bounds, dtype=float)
    assert np.allclose(hp_a_bounds, expected_a_bounds)
    hp_l_bounds = np.asarray(getattr(hp_l, "bounds", sk.l_bounds), dtype=float)
    expected_l_bounds = np.asarray(sk.l_bounds, dtype=float)
    assert np.allclose(hp_l_bounds, expected_l_bounds)

    X = _unit_vectors_nd(2, 2)
    K, _ = sk(X, eval_gradient=eval_gradient)

    # stationarity and repr
    assert sk.is_stationary() is True
    assert "SphericalKriging" in repr(sk)


@pytest.mark.parametrize(
    "beta_a, beta_l, a_bounds, l_bounds, n_samples, n_features, eval_gradient",
    [
        (0.5, 2.0, (0.1, 1.0), (0.1, 10.0), 2, 3, False),
        (1.0, 1.0, (0.1, 2.0), (0.01, 5.0), 3, 4, True),
    ],
)
def test_exponential_kriging_basic(
    beta_a, beta_l, a_bounds, l_bounds, n_samples, n_features, eval_gradient
):
    ek = gpr.ExponentialKriging(beta_a=beta_a, beta_l=beta_l, a_bounds=a_bounds, l_bounds=l_bounds)

    X = _unit_vectors_nd(n_samples, n_features)
    if eval_gradient:
        K, grad = ek(X, eval_gradient=True)
    else:
        K = ek(X, eval_gradient=False)
        grad = None

    assert K.shape == (n_samples, n_samples)

    thetas = gpr.compute_pairwise_angles(X)
    expected = ek.beta_l * gpr.exponential_covariance(thetas, ek.beta_a)
    assert np.allclose(K, expected)

    if eval_gradient:
        assert grad is not None
        assert grad.shape == (*thetas.shape, 2)  # two params: a and lambda

        # Gradients are w.r.t. the log of each hyperparameter (sklearn convention).
        C_theta = gpr.exponential_covariance(thetas, ek.beta_a)
        deriv_a = ek.beta_l * C_theta * thetas / ek.beta_a
        deriv_lambda = ek.beta_l * C_theta

        expected_grad = np.zeros((*thetas.shape, 2))
        expected_grad[..., 0] = deriv_a
        expected_grad[..., 1] = deriv_lambda

        assert np.allclose(grad, expected_grad)

    # diag
    d = ek.diag(X)
    assert d.shape == (n_samples,)
    assert np.allclose(d, ek.beta_l * np.ones(n_samples))


@pytest.mark.parametrize(
    "beta_a, beta_l, a_bounds, l_bounds, n_samples, n_features, eval_gradient",
    [
        (10.0, 0.5, (0.1, 20.0), (0.1, 5.0), 2, 3, False),  # large a to trigger deriv_a active
        (1.5, 2.0, (0.1, 5.0), (0.1, 10.0), 3, 4, True),
    ],
)
def test_spherical_kriging_basic(
    beta_a, beta_l, a_bounds, l_bounds, n_samples, n_features, eval_gradient
):
    sk = gpr.SphericalKriging(beta_a=beta_a, beta_l=beta_l, a_bounds=a_bounds, l_bounds=l_bounds)

    X = _unit_vectors_nd(n_samples, n_features)
    if eval_gradient:
        K, grad = sk(X, eval_gradient=True)
    else:
        K = sk(X, eval_gradient=False)
        grad = None

    assert K.shape == (n_samples, n_samples)

    thetas = gpr.compute_pairwise_angles(X)
    expected = sk.beta_l * gpr.spherical_covariance(thetas, sk.beta_a)
    assert np.allclose(K, expected)

    if eval_gradient:
        assert grad is not None
        assert grad.shape == (*thetas.shape, 2)  # two params: a and lambda

        # deriv_a as implemented in SphericalKriging (w.r.t. log-hyperparameters).
        deriv_a = np.zeros_like(thetas)
        nonzero = thetas <= sk.beta_a
        deriv_a[nonzero] = (
            1.5 * sk.beta_l * (thetas[nonzero] / sk.beta_a - thetas[nonzero] ** 3 / sk.beta_a**3)
        )
        expected_grad = np.dstack(
            (deriv_a, sk.beta_l * gpr.spherical_covariance(thetas, sk.beta_a))
        )

        assert np.allclose(grad, expected_grad)

    # diag
    d = sk.diag(X)
    assert d.shape == (n_samples,)
    assert np.allclose(d, sk.beta_l * np.ones(n_samples))


_ORIENT = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
    ],
    dtype=float,
)
_ORIENT /= np.linalg.norm(_ORIENT, axis=1, keepdims=True)


def test_gp_model_adds_and_optimizes_whitekernel():
    """GaussianProcessModel folds noise into a WhiteKernel that is tuned by the optimizer."""
    from sklearn.gaussian_process.kernels import Sum, WhiteKernel

    from nifreeze.model._dipy import GaussianProcessModel

    gp = GaussianProcessModel(kernel_model="spherical", sigma_sq=1.0)
    assert isinstance(gp.kernel, Sum)
    # ``get_params()`` is the typed-safe way to reach a KernelOperator's operands.
    assert isinstance(gp.kernel.get_params()["k2"], WhiteKernel)

    y = np.linspace(1.0, 0.5, num=_ORIENT.shape[0], dtype=float)
    gpfit = gp.fit(y, _ORIENT)  # gtab passed as (n, 3) orientation array

    fitted_noise = gpfit.model.kernel_.get_params()["k2"].noise_level
    assert not np.isclose(fitted_noise, 1.0)  # optimizer moved the noise level

    prediction = gpfit.predict(_ORIENT[:2])
    assert prediction.shape == (2,)
    assert np.isfinite(prediction).all()


def test_uses_bvalue():
    """Only kernels containing a multi-shell kernel consume the b-value column."""
    from sklearn.gaussian_process.kernels import WhiteKernel

    assert gpr.uses_bvalue(gpr.MultiShellKernel()) is True
    assert gpr.uses_bvalue(gpr.MultiShellKernel() + WhiteKernel()) is True
    assert gpr.uses_bvalue(2.0 * (gpr.MultiShellKernel() + WhiteKernel())) is True
    assert gpr.uses_bvalue(gpr.SphericalKriging() + WhiteKernel()) is False
    assert gpr.uses_bvalue(gpr.ExponentialKriging()) is False


def test_gp_model_multishell_whitekernel():
    """The multi-shell GP carries a noise term and keeps the b-value column."""
    from sklearn.gaussian_process.kernels import WhiteKernel

    from nifreeze.model._dipy import GaussianProcessModel

    gp = GaussianProcessModel(kernel_model="multishell", sigma_sq=0.5)
    assert isinstance(gp.kernel.get_params()["k1"], gpr.MultiShellKernel)
    assert isinstance(gp.kernel.get_params()["k2"], WhiteKernel)
    assert gp.kernel.get_params()["k2"].noise_level == 0.5

    X = np.column_stack([np.vstack([_ORIENT, _ORIENT]), np.repeat([1000.0, 2000.0], len(_ORIENT))])
    y = np.exp(-X[:, -1] / 1000.0) * (1.0 + 0.1 * X[:, 0] ** 2)
    gpfit = gp.fit(y, X)
    prediction = gpfit.predict(X[:2])
    assert prediction.shape == (2,)
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize("kernel_cls", [gpr.SphericalKriging, gpr.ExponentialKriging])
def test_kriging_defaults_within_bounds(kernel_cls):
    """Default starting values lie strictly inside the hyperparameter bounds."""
    kernel = kernel_cls()
    assert kernel.a_bounds[0] < kernel.beta_a < kernel.a_bounds[1]
    assert kernel.l_bounds[0] < kernel.beta_l < kernel.l_bounds[1]


@pytest.mark.parametrize(
    ("kernel_model", "kernel_cls"),
    [("spherical", gpr.SphericalKriging), ("exponential", gpr.ExponentialKriging)],
)
def test_gp_model_defaults_to_kernel_start(kernel_model, kernel_cls):
    """Unset starting values fall back to the angular kernel's own defaults."""
    from nifreeze.model._dipy import GaussianProcessModel

    angular = GaussianProcessModel(kernel_model=kernel_model).kernel.get_params()["k1"]
    assert angular.beta_a == kernel_cls().beta_a
    assert angular.beta_l == kernel_cls().beta_l

    gp = GaussianProcessModel(kernel_model=kernel_model, beta_a=0.7)
    assert gp.kernel.get_params()["k1"].beta_a == 0.7


@pytest.mark.parametrize("n_samples", [3, 5])
@pytest.mark.parametrize("eval_gradient", [False, True])
def test_multishellkernel_basic(n_samples, eval_gradient):
    k = gpr.MultiShellKernel()
    X = _make_multishell_X(n_samples)

    if eval_gradient:
        K, grad = k(X, eval_gradient=True)
        assert grad.shape == (n_samples, n_samples, len(k.theta))
        assert np.isfinite(grad).all()
    else:
        K = k(X, eval_gradient=False)

    assert K.shape == (n_samples, n_samples)
    assert np.isfinite(K).all()
    assert np.allclose(K, K.T)
    assert np.allclose(np.diagonal(K), k.diag(X))

    K_predict = cast(np.ndarray, k(X, X[:1]))
    assert K_predict.shape == (n_samples, 1)


@pytest.mark.parametrize(
    "orientation_dims, bval_index, nuisance_index",
    [
        ((0, 1, 2), 3, 4),
        ((1, 2, 3), 0, 4),
    ],
)
def test_multishellkernel_column_selection(orientation_dims, bval_index, nuisance_index):
    """Ensure MultiShellKernel uses only the configured orientation and bval columns.

    Changes to unused (nuisance) columns must not affect the kernel, while changes
    to the bval column (and/or orientation columns) must affect it.
    """
    n_samples = 3
    X = np.zeros((n_samples, 5), dtype=float)

    orient = _unit_vectors_nd(n_samples, 3)
    X[:, list(orientation_dims)] = orient
    X[:, bval_index] = np.array([1000.0, 2000.0, 3000.0], dtype=float)
    X[:, nuisance_index] = np.array([10.0, 11.0, 12.0], dtype=float)

    k = gpr.MultiShellKernel(orientation_dims=orientation_dims, bval_index=bval_index)

    # Nuisance columns must not matter (test on K(X) is fine)
    K0 = k(X)
    Xn = X.copy()
    Xn[:, nuisance_index] += 1000.0
    assert np.allclose(K0, k(Xn))

    # To demonstrate bvals matter, compare K(X, Y) where orientations are identical
    # but bvals differ. This makes the orientation kernel a constant 1 for each pair,
    # so differences come from the radial kernel.
    Y = X.copy()
    Y[:, bval_index] *= 1.5

    Kxy0 = k(X, X)  # includes radial similarity at identical bvals
    Kxy1 = k(X, Y)  # radial similarity with different bvals

    assert not np.allclose(Kxy0, Kxy1)


@pytest.mark.parametrize("bad_bval", [0.0, -1.0])
def test_multishellkernel_nonpositive_bval(bad_bval):
    """Non-positive b-values (e.g. b0) must be rejected, not silently -inf/nan."""
    k = gpr.MultiShellKernel()
    X = _make_multishell_X(3)
    X[0, 3] = bad_bval

    with pytest.raises(ValueError, match="strictly positive b-values"):
        k(X)


def _numeric_kernel_gradient(kernel, X, eps: float = 1e-6) -> np.ndarray:
    """Finite-difference gradient of K(X) w.r.t. the (log-space) kernel theta."""
    from sklearn.base import clone

    theta = kernel.theta
    _, analytic = kernel(X, eval_gradient=True)
    numeric = np.zeros_like(analytic)
    for i in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        kp, km = clone(kernel), clone(kernel)
        kp.theta = tp
        km.theta = tm
        numeric[..., i] = (kp(X) - km(X)) / (2 * eps)
    return numeric


@pytest.mark.parametrize(
    "kernel",
    [
        gpr.SphericalKriging(),
        gpr.ExponentialKriging(),
        gpr.MultiShellKernel(),
        gpr.MultiShellKernel(orientation_kernel=gpr.ExponentialKriging()),
    ],
)
def test_kernel_gradient_matches_finite_differences(kernel):
    """Analytical gradients must match numerical ones (log-space, as sklearn expects)."""
    orient = _make_multishell_X(5)[:, :3]
    if isinstance(kernel, gpr.MultiShellKernel):
        X = _make_multishell_X(5)
    else:
        X = orient

    _, analytic = kernel(X, eval_gradient=True)
    numeric = _numeric_kernel_gradient(kernel, X)
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_multishellkernel_reduces_to_radial_when_orientations_identical():
    """With identical orientations, K = lambda * C_b(log b) (Andersson Eq. 15)."""
    n = 4
    orient = np.tile([1.0, 0.0, 0.0], (n, 1))
    bvals = np.array([1000.0, 2000.0, 3000.0, 1000.0])
    X = np.column_stack([orient, bvals])

    lam, ell = 0.7, 1.3
    k = gpr.MultiShellKernel(
        orientation_kernel=gpr.SphericalKriging(beta_l=lam),
        radial_kernel=RBF(length_scale=ell),
    )
    K = cast(np.ndarray, k(X))

    logb = np.log(bvals)
    C_b = np.exp(-((logb[:, None] - logb[None, :]) ** 2) / (2 * ell**2))
    assert np.allclose(K, lam * C_b)


def test_multishellkernel_clone_theta_roundtrip():
    """clone_with_theta must preserve structure and set sub-kernel hyperparameters."""
    k = gpr.MultiShellKernel()
    theta = k.theta
    new_theta = theta + 0.1
    k2 = k.clone_with_theta(new_theta)

    assert isinstance(k2, gpr.MultiShellKernel)
    assert np.allclose(k2.theta, new_theta)
    assert k2.bounds.shape == k.bounds.shape
    # The original kernel is untouched (clone semantics).
    assert np.allclose(k.theta, theta)


def test_multishellkernel_get_params_deep():
    """``get_params(deep=True)`` surfaces the sub-kernels' parameters (prefixed)."""
    k = gpr.MultiShellKernel()

    shallow = k.get_params(deep=False)
    assert set(shallow) == {
        "orientation_kernel",
        "radial_kernel",
        "orientation_dims",
        "bval_index",
    }

    deep = k.get_params(deep=True)
    # Shallow keys are still present, plus prefixed sub-kernel parameters.
    assert set(shallow).issubset(deep)
    assert any(key.startswith("orientation_kernel__") for key in deep)
    assert any(key.startswith("radial_kernel__") for key in deep)


def test_multishellkernel_repr():
    """``repr`` mentions the composed sub-kernels."""
    text = repr(gpr.MultiShellKernel())
    assert text.startswith("MultiShellKernel(")
    assert "*" in text


@pytest.mark.parametrize("n_samples", [8])
def test_multishellkernel_gp(n_samples):
    """Smoke test: DiffusionGPR can fit/predict with MultiShellKernel."""
    X = _make_multishell_X(n_samples)
    y = np.linspace(1.0, 0.5, num=n_samples, dtype=float)

    model = gpr.DiffusionGPR(
        kernel=gpr.MultiShellKernel(),
        alpha=1e-6,
        optimizer=None,  # avoid expensive/unstable hyperparameter optimization in tests
        disp=False,
    )
    model.fit(X, y)

    mean, std = cast(tuple[np.ndarray, np.ndarray], model.predict(X[:2], return_std=True))
    assert mean.shape == (2,)
    assert std.shape == (2,)
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all()


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.parametrize("n_samples", [12])
def test_multishellkernel_gp_optimizes(n_samples):
    """The gradient-based optimizer path runs and tunes theta with MultiShellKernel."""
    X = _make_multishell_X(n_samples)
    rng = np.random.default_rng(42)
    y = X[:, 3] / 3000.0 + 0.05 * rng.standard_normal(n_samples)

    kernel = gpr.MultiShellKernel()
    theta0 = kernel.theta.copy()
    model = gpr.DiffusionGPR(
        kernel=kernel,
        alpha=1e-3,
        optimizer="fmin_l_bfgs_b",
        eval_gradient=True,
        maxiter=50,
    )
    model.fit(X, y)

    # Optimizer actually moved the hyperparameters and produced a valid fit.
    assert not np.allclose(model.kernel_.theta, theta0)
    mean = cast(np.ndarray, model.predict(X[:3]))
    assert mean.shape == (3,)
    assert np.isfinite(mean).all()


@pytest.mark.parametrize("n_dirs", [64, 128])
def test_spherical_kriging_psd_within_bounds(n_dirs):
    """The folded spherical covariance is positive semi-definite up to its upper bound."""
    from nifreeze.testing import simulations as _sim

    X = _sim.create_single_shell_gradient_table(n_dirs, 1000).bvecs[1:]
    K = gpr.SphericalKriging(beta_a=gpr.BOUNDS_A_SPHERICAL[1], beta_l=1.0)(X)
    assert np.linalg.eigvalsh(K).min() > -1e-10

    # Beyond pi/2 (e.g., the former 2.35 rad bound), dense schemes become indefinite
    K = gpr.SphericalKriging(beta_a=2.35, beta_l=1.0, a_bounds=gpr.BOUNDS_A)(X)
    assert np.linalg.eigvalsh(K).min() < -1e-3


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gpr_optimizer_leaves_start_on_dense_multishell():
    """L-BFGS-B must not stop at its starting values on a dense multi-shell scheme."""
    from dipy.core.gradients import gradient_table_from_bvals_bvecs
    from sklearn.gaussian_process.kernels import WhiteKernel

    from nifreeze.testing import simulations as _sim

    rng = np.random.default_rng(1234)
    gtabs = [
        _sim.create_single_shell_gradient_table(n_dirs, bval)
        for n_dirs, bval in ((20, 1000), (30, 2000), (64, 3000))
    ]
    bvecs = np.vstack([g.bvecs[1:] for g in gtabs])
    bvals = np.concatenate([g.bvals[1:] for g in gtabs])
    gtab = gradient_table_from_bvals_bvecs(bvals, bvecs)
    signal = _sim.simulate_one_fiber_multivoxel(gtab, 100, 20, 2000, rng)
    X, y = np.column_stack([bvecs, bvals]), np.asarray(signal)[:2000].T

    kernel = gpr.MultiShellKernel(gpr.SphericalKriging(), RBF(1.0)) + WhiteKernel(1.0)
    gp = gpr.DiffusionGPR(kernel=kernel, random_state=0, n_targets=y.shape[1], alpha=1e-10)
    gp.fit(X, y)

    start_lml = cast(float, gp.log_marginal_likelihood(kernel.theta))
    fitted_lml = cast(float, gp.log_marginal_likelihood(gp.kernel_.theta))
    assert not np.allclose(gp.kernel_.theta, kernel.theta)
    assert gp.log_marginal_likelihood_value_ > start_lml + 1e3
    # The reported value is the (unscaled) log marginal likelihood at the optimum
    assert np.isclose(gp.log_marginal_likelihood_value_, fitted_lml)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gpr_lbfgs_without_analytic_gradient():
    """L-BFGS-B with finite-difference gradients also reports the unscaled LML."""
    rng = np.random.default_rng(1234)
    y = 1.0 + 0.2 * _ORIENT[:, 0] ** 2 + 0.01 * rng.standard_normal((5, len(_ORIENT))).T

    kernel = gpr.SphericalKriging()
    gp = gpr.DiffusionGPR(
        kernel=kernel, random_state=0, n_targets=y.shape[1], alpha=1e-2, eval_gradient=False
    ).fit(_ORIENT, y)

    fitted_lml = cast(float, gp.log_marginal_likelihood(gp.kernel_.theta))
    assert np.isclose(gp.log_marginal_likelihood_value_, fitted_lml)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gp_model_fits_hyperparameters_on_voxel_subsample():
    """Hyperparameters come from a voxel subsample, but every voxel is fitted."""
    from nifreeze.model._dipy import GaussianProcessModel

    rng = np.random.default_rng(1234)
    n_voxels = 50
    data = (1.0 + 0.2 * _ORIENT[:, 0] ** 2) + 0.05 * rng.standard_normal((n_voxels, len(_ORIENT)))

    gp = GaussianProcessModel(kernel_model="spherical", nvox_prefit=10)
    gpfit = gp.fit(data, _ORIENT)
    assert gpfit.model.get_params()["optimizer"] is None
    assert np.shape(gpfit.model.y_train_) == (len(_ORIENT), n_voxels)
    assert not np.allclose(gpfit.model.kernel_.theta, gp.kernel.theta)

    # The subsample is seeded, so the hyperparameters are reproducible
    again = GaussianProcessModel(kernel_model="spherical", nvox_prefit=10).fit(data, _ORIENT)
    assert np.allclose(again.model.kernel_.theta, gpfit.model.kernel_.theta)

    # Without a cap, all voxels go into the hyperparameter fit
    full = GaussianProcessModel(kernel_model="spherical", nvox_prefit=None).fit(data, _ORIENT)
    assert full.model.get_params()["optimizer"] == "fmin_l_bfgs_b"
