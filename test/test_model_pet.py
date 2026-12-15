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

import re
import sys

import numpy as np
import pytest
from scipy import linalg as la
from scipy.interpolate import BSpline

from nifreeze.data.base import BaseDataset
from nifreeze.data.pet import PET
from nifreeze.model.pet import (
    BSPLINE_CTRL_POINT_SUFFICIENCY_ERROR_MESSAGE,
    BSPLINE_ORDER_SUFFICIENCY_ERROR_MESSAGE,
    MIN_TIMEPOINTS_ERROR_MSG,
    PET_MIDFRAME_ERROR_MSG,
    PET_OBJECT_ERROR_MSG,
    BSplinePETModel,
    _build_bspline_knots,
)
from nifreeze.testing.simulations import compute_pet_noise_sd, srtm


def test_pet_base_model():
    from nifreeze.model.pet import BasePETModel

    if sys.version_info >= (3, 12):
        expected_message = re.escape(
            "Can't instantiate abstract class BasePETModel without an implementation "
            "for abstract method 'fit_predict'"
        )
    else:
        expected_message = (
            "Can't instantiate abstract class BasePETModel with abstract method fit_predict"
        )

    with pytest.raises(TypeError, match=expected_message):
        BasePETModel(None)  # type: ignore[abstract, arg-type]


@pytest.mark.random_pet_data(5, (4, 4, 4), np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]))
def test_petmodel_init_dataset_error(setup_random_pet_data, monkeypatch):
    pet_dataobj, _affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    # Create a dummy dataset class without attributes
    class AttributelessPETDataset(BaseDataset[np.ndarray]):
        def __init__(self, dataobj, affine, brainmask):
            self.dataobj = dataobj
            self.affine = affine
            self.brainmask = brainmask

    # Monkeypatch the PET dataset
    monkeypatch.setattr("nifreeze.data.pet.PET", AttributelessPETDataset)

    pet_obj_attless = AttributelessPETDataset(
        dataobj=pet_dataobj, affine=_affine, brainmask=brainmask_dataobj
    )

    with pytest.raises(TypeError, match=PET_OBJECT_ERROR_MSG):
        BSplinePETModel(dataset=pet_obj_attless)  # type:ignore[arg-type]

    # Create a dummy dataset class without total_duration data
    class MidframePETDataset(BaseDataset[np.ndarray]):
        def __init__(self, dataobj, affine, brainmask):
            self.dataobj = dataobj
            self.affine = affine
            self.brainmask = brainmask
            self.midframe = np.ones_like(dataobj.shape[0])

    # Monkeypatch the PET dataset
    monkeypatch.setattr("nifreeze.data.pet.PET", MidframePETDataset)

    pet_obj_midf = MidframePETDataset(
        dataobj=pet_dataobj, affine=_affine, brainmask=brainmask_dataobj
    )

    with pytest.raises(TypeError, match=PET_OBJECT_ERROR_MSG):
        BSplinePETModel(dataset=pet_obj_midf)  # type:ignore[arg-type]

    # Create a dummy dataset class without midframe data
    class TotalDurationPETDataset(BaseDataset[np.ndarray]):
        def __init__(self, dataobj, affine, brainmask):
            self.dataobj = dataobj
            self.affine = affine
            self.brainmask = brainmask
            self.total_duration = np.ones_like(dataobj.shape[0])

    # Monkeypatch the PET dataset
    monkeypatch.setattr("nifreeze.data.pet.PET", TotalDurationPETDataset)

    pet_obj_totald = TotalDurationPETDataset(
        dataobj=pet_dataobj, affine=_affine, brainmask=brainmask_dataobj
    )

    with pytest.raises(ValueError, match=PET_MIDFRAME_ERROR_MSG):
        BSplinePETModel(dataset=pet_obj_totald)  # type:ignore[arg-type]


@pytest.mark.parametrize("order", [0, -1, -3, -10])
def test_bspline_model_order_exception(setup_random_pet_data, order):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )

    with pytest.raises(ValueError, match=BSPLINE_ORDER_SUFFICIENCY_ERROR_MESSAGE):
        BSplinePETModel(pet_obj, n_ctrl=3, order=order)


@pytest.mark.parametrize("n_ctrl", [0, -1, -2, -10])
def test_bspline_model_ctrl_point_exception(setup_random_pet_data, n_ctrl):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )

    with pytest.raises(ValueError, match=BSPLINE_CTRL_POINT_SUFFICIENCY_ERROR_MESSAGE):
        BSplinePETModel(pet_obj, n_ctrl=n_ctrl, order=3)


def test_bspline_model_knots_midframe_domain_coverage(setup_random_pet_data):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model = BSplinePETModel(pet_obj, n_ctrl=4, order=3)

    t = model._t
    assert t.ndim == 1
    assert t[0] <= np.floor(pet_obj.midframe[0])
    assert t[-1] >= np.ceil(pet_obj.midframe[-1])
    # open/clamped: first/last repeated order+1 times
    assert np.all(t[: model._order + 1] == t[0])
    assert np.all(t[-(model._order + 1) :] == t[-1])


@pytest.mark.parametrize(
    "x, order, n_ctrl",
    [
        (np.array([5, 15, 25, 35, 45]), 3, 3),
        (np.array([5.0, 15.0, 25.0, 35.005, 45.015]), 3, 3),
        (
            np.array(
                [
                    0,
                    20,
                    40,
                    60,
                    120,
                    180,
                    240,
                    360,
                    480,
                    600,
                    900,
                    1200.066,
                    1800.066,
                    2400.066,
                    3000.066,
                    3600.066,
                    4200.066,
                    4800.066,
                    5400.066,
                    6000.066,
                    6600.066,
                ]
            ),
            3,
            4,
        ),
    ],
)
def test_build_bspline_knots(x, order, n_ctrl):
    t = _build_bspline_knots(x, n_ctrl=n_ctrl, order=order)

    # Valid B-spline domain: the B-Spline contract in scipy requires
    # all x_{i} \in [t[k], t[-k-1]]
    # where k is the spline order, and t is the knot vector
    valid_min = t[order]
    valid_max = t[-order - 1]  # same as t[t.shape[0] - order - 1]

    for index in range(len(x)):
        _x = np.delete(x, index)
        BSpline.design_matrix(_x, t=t, k=order, extrapolate=False)
        print(index)
        assert min(_x) >= valid_min, f"Training data {_x} has values < {valid_min}"
        assert max(_x) <= valid_max, f"Training data {_x} has values > {valid_max}"


@pytest.mark.parametrize("lock_first, index", [(False, 2), (False, 1), (True, 3), (True, 0)])
@pytest.mark.filterwarnings("ignore::nifreeze.model.base.SingleFitCanaryWarning")
def test_fit_predict_after_locked_fit_smoke(setup_random_pet_data, lock_first, index):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data
    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model = BSplinePETModel(pet_obj, n_ctrl=3, order=3)

    if lock_first:
        # Full fit locks coefficients in _locked_fit and returns None
        full = model.fit_predict(index=None)
        assert full is None
        assert model._locked_fit is not None
        assert model.is_fitted is True
    else:
        # LOVO fit predicts frame `index` without locking the model
        first = model.fit_predict(index=index)
        assert first is not None
        assert first.shape == pet_obj.shape3d
        assert model._locked_fit is None
        assert not model.is_fitted

    # Subsequent prediction at `index` returns a finite 3D float volume
    pred = model.fit_predict(index=index)

    assert pred is not None
    assert pred.shape == pet_obj.shape3d
    assert np.issubdtype(pred.dtype, np.floating)
    assert np.isfinite(pred).all()


def test_locked_fit_is_reused(setup_random_pet_data, monkeypatch):
    """A locked fit is computed once and reused for subsequent predictions."""
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data
    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model = BSplinePETModel(pet_obj, n_ctrl=3, order=3)

    call_count = 0
    orig_lstsq = la.lstsq

    def _counting_lstsq(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_lstsq(*args, **kwargs)

    monkeypatch.setattr("nifreeze.model.pet.la.lstsq", _counting_lstsq)

    full = model.fit_predict(index=None)
    first = model.fit_predict(index=0)
    second = model.fit_predict(index=1)

    assert full is None
    assert first is not None
    assert second is not None
    assert first.shape == pet_obj.shape3d
    assert second.shape == pet_obj.shape3d
    assert model._locked_fit is not None
    assert model.is_fitted is True
    assert call_count == 1


@pytest.mark.filterwarnings("ignore::nifreeze.model.base.SingleFitCanaryWarning")
def test_fit_predict_index_none_idempotent(setup_random_pet_data):
    """Repeated calls with index=None keep the locked fit and return None."""
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data
    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model = BSplinePETModel(pet_obj, n_ctrl=3, order=3)

    out1 = model.fit_predict(index=None)
    assert out1 is None
    assert model._locked_fit is not None
    assert model.is_fitted is True

    out2 = model.fit_predict(index=None)
    assert out2 is None
    assert model._locked_fit is not None
    assert model.is_fitted is True


@pytest.mark.filterwarnings("ignore::nifreeze.model.base.SingleFitCanaryWarning")
def test_fit_predict_locked_then_index_uses_full_mask(setup_random_pet_data):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data
    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )
    model = BSplinePETModel(pet_obj, n_ctrl=3, order=3)

    # Lock with full fit
    out_full = model.fit_predict(index=None)
    assert out_full is None
    assert model.is_fitted
    assert model._locked_fit is not None

    # Held-out prediction uses locked fit branch
    out_idx = model.fit_predict(index=0)
    assert out_idx is not None
    assert out_idx.shape == pet_obj.shape3d
    assert np.issubdtype(out_idx.dtype, np.floating)
    assert np.isfinite(out_idx).all()


@pytest.mark.parametrize(
    "setup_random_pet_data",
    [
        (5, (4, 4, 4), np.asarray([10.0, 20.0, 30.0, 40.0, 50.0])),
        (5, (4, 4, 4), np.array([10.0, 20.0, 30.0, 40.0, 50.01])),
        (7, (4, 4, 4), np.array([0.99, 10.01, 60.0, 100.15, 200.34, 400.0, 700.01])),
    ],
    indirect=True,
)
def test_petmodel_fit_predict(setup_random_pet_data):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )

    model = BSplinePETModel(dataset=pet_obj)

    # Test all indices
    for idx in range(len(pet_obj)):
        vol = model.fit_predict(index=idx)
        assert vol is not None
        assert vol.shape == pet_obj.shape3d
        assert vol.dtype == pet_obj.dataobj.dtype


@pytest.mark.random_pet_data(5, (4, 4, 4), np.asarray([10.0, 20.0, 30.0, 40.0, 50.0]))
def test_min_timepoints_error(setup_random_pet_data):
    pet_dataobj, affine, brainmask_dataobj, _, midframe, total_duration = setup_random_pet_data

    pet_obj = PET(
        dataobj=pet_dataobj,
        affine=affine,
        brainmask=brainmask_dataobj,
        midframe=midframe,
        total_duration=total_duration,
    )

    # Smaller than zero min_timepoints raises ValueError
    with pytest.raises(ValueError, match=MIN_TIMEPOINTS_ERROR_MSG):
        BSplinePETModel(pet_obj, min_timepoints=-1)

    with pytest.raises(ValueError, match=MIN_TIMEPOINTS_ERROR_MSG):
        BSplinePETModel(pet_obj, min_timepoints=0)

    # min_timepoints equal to len(timepoints) is out of range
    with pytest.raises(ValueError, match=MIN_TIMEPOINTS_ERROR_MSG):
        BSplinePETModel(pet_obj, min_timepoints=len(pet_obj.midframe))


@pytest.mark.parametrize(
    "n_ctrl, min_corr",
    [
        (2, 0.80),
        (3, 0.90),
        (4, 0.90),
        (5, 0.90),
        (6, 0.90),
        (7, 0.90),
    ],
)
def test_petmodel_simulated_correlation_motion_free(request, outdir, n_ctrl, min_corr):
    rng = request.node.rng

    shape = (2, 2, 2)
    n_timepoints = 30

    t = np.linspace(0, 2 * np.pi, n_timepoints, dtype="float32")
    temporal_basis = np.sin(t) + np.cos(2 * t)
    temporal_basis -= temporal_basis.min()

    dataobj = np.ones(shape + (n_timepoints,), dtype="float32")
    dataobj = dataobj * temporal_basis  # broadcasting
    dataobj *= rng.normal(loc=2.0, scale=0.9, size=shape + (1,)).astype("float32")
    dataobj *= rng.normal(loc=1.0, scale=0.1, size=dataobj.shape).astype("float32")

    midframe = np.arange(n_timepoints, dtype="float32")
    total_duration = float(n_timepoints)

    pet_obj = PET(
        dataobj=np.moveaxis(dataobj, -1, 0),  # built volumes last; PET takes them first
        affine=np.eye(4),
        brainmask=np.ones(shape, dtype=bool),
        midframe=midframe,
        total_duration=total_duration,
    )

    model = BSplinePETModel(dataset=pet_obj, n_ctrl=n_ctrl)

    results = [model.fit_predict(t_index) for t_index in range(n_timepoints)]
    assert all(result is not None for result in results), (
        "fit_predict returned None for some indices"
    )
    predicted = np.stack(results, axis=-1)  # type: ignore[arg-type]

    correlations = np.array(
        [
            np.corrcoef(x[1:-1], y[1:-1])[0, 1]
            for x, y in zip(
                dataobj.reshape((-1, n_timepoints)),
                predicted.reshape((-1, n_timepoints)),
                strict=False,
            )
        ]
    )

    if outdir is not None:
        _plot_pet_timeseries(
            outdir / f"pet_simulated_correlation_motion_free_nctrl{n_ctrl}.svg",
            dataobj,
            predicted,
            correlations,
            n_timepoints,
            title_suffix="",
        )

    assert correlations.mean() > min_corr


def _srtm_reference_inputs(
    n_timepoints: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create (t, dt, cr, cri) for SRTM simulation.
    t is mid-frame time, dt are frame durations, cr is reference TAC, cri is its integral.
    """
    # Simple constant framing (arbitrary units)
    dt = np.ones(n_timepoints, dtype="float32")
    t = np.cumsum(dt) - dt / 2.0

    # A smooth bolus-like reference TAC
    cr = (t**2) * np.exp(-0.35 * t)
    cr = cr / cr.max()

    # Cumulative trapezoidal integral of reference TAC
    cri = np.zeros_like(cr)
    cri[0] = cr[0] * dt[0]
    for i in range(1, n_timepoints):
        cri[i] = cri[i - 1] + 0.5 * (cr[i] + cr[i - 1]) * dt[i]

    return t.astype("float32"), dt, cr.astype("float32"), cri.astype("float32")


@pytest.mark.parametrize(
    "add_noise, scale_factor, lambda_, min_corr",
    [
        (False, None, None, 0.98),
        (True, 0.05, 0.0063, 0.97),  # 0.0063 corresponds to a 18F tracer
        (True, 0.1, 0.0063, 0.94),
        (True, 0.15, 0.0063, 0.88),
    ],
)
@pytest.mark.parametrize(
    "n_ctrl, corr_offset",
    [
        (3, 0.0),
        (4, 0.10),
        (5, 0.10),
    ],
)
def test_petmodel_simulated_correlation_motion_free_srtm(
    request, outdir, add_noise, scale_factor, lambda_, min_corr, n_ctrl, corr_offset
):
    rng = request.node.rng
    # Same structure as the sinusoid-based test, but using SRTM temporal basis
    shape = (2, 2, 2)
    n_timepoints = 30

    t, dt, cr, cri = _srtm_reference_inputs(n_timepoints)

    # SRTM parameters: [R1, k2, BP]
    x = np.array([1.2, 0.15, 2.0], dtype="float32")

    CT, _ = srtm(x=x, t=t, cr=cr, cri=cri, dt=dt, nr=n_timepoints)

    if add_noise:
        delta = np.diff(t)
        delta = np.append(delta, delta[-1])  # Duplicate last frame duration
        sd = compute_pet_noise_sd(scale_factor, CT, delta, lambda_, t)
        noise = rng.normal(loc=0.0, scale=sd, size=shape + (len(t),))
        CT = CT + noise

    # Ensure non-negative (PET-like), and avoid a totally flat series
    CT = CT.astype("float32")
    CT -= CT.min()
    assert CT.max() > 0

    # Build synthetic 4D PET: one voxel following CT
    S0 = np.float32(100.0)
    temporal_basis = S0 * (CT / CT.max())

    dataobj = np.ones(shape + (n_timepoints,), dtype="float32") * temporal_basis

    # PET metadata
    midframe = t.astype("float32")
    total_duration = float(np.sum(dt))

    pet_obj = PET(
        dataobj=np.moveaxis(dataobj, -1, 0),  # built volumes last; PET takes them first
        affine=np.eye(4),
        brainmask=np.ones(shape, dtype=bool),
        midframe=midframe,
        total_duration=total_duration,
    )

    # Fit/predict with spline PET model
    model = BSplinePETModel(dataset=pet_obj, n_ctrl=n_ctrl)

    results = [model.fit_predict(t_index) for t_index in range(n_timepoints)]
    assert all(result is not None for result in results), (
        "fit_predict returned None for some indices"
    )
    predicted = np.stack(results, axis=-1)  # type: ignore[arg-type]

    correlations = np.array(
        [
            np.corrcoef(x, y)[0, 1]
            for x, y in zip(
                dataobj.reshape((-1, n_timepoints)),
                predicted.reshape((-1, n_timepoints)),
                strict=False,
            )
        ]
    )

    if outdir is not None:
        _plot_pet_timeseries(
            outdir / f"pet_srtm_noise{add_noise}_sf{scale_factor}_nctrl{n_ctrl}.svg",
            dataobj,
            predicted,
            correlations,
            n_timepoints,
            title_suffix=f" noise={add_noise} sf={scale_factor}",
        )

    assert correlations.mean() > min_corr - corr_offset


def _plot_pet_timeseries(
    outpath,
    dataobj: np.ndarray,
    predicted: np.ndarray,
    correlations: np.ndarray,
    n_timepoints: int,
    title_suffix: str,
):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    tp = np.arange(n_timepoints)
    fig, ax = plt.subplots()

    colors = plt.get_cmap("tab10")
    for i in range(int(np.prod(dataobj.shape[:-1]))):
        ax.plot(
            tp,
            dataobj.reshape((-1, n_timepoints))[i],
            label="original",
            c=colors(i),
            alpha=0.7,
        )
        ax.plot(
            tp[1:-1],
            predicted.reshape((-1, n_timepoints))[i, 1:-1],
            label="predicted",
            c=colors(i),
            ls="--",
        )
    ax.set_xlabel("timepoint")
    ax.set_ylabel("signal")
    ax.set_title(f"r={np.median(correlations):.3f} {title_suffix}")
    fig.savefig(outpath)
    plt.close(fig)


@pytest.mark.filterwarnings("ignore:No mask provided")
def test_petmodel_fit_predict_no_brainmask():
    shape = (2, 2, 2)
    n_tp = 10
    rng = np.random.default_rng(42)
    dataobj = rng.random(shape + (n_tp,), dtype=np.float32)
    midframe = np.arange(n_tp, dtype="float32")

    pet_obj = PET(
        dataobj=np.moveaxis(dataobj, -1, 0),  # built volumes last; PET takes them first
        affine=np.eye(4),
        brainmask=None,
        midframe=midframe,
        total_duration=float(n_tp),
    )

    model = BSplinePETModel(dataset=pet_obj)
    vol = model.fit_predict(0)
    assert vol is not None
    assert vol.shape == shape
