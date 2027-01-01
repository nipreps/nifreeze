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

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from nifreeze.data import dmri
from nifreeze.data.base import BaseDataset
from nifreeze.estimator import Estimator

SHAPE_3D = (16, 16, 16)


@pytest.fixture(scope="module")
def quickstart(load_doc_module):
    return load_doc_module(__file__, "quickstart.py")


def _make_gradients(n_gradients: int = 6, bval: float = 1000.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(n_gradients, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    b0 = np.array([[0.0, 0.0, 0.0, 0.0]])
    bvals = np.full(n_gradients, bval)
    if n_gradients >= 2:
        bvals[: n_gradients // 2] = bval * 0.5
    dwi = np.column_stack([dirs, bvals])
    return np.vstack([b0, dwi])


def _make_structured_4d_data(
    n_vols: int,
    *,
    noise_scale: float = 2.0,
    seed: int = 123,
) -> np.ndarray:
    grid = np.linspace(-1.0, 1.0, SHAPE_3D[0])
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    if SHAPE_3D != (xx.shape[0], yy.shape[1], zz.shape[2]):
        x = np.linspace(-1.0, 1.0, SHAPE_3D[0])
        y = np.linspace(-1.0, 1.0, SHAPE_3D[1])
        z = np.linspace(-1.0, 1.0, SHAPE_3D[2])
        xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

    phantom = 100.0 * np.exp(-2.0 * (xx**2 + yy**2 + zz**2))
    rng = np.random.default_rng(seed)
    vols = [
        (phantom + rng.normal(0.0, noise_scale, size=SHAPE_3D)).astype(np.float32)
        for _ in range(n_vols)
    ]
    return np.stack(vols, axis=-1)


@pytest.fixture
def brainmask() -> np.ndarray:
    mask = np.zeros(SHAPE_3D, dtype=bool)
    mask[2:-2, 2:-2, 2:-2] = True
    return mask


@pytest.fixture
def synthetic_dwi(quickstart, brainmask: np.ndarray) -> dmri.DWI:
    gradients = _make_gradients(n_gradients=6)
    dataobj = _make_structured_4d_data(gradients.shape[0], noise_scale=2.0, seed=42)
    dataobj = np.moveaxis(dataobj, -1, 0)
    return dmri.DWI(
        dataobj=dataobj,
        affine=np.eye(4),
        gradients=gradients,
        brainmask=brainmask,
        phase_encoding=quickstart.PHASE_ENCODING,
    )


@pytest.fixture
def dwi_nifti(tmp_path: Path) -> Path:
    n_vols = _make_gradients(n_gradients=6).shape[0]
    data = _make_structured_4d_data(n_vols, noise_scale=2.0, seed=123)
    path = tmp_path / "dwi.nii.gz"
    nib.save(nib.Nifti1Image(data, affine=np.eye(4)), path)
    return path


@pytest.fixture
def brainmask_nifti(tmp_path: Path, brainmask: np.ndarray) -> Path:
    path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(brainmask.astype(np.uint8), affine=np.eye(4)), path)
    return path


@pytest.fixture
def bval_bvec_files(tmp_path: Path) -> tuple[Path, Path]:
    gradients = _make_gradients(n_gradients=6)
    bvec = tmp_path / "dwi.bvec"
    bval = tmp_path / "dwi.bval"
    np.savetxt(bvec, gradients[:, :3].T)
    np.savetxt(bval, gradients[:, 3][None, :], fmt="%d")
    return bvec, bval


@pytest.fixture
def gradients_file(tmp_path: Path) -> Path:
    gradients = _make_gradients(n_gradients=6)
    grad = tmp_path / "gradients.tsv"
    np.savetxt(grad, gradients)
    return grad


@pytest.fixture
def h5_file(
    quickstart,
    tmp_path: Path,
    dwi_nifti: Path,
    bval_bvec_files: tuple[Path, Path],
    brainmask_nifti: Path,
) -> Path:
    bvec, bval = bval_bvec_files
    ds = dmri.from_nii(
        dwi_nifti,
        brainmask_file=brainmask_nifti,
        bvec_file=bvec,
        bval_file=bval,
        phase_encoding=quickstart.PHASE_ENCODING,
    )
    out_h5 = tmp_path / "dwi.h5"
    ds.to_filename(out_h5)
    return out_h5


@pytest.fixture
def dwi_h5(h5_file: Path) -> dmri.DWI:
    return dmri.DWI.from_filename(h5_file)


@pytest.mark.parametrize(
    "case",
    ["bval_bvec", "gradients_file", "h5"],
)
def test_load_dataset(
    quickstart,
    dwi_nifti: Path,
    brainmask_nifti: Path,
    bval_bvec_files: tuple[Path, Path],
    gradients_file: Path,
    h5_file: Path,
    case: str,
):
    if case == "bval_bvec":
        bvec, bval = bval_bvec_files
        dataset = quickstart.load_dmri(
            dwi_file=dwi_nifti, brainmask_file=brainmask_nifti, bvec_file=bvec, bval_file=bval
        )
    elif case == "gradients_file":
        dataset = quickstart.load_dmri(
            dwi_file=dwi_nifti, brainmask_file=brainmask_nifti, gradients_file=gradients_file
        )
    elif case == "h5":
        dataset = quickstart.load_dmri(h5_file=h5_file)
    else:
        raise AssertionError(f"Unhandled case: {case}")

    assert dataset is not None
    assert len(dataset) > 0


def test_predict_volume(quickstart):
    vol_shape = (2, 2, 2)
    mask = np.ones(vol_shape, dtype=bool)
    data = np.stack([np.full(vol_shape, value) for value in (1, 3, 8, 20)])
    dataset: BaseDataset = BaseDataset(dataobj=data, affine=np.eye(4), brainmask=mask)

    # Index 3 is held out; the mean of 1, 3, and 8 is 4
    assert np.array_equal(quickstart.predict_volume(dataset), np.full((2, 2, 2), 4))


def test_estimator_with_model_name(quickstart, monkeypatch, dwi_h5: dmri.DWI):
    calls = []
    monkeypatch.setattr(quickstart, "Estimator", lambda **kwargs: calls.append(kwargs))

    quickstart.instantiate_estimator_with_model_name(dwi_h5)

    assert calls == [{"model": "mean", "model_kwargs": {"stat": "mean"}, "strategy": "random"}]


@pytest.mark.parametrize(
    "function_name",
    ["instantiate_estimator_with_factory", "instantiate_estimator_with_model_instance"],
)
def test_estimator_with_model_object(
    quickstart, monkeypatch, dwi_h5: dmri.DWI, function_name: str
):
    from nifreeze.model.base import ExpectationModel

    calls = []
    monkeypatch.setattr(quickstart, "Estimator", lambda **kwargs: calls.append(kwargs))

    getattr(quickstart, function_name)(dwi_h5)

    assert len(calls) == 1
    assert calls[0]["strategy"] == "random"
    model = calls[0]["model"]
    assert isinstance(model, ExpectationModel)

    mask = np.ones(len(dwi_h5), dtype=bool)
    mask[0] = False
    expected = np.mean(dwi_h5[mask][0], axis=0)
    np.testing.assert_allclose(model.fit_predict(index=0), expected)


def test_estimator(quickstart, dwi_h5: dmri.DWI):
    initial_motion = dwi_h5.motion
    assert initial_motion is None

    estimator = quickstart.run_dmri_estimation(dataset=dwi_h5)
    assert isinstance(estimator, Estimator)

    motion = dwi_h5.motion
    assert motion is not None
    assert len(motion) == len(dwi_h5)


@pytest.mark.parametrize(
    ("output_format", "filename"),
    [
        ("h5", "aligned_dwi.h5"),
        ("nifti", "aligned_dwi.nii.gz"),
    ],
)
def test_save_results(
    quickstart,
    tmp_path: Path,
    synthetic_dwi: dmri.DWI,
    output_format: str,
    filename: str,
):

    # Give each volume an identity motion estimate so NIfTI export
    # writes an X5 file
    for index in range(len(synthetic_dwi)):
        synthetic_dwi.set_transform(index, np.eye(4))

    out_file = tmp_path / filename
    quickstart.save_results(
        dataset=synthetic_dwi, output_path=out_file, output_format=output_format
    )
    assert out_file.exists()
    if output_format == "nifti":
        assert (tmp_path / "aligned_dwi.x5").exists()
