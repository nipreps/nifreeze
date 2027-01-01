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
"""Quickstart examples for common tasks."""

from pathlib import Path

# docs:imports-start
from nifreeze import data
from nifreeze.estimator import Estimator
from nifreeze.model.base import ExpectationModel, ModelFactory

# docs:imports-end

# docs:pe-definition-start
PHASE_ENCODING = "j-"
# docs:pe-definition-end


def load_dmri(
    dwi_file: Path | None = None,
    brainmask_file: Path | None = None,
    gradients_file: Path | None = None,
    bvec_file: Path | None = None,
    bval_file: Path | None = None,
    h5_file: Path | None = None,
):
    if dwi_file is not None and gradients_file is not None:
        # docs:load-data-gtab-start
        dataset = data.load(
            dwi_file,
            brainmask_file=brainmask_file,
            gradients_file=gradients_file,
            phase_encoding=PHASE_ENCODING,
        )
        # docs:load-data-gtab-end
    elif dwi_file is not None and bvec_file is not None and bval_file is not None:
        # docs:load-data-bvec-bval-start
        dataset = data.load(
            dwi_file,
            bvec_file=bvec_file,
            brainmask_file=brainmask_file,
            bval_file=bval_file,
            phase_encoding=PHASE_ENCODING,
        )
        # docs:load-data-bvec-bval-end
    elif h5_file is not None:
        # docs:load-data-h5-start
        dataset = data.DWI.from_filename(h5_file)
        # docs:load-data-h5-end
    else:
        raise ValueError(
            "Provide either gradients_file, both bvec_file and bval_file, or h5_file."
        )

    return dataset


def instantiate_estimator_with_model_name(dataset):
    # docs:model-name-start
    estimator = Estimator(model="mean", model_kwargs={"stat": "mean"}, strategy="random")
    # docs:model-name-end


def instantiate_estimator_with_factory(dataset):
    # docs:model-factory-start
    model = ModelFactory.init("mean", dataset=dataset, stat="mean")
    estimator = Estimator(model=model, strategy="random")
    # docs:model-factory-end


def instantiate_estimator_with_model_instance(dataset):
    # docs:model-instance-start
    model = ExpectationModel(dataset, stat="mean")
    estimator = Estimator(model=model, strategy="random")
    # docs:model-instance-end


def predict_volume(dataset):
    # docs:model-predict-start
    model = ExpectationModel(dataset, stat="mean")
    prediction = model.fit_predict(index=3)
    # docs:model-predict-end
    return prediction


def run_dmri_estimation(
    dataset,
    align_kwargs: dict | None = None,
    omp_nthreads: int = 4,
    n_jobs: int = 4,
    seed: int = 42,
):
    # docs:estimator-instantiation-start
    estimator = Estimator(
        model="trivial",
        strategy="random",
    )
    # docs:estimator-instantiation-end

    # docs:estimator-run-start
    _ = estimator.run(
        dataset,
        align_kwargs=align_kwargs,
        omp_nthreads=omp_nthreads,
        n_jobs=n_jobs,
        seed=seed,
    )
    # docs:estimator-run-end

    # docs:estimator-run-eddy-start
    # One pass of GEM
    Estimator("gqi-krr", estimates="eddy", backend="gem").run(dataset, seed=42)
    # Each volume registered on its own
    Estimator("gqi-krr", estimates="eddy").run(dataset, seed=42)
    # docs:estimator-run-eddy-end

    return estimator


def save_results(dataset, output_path: Path, output_format: str = "h5"):
    if output_format == "h5":
        # docs:save-results-h5-start
        dataset.to_filename(output_path)
        # docs:save-results-h5-end
    elif output_format == "nifti":
        # docs:save-results-nifti-start
        # With ``write_estimates=True``, the estimates are written next to it, into one
        # X5 file (``{output_path}.x5``): the head motion first, which plain X5 readers
        # get, and the eddy currents after it, chained in the order they apply
        # (``eddy @ motion``).
        dataset.to_nifti(output_path, write_estimates=True)
        # docs:save-results-nifti-end
    else:
        raise ValueError(f"Unsupported output format: {output_format}")
