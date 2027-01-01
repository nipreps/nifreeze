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
"""Quickstart examples for extending NiFreeze."""

from nifreeze.estimator import Estimator
from nifreeze.utils import iterators


# docs:custom-iterator-definition-start
from typing import Iterator

from nifreeze.utils.iterators import _resolve_domain


def alternating_iterator(**kwargs) -> Iterator[int]:
    """Visit alternating volumes first, then the remaining volumes.

    >>> list(alternating_iterator(size=5))
    [0, 2, 4, 1, 3]
    >>> list(alternating_iterator(size=8, start_index=2, stop_index=6))
    [2, 4, 3, 5]
    >>> list(alternating_iterator(bvals=[0, 500, 1000]))
    [0, 2, 1]
    """
    # Determine the valid index range from size or dataset metadata
    start, stop = _resolve_domain(**kwargs)

    # Visit every other volume, starting at the first
    yield from range(start, stop, 2)
    # Visit the volumes skipped in the first pass
    yield from range(start + 1, stop, 2)


# docs:custom-iterator-definition-end


def run_alternating(dataset, model, **kwargs):
    """Run an estimator with the custom traversal strategy."""

    # docs:custom-iterator-use-start
    setattr(iterators, "alternating_iterator", alternating_iterator)  # noqa: B010
    estimator = Estimator(model=model, strategy="alternating", backend="elastix")
    return estimator.run(dataset, **kwargs)
    # docs:custom-iterator-use-end


# docs:custom-model-definition-start
from nifreeze.model.base import BaseModel


class NeighborInterpolationModel(BaseModel):
    """Predict each volume from its neighboring volumes."""

    def fit_predict(self, index=None, **kwargs):
        # Single-fit mode stores the data used for subsequent predictions
        if index is None:
            self._locked_fit = self._dataset.dataobj.copy()
            return None

        # Use the locked data if available; otherwise use the current dataset
        volumes = self._dataset.dataobj if self._locked_fit is None else self._locked_fit
        if not 0 <= index < len(volumes):
            raise IndexError("Volume index out of range")
        if len(volumes) < 2:
            raise ValueError("At least two volumes are required")

        # End volumes have only one neighbor
        if index == 0:
            return volumes[1].copy()
        if index == len(volumes) - 1:
            return volumes[-2].copy()

        # Predict an interior volume as the mean of its two neighbors
        return (volumes[index - 1].astype(float) + volumes[index + 1]) / 2


# docs:custom-model-definition-end


def run_neighbor_model(dataset, **kwargs):
    # docs:custom-model-use-start
    model = NeighborInterpolationModel(dataset)
    estimator = Estimator(model=model, strategy="linear", backend="elastix")
    estimator.run(dataset, **kwargs)
    # docs:custom-model-use-end
    return estimator
