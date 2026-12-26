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

import numpy as np
import pytest

from nifreeze.data.base import BaseDataset
from nifreeze.registration import elastix
from nifreeze.utils import iterators


@pytest.fixture(scope="module")
def quickstart(load_doc_module):
    return load_doc_module(__file__, "extending_quickstart.py")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"size": 5}, [0, 2, 4, 1, 3]),
        ({"size": 6}, [0, 2, 4, 1, 3, 5]),
        ({"size": 7, "start_index": 2, "stop_index": 6}, [2, 4, 3, 5]),
    ],
)
def test_alternating_iterator(quickstart, kwargs, expected):
    assert list(quickstart.alternating_iterator(**kwargs)) == expected


def test_alternating_estimator(monkeypatch, quickstart):
    vol_shape = (3, 3, 3)
    mask = np.ones(vol_shape, dtype=bool)
    dataset: BaseDataset = BaseDataset(
        dataobj=np.ones((5, *vol_shape)), affine=np.eye(4), brainmask=mask
    )
    visited = []

    def mock_registration(self, fixed, moving, affine, mask, index, init, window):
        visited.append(index)
        return np.eye(4)

    # Ensure pytest restores the module after run_alternating assigns the function
    monkeypatch.setattr(
        iterators, "alternating_iterator", quickstart.alternating_iterator, raising=False
    )
    monkeypatch.setattr(elastix.Elastix, "_register", mock_registration)

    quickstart.run_alternating(dataset, model="avg", clip="none", instant_update=False)

    assert visited == [0, 2, 4, 1, 3]


@pytest.mark.parametrize(
    ("index", "error"),
    [(1, IndexError), (0, ValueError)],
)
def test_neighbor_model_errors(quickstart, index, error):
    vol_shape = (2, 2, 2)
    mask = np.ones(vol_shape, dtype=bool)
    dataset: BaseDataset = BaseDataset(
        dataobj=np.ones((1, *vol_shape)), affine=np.eye(4), brainmask=mask
    )
    model = quickstart.NeighborInterpolationModel(dataset)

    with pytest.raises(error):
        model.fit_predict(index)


@pytest.mark.parametrize(("index", "expected"), [(0, 3), (1, 4.5), (3, 8)])
def test_neighbor_model(quickstart, index, expected):
    vol_shape = (2, 2, 2)
    mask = np.ones(vol_shape, dtype=bool)
    data = np.stack([np.full(vol_shape, value) for value in (1, 3, 8, 20)])
    dataset: BaseDataset = BaseDataset(dataobj=data, affine=np.eye(4), brainmask=mask)
    model = quickstart.NeighborInterpolationModel(dataset)

    # Check predictions at both ends and an interior volume
    expected_volume = np.full(vol_shape, expected)
    assert np.array_equal(model.fit_predict(index), expected_volume)

    # Single-fit mode locks a snapshot of the dataset
    original = dataset.dataobj.copy()
    assert model.fit_predict(None) is None
    assert np.array_equal(model._locked_fit, original)

    # Later dataset changes do not affect predictions from the snapshot
    dataset.dataobj[:] = 0
    assert np.array_equal(model.fit_predict(index), expected_volume)


def test_run_neighbor_model(quickstart, monkeypatch):
    vol_shape = (2, 2, 2)
    mask = np.ones(vol_shape, dtype=bool)
    data = np.stack([np.full(vol_shape, value) for value in (1, 3, 8)])
    dataset: BaseDataset = BaseDataset(dataobj=data, affine=np.eye(4), brainmask=mask)
    visited = []

    def mock_registration(self, fixed, moving, affine, mask, index, init, window):
        visited.append(index)
        return np.eye(4)

    monkeypatch.setattr(elastix.Elastix, "_register", mock_registration)

    quickstart.run_neighbor_model(dataset, clip="none", instant_update=False)

    assert visited == [0, 1, 2]
