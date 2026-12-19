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
"""Example script tests fixtures."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

DOCS_ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def load_doc_module():
    """Return a loader for documentation example modules."""

    def _load(caller_file: str | Path, filename: str) -> ModuleType:
        """Load a sibling example module under an isolated module name."""
        caller_path = Path(caller_file).resolve()
        target_path = caller_path.with_name(filename).resolve()

        if not target_path.is_file():
            raise FileNotFoundError(f"Example script not found: {target_path}")

        rel_no_ext = target_path.relative_to(DOCS_ROOT).with_suffix("")
        module_name = f"docs_example_{rel_no_ext.as_posix().replace('/', '_')}"

        spec = importlib.util.spec_from_file_location(module_name, target_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create module spec for {target_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load


@pytest.fixture
def sample_dmri_paths() -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "test" / "data"
    return {
        "dwi": data_dir / "fileA.nii.gz",
        "bval": data_dir / "ds000114_singleshell.bval",
        "bvec": data_dir / "ds000114_singleshell.bvec",
    }
