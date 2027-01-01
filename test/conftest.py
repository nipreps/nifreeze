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
"""py.test configuration."""

import os
import sys
from pathlib import Path
from types import ModuleType

import nibabel as nb
import numpy as np
import pytest

try:
    import resource as _resource  # POSIX only
except ImportError:  # pragma: no cover - Windows
    resource: ModuleType | None = None
else:
    resource = _resource


def peak_rss_mb(fn, *args, **kwargs) -> float:
    """Peak *incremental* resident memory (MB) of running ``fn`` in a child.

    The callable runs in a ``fork``-ed child so closures and lambdas execute
    without pickling. The child measures its own ``ru_maxrss`` high-water delta
    (from just after the fork to just after ``fn`` returns) and returns it
    through a pipe, making the measurement immune to the parent's resident
    footprint or to high-water pollution from earlier tests. POSIX only.

    ``ru_maxrss`` is reported in KiB on Linux and in bytes on macOS.
    """
    if resource is None or not hasattr(os, "fork"):
        pytest.skip("peak-RSS probe requires os.fork and the resource module (POSIX)")

    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child process
        code = 0
        try:
            os.close(read_fd)
            start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            fn(*args, **kwargs)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            os.write(write_fd, str(peak - start).encode())
        except BaseException:
            code = 1
        finally:
            os.close(write_fd)
            os._exit(code)

    os.close(write_fd)
    payload = b""
    while chunk := os.read(read_fd, 4096):
        payload += chunk
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError("peak-RSS child process raised while running the probe target")

    units = 1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0  # ru_maxrss -> MB
    return int(payload) / units


@pytest.fixture
def peak_rss():
    """Return the :func:`peak_rss_mb` probe as a fixture."""
    return peak_rss_mb


test_data_env = os.getenv("TEST_DATA_HOME", str(Path.home() / "nifreeze-tests"))
test_output_dir = os.getenv("TEST_OUTPUT_DIR")
test_workdir = os.getenv("TEST_WORK_DIR")
phantoms_env = os.getenv("NIFREEZE_PHANTOMS")

_datadir = (Path(__file__).parent / "data").absolute()


def pytest_report_header(config):
    return f"""\
TEST_DATA_HOME: {test_data_env}.
TEST_OUTPUT_DIR: {test_output_dir or "<unset> (output files will be discarded)"}.
TEST_WORK_DIR: {test_workdir or "<unset> (intermediate files will be discarded)"}.
NIFREEZE_PHANTOMS: {phantoms_env or "<unset> (the phantom tests are skipped)"}.
"""


@pytest.fixture(autouse=True)
def doctest_imports(doctest_namespace):
    """Populates doctests with some conveniency imports."""
    doctest_namespace["np"] = np
    doctest_namespace["nb"] = nb
    doctest_namespace["os"] = os
    doctest_namespace["Path"] = Path
    doctest_namespace["repodata"] = _datadir


@pytest.fixture(scope="session")
def outdir():
    """Determine if test artifacts should be stored somewhere or deleted."""
    return None if test_output_dir is None else Path(test_output_dir)


@pytest.fixture(scope="session")
def datadir():
    """Return a data path outside the package's structure (i.e., large datasets)."""
    return Path(test_data_env)


@pytest.fixture(scope="session")
def phantoms():
    """Root of the CI phantom (``tools/phantoms/phantom.py fixture``); skip without it."""
    if not phantoms_env or not Path(phantoms_env).is_dir():
        pytest.skip("NIFREEZE_PHANTOMS does not point to a phantom dataset")
    return Path(phantoms_env)


@pytest.fixture(scope="session")
def repodata():
    """Return the path to this repository's test data folder."""
    return _datadir


def pytest_addoption(parser):
    parser.addoption(
        "--warnings-as-errors",
        action="store_true",
        help="Consider all uncaught warnings as errors.",
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    have_werrors = os.getenv("NIFREEZE_WERRORS", False)
    have_werrors = session.config.getoption("--warnings-as-errors", False) or have_werrors
    if have_werrors:
        # Check if there were any warnings during the test session
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter.stats.get("warnings", None):
            session.exitstatus = 2


@pytest.hookimpl
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    have_werrors = os.getenv("NIFREEZE_WERRORS", False)
    have_werrors = config.getoption("--warnings-as-errors", False) or have_werrors
    have_warnings = terminalreporter.stats.get("warnings", None)
    if have_warnings and have_werrors:
        terminalreporter.ensure_newline()
        terminalreporter.section("Werrors", sep="=", red=True, bold=True)
        terminalreporter.line(
            "Warnings as errors: Activated.\n"
            f"{len(have_warnings)} warnings were raised and treated as errors.\n"
        )


@pytest.fixture(autouse=True)
def random_number_generator(request):
    """Automatically set a fixed-seed random number generator for all tests."""
    request.node.rng = np.random.default_rng(1234)


def _generate_random_uniform_nd_data(request, size, a=0.0, b=1.0):
    rng = request.node.rng
    data = rng.random(size=size).astype(np.float32)
    return (b - a) * data + a


def volumes_first(data: np.ndarray) -> np.ndarray:
    """Move the volumes of a NIfTI-ordered ``(X, Y, Z, N)`` array to the first axis.

    Datasets store ``(N, X, Y, Z)``; drawing random data in NIfTI order and then
    moving the axis keeps the drawn values identical to the volumes-last layout.
    """
    return np.ascontiguousarray(np.moveaxis(data, -1, 0))


def _generate_random_uniform_spatial_data(request, size, a, b):
    data = _generate_random_uniform_nd_data(request, size, a, b)
    affine = np.eye(4, dtype="float32")
    return data, affine


@pytest.fixture
def setup_random_uniform_spatial_data(request):
    """Automatically generate random spatial data for tests."""

    size = (32, 32, 32, 5)
    a = 0.0
    b = 1.0
    if hasattr(request, "param"):
        size, a, b = request.param
    else:
        marker = request.node.get_closest_marker("random_uniform_spatial_data")
        if marker:
            size, a, b = marker.args

    return _generate_random_uniform_spatial_data(request, size, a, b)


@pytest.fixture
def setup_random_uniform_ndim_data(request):
    """Automatically generate random data for tests."""
    marker = request.node.get_closest_marker("random_uniform_ndim_data")

    size = (32, 32, 32, 5)
    a = 0.0
    b = 1.0
    if hasattr(request, "param"):
        size, a, b = request.param
    else:
        marker = request.node.get_closest_marker("random_uniform_ndim_data")
        if marker:
            size, a, b = marker.args

    return _generate_random_uniform_nd_data(request, size, a, b)


def _generate_random_choices(rng, values, count):
    values = set(values)

    num_elements = len(values)

    if count < num_elements:
        raise ValueError(
            "Count must be at least the number of unique values to guarantee inclusion"
            f"Provided: {count} and {values}."
        )

    # Start by assigning one of each value
    selected_values = list(values)

    # Distribute remaining count: randomly distribute N among the values
    remaining = count - num_elements
    partitions = rng.multinomial(remaining, np.ones(num_elements) / num_elements)

    # Add the remaining values according to the partitions
    for val, extra_count in zip(values, partitions, strict=True):
        selected_values.extend([val] * extra_count)

    return sorted(selected_values)


def _generate_random_bvals(rng, b0s, shells, n_gradients):
    # Generate a random number of elements for each shell
    bvals_shells = _generate_random_choices(rng, shells, n_gradients)

    bvals = np.hstack([b0s * [0], bvals_shells])

    return bvals


def _generate_random_bvecs(rng, b0s, n_gradients):
    from dipy.core.geometry import normalized_vector

    vectors = normalized_vector(rng.random((3, n_gradients)), axis=0).T
    if b0s:
        vectors = np.vstack([np.zeros((b0s, 3)), vectors])
    return vectors


@pytest.fixture
def setup_random_bval_data(request):
    """Automatically generate random b-val data for tests."""

    n_gradients = 10
    shells = (1000, 2000, 3000)
    b0s = 1
    if hasattr(request, "param"):
        n_gradients, shells, b0s = request.param
    else:
        marker = request.node.get_closest_marker("random_bval_data")
        if marker:
            n_gradients, shells, b0s = marker.args

    rng = request.node.rng
    return _generate_random_bvals(rng, b0s, shells, n_gradients)


@pytest.fixture
def setup_random_bvec_data(request, bvals, bval_tolerance):
    """Automatically generate random b-vec data for tests."""
    rng = request.node.rng

    is_b0 = np.abs(bvals) <= bval_tolerance
    b0s = np.sum(is_b0)
    n_gradients = np.sum(~is_b0)

    return _generate_random_bvecs(rng, b0s, n_gradients)


@pytest.fixture
def setup_random_gtab_data(request):
    """Automatically generate random gtab data for tests."""
    marker = request.node.get_closest_marker("random_gtab_data")

    n_gradients = 10
    shells = (1000, 2000, 3000)
    b0s = 1
    if hasattr(request, "param"):
        n_gradients, shells, b0s = request.param
    else:
        marker = request.node.get_closest_marker("random_gtab_data")
        if marker:
            n_gradients, shells, b0s = marker.args

    rng = request.node.rng

    bvals = _generate_random_bvals(rng, b0s, shells, n_gradients)
    bvecs = _generate_random_bvecs(rng, b0s, n_gradients)

    return bvals, bvecs


@pytest.fixture
def setup_random_base_data(request):
    """Automatically generate random BaseDataset data for tests."""

    vol_size = (4, 4, 4)
    volumes = 5
    if hasattr(request, "param"):
        vol_size, volumes = request.param
    else:
        marker = request.node.get_closest_marker("random_base_data")
        if marker:
            vol_size, volumes = marker.args

    rng = request.node.rng

    base_dataobj, affine = _generate_random_uniform_spatial_data(
        request, (*vol_size, volumes), 0.0, 1.0
    )
    base_dataobj = volumes_first(base_dataobj)
    brainmask_dataobj = rng.choice([True, False], size=vol_size).astype(bool)
    motion = rng.random((volumes, 4, 4))
    datahdr = None

    return (
        base_dataobj,
        affine,
        brainmask_dataobj,
        motion,
        datahdr,
    )


@pytest.fixture
def setup_random_dwi_data(request, setup_random_gtab_data):
    """Automatically generate random DWI data for tests."""

    b0_thres = 50
    vol_size = (2, 2, 2)
    use_random_gtab = True
    if hasattr(request, "param"):
        b0_thres, vol_size, use_random_gtab = request.param
    else:
        marker = request.node.get_closest_marker("random_dwi_data")
        if marker:
            b0_thres, vol_size, use_random_gtab = marker.args

    rng = request.node.rng

    if use_random_gtab:
        bvals, bvecs = setup_random_gtab_data
    else:
        from dipy.io.gradients import read_bvals_bvecs

        bvals, bvecs = read_bvals_bvecs(
            str(_datadir / "hcph_multishell.bval"),
            str(_datadir / "hcph_multishell.bvec"),
        )
        if bvecs.ndim == 1:
            bvecs = bvecs[np.newaxis, :]
        if bvecs.shape[1] != 3 and bvecs.shape[0] == 3:
            bvecs = bvecs.T

    n_gradients = np.count_nonzero(bvals)
    b0s = len(bvals) - n_gradients
    volumes = n_gradients + b0s

    dwi_dataobj, affine = _generate_random_uniform_spatial_data(
        request, (*vol_size, volumes), 0.0, 1.0
    )
    dwi_dataobj = volumes_first(dwi_dataobj)
    brainmask_dataobj = rng.choice([True, False], size=vol_size).astype(bool)
    gradients = np.column_stack((bvecs, bvals)).astype("float32")

    return (
        dwi_dataobj,
        affine,
        brainmask_dataobj,
        gradients,
        b0_thres,
    )


@pytest.fixture
def setup_random_pet_data(request):
    """Automatically generate random PET data for tests."""
    marker = request.node.get_closest_marker("random_pet_data")

    n_frames = 5
    vol_size = (4, 4, 4)
    frame_time = np.arange(n_frames, dtype=np.float32) + 1

    if hasattr(request, "param"):
        n_frames, vol_size, frame_time = request.param
    elif marker:
        n_frames, vol_size, frame_time = marker.args

    frame_time = np.asarray(frame_time)
    frame_time -= frame_time[0]
    frame_duration = np.diff(frame_time)
    if len(frame_duration) == (len(frame_time) - 1):
        frame_duration = np.append(frame_duration, frame_duration[-1])
    midframe = frame_time + frame_duration / 2
    total_duration = float(frame_time[-1] + frame_duration[-1])

    rng = request.node.rng

    pet_dataobj, affine = _generate_random_uniform_spatial_data(
        request, (*vol_size, n_frames), 0.0, 1.0
    )
    pet_dataobj = volumes_first(pet_dataobj)
    brainmask_dataobj = rng.choice([True, False], size=vol_size).astype(bool)

    return (
        pet_dataobj,
        affine,
        brainmask_dataobj,
        frame_time,
        midframe,
        total_duration,
    )
