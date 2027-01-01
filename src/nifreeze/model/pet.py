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
"""Models for nuclear imaging."""

from abc import ABC, ABCMeta, abstractmethod
from os import cpu_count
from typing import Any, Union

import numpy as np

# from scipy.sparse import linalg as la
from scipy import linalg as la
from scipy.interpolate import BSpline

from nifreeze.data.pet import PET
from nifreeze.model.base import BaseModel, FittingModel, PredictingModel

PET_OBJECT_ERROR_MSG = "Dataset MUST be a PET object."
"""PET object error message."""

PET_MIDFRAME_ERROR_MSG = "Dataset MUST have a 'midframe'."
"""PET midframe error message."""

BSPLINE_CTRL_POINT_SUFFICIENCY_ERROR_MESSAGE = (
    "Number of B-Spline control points must be at least 1."
)
"""B-Spline model control point error message."""

BSPLINE_ORDER_SUFFICIENCY_ERROR_MESSAGE = "B-Spline order must be at least 1."
"""B-spline model order error message."""

DEFAULT_TIMEPOINT_TOL = 1e-2
"""Time frame tolerance in seconds."""

MIN_N_TIMEPOINTS = 4
"""Minimum number of timepoints for PET model fitting."""

DEFAULT_BSPLINE_N_CTRL = 3
"""Default number of B-Spline control points."""

DEFAULT_BSPLINE_ORDER = 3
"""Default B-Spline order."""

MIN_TIMEPOINTS_ERROR_MSG = """\
'min_timepoints' must be a valid dataset size."""
"""PET model fitting minimum fitting timepoint allowed values error."""


def _exec_fit(
    model: FittingModel, data: np.ndarray, chunk: int | None = None, **kwargs: Any
) -> tuple[Any, int | None]:
    return model.fit(data, **kwargs), chunk


def _exec_predict(
    model: PredictingModel, chunk: int | None = None, **kwargs: Any
) -> tuple[np.ndarray, int | None]:
    """Propagate model parameters and call predict."""
    return np.squeeze(model.predict(**kwargs)), chunk


def _build_bspline_knots(x: np.ndarray, n_ctrl: int, order: int) -> np.ndarray:
    """Build an open/clamped B-spline knot vector over the domain of ``x``.

    Constructs a 1D knot vector (in the same units as ``x``) suitable
    for an open/uniform B-spline basis:

      - The first and last knots are repeated ``order + 1`` times (an
        open/clamped knot vector), so the spline is pinned to the endpoints of
        the domain.
      - The interior knots are uniformly spaced in time between the endpoints.

    Parameters
    ----------
    x : :obj:`~numpy.ndarray`
        1D monotonically increasing values defining the domain
        ``[x[0], x[-1]]``. Only the first and last values are used.
    n_ctrl : :obj:`int`
        Number of control points for the spline.
    order : :obj:`int`
        Order of the spline.

    Returns
    -------
    :obj:`~numpy.ndarray`
        1D array of knots with length ``n_ctrl + 2 * (order + 1)``.

    Notes
    -----
    This function assumes ``x`` is sorted and has at least one element. If ``x``
    is not monotonic, the resulting knot vector may be invalid for many spline
    routines.

    """

    # Start and end timepoints
    # Ensure support across the entire domain of `x` by rounding down/up
    x0 = np.floor(x[0])
    x1 = np.ceil(x[-1])
    inner_x = np.linspace(x0, x1, n_ctrl + 2, dtype="float32")[1:-1]

    return np.concatenate(
        [
            np.full(order + 1, x0, dtype="float32"),
            inner_x,
            np.full(order + 1, x1, dtype="float32"),
        ]
    )


class BasePETModel(BaseModel, ABC):
    """Interface and default methods for PET models."""

    __metaclass__ = ABCMeta

    __slots__ = {
        "_model_class": "Defining a model class",
        "_modelargs": "Arguments acceptable by the underlying model",
        "_models": "List with one or more (if parallel execution) model instances",
    }

    # Narrow the inherited dataset type for PET-specific attributes
    _dataset: PET

    def __init__(
        self,
        dataset: PET,
        min_timepoints: int = MIN_N_TIMEPOINTS,
        **kwargs: Any,
    ) -> None:
        """

        Parameters
        ----------
        dataset : :obj:`~nifreeze.data.pet.base.PET`
            Reference to a PET object.
        min_timepoints : :obj:`int`, optional
            Minimum number of timepoints required to fit the model.

        """

        super().__init__(dataset, **kwargs)

        # Duck typing, instead of explicitly testing for PET type
        if not hasattr(dataset, "total_duration"):
            raise TypeError(PET_OBJECT_ERROR_MSG)

        if not hasattr(dataset, "midframe"):
            raise ValueError(PET_MIDFRAME_ERROR_MSG)

        if not 0 < min_timepoints < len(self._dataset):
            raise ValueError(MIN_TIMEPOINTS_ERROR_MSG)

    @property
    def is_fitted(self) -> bool:
        return self._locked_fit is not None

    @abstractmethod
    def fit_predict(self, index: int | None = None, **kwargs: Any) -> Union[np.ndarray, None]:
        """Predict the corrected volume."""
        return None


class BSplinePETModel(BasePETModel):
    """A PET imaging realignment model based on B-Spline approximation.

    The model fits B-Spline coefficients to the frame-wise signal samples
    using least squares. It is an approximation, not an interpolant constrained
    to pass through every frame, so even a locked fit on all frames is not
    expected to reproduce each input frame exactly.
    """

    __slots__ = {
        "_t": "B-Spline knot time-coordinates",
        "_order": "B-Spline order",
        "_n_ctrl": "Number of B-Spline control points",
    }

    _locked_fit: np.ndarray | None

    def __init__(
        self,
        dataset: PET,
        n_ctrl: int = DEFAULT_BSPLINE_N_CTRL,
        order: int = DEFAULT_BSPLINE_ORDER,
        **kwargs: Any,
    ) -> None:
        """Create the B-Spline interpolating matrix.

        Parameters
        ----------
        n_ctrl : :obj:`int`, optional
            Number of internal B-Spline control points that determine the
            flexibility of the temporal fit. Given a hold-out index,
            all frames except the held-out one are used in a least-squares fit
            against the B-spline basis.
            ``n_ctrl`` sets the number of degrees of freedom of that basis.
            Fewer control points produce a smoother approximation; more control
            points allow the curve to track finer temporal detail.
            Boundary knots (``order + 1`` at each end) are added
            automatically to ensure proper edge behavior.
        order : :obj:`int`, optional
            Order of the B-Spline approximation.

        """

        if order < 1:
            raise ValueError(BSPLINE_ORDER_SUFFICIENCY_ERROR_MESSAGE)

        if n_ctrl < 1:
            raise ValueError(BSPLINE_CTRL_POINT_SUFFICIENCY_ERROR_MESSAGE)

        super().__init__(dataset, **kwargs)

        self._order = order

        # Number of control points for the B-Spline basis
        self._n_ctrl = n_ctrl

        # Time-coordinates of the B-Spline knots
        self._t = _build_bspline_knots(self._dataset.midframe, self._n_ctrl, self._order)

    def fit_predict(self, index: int | None = None, **kwargs: Any) -> Union[np.ndarray, None]:
        """Return the corrected volume using B-spline approximation.

        In Leave-One-Volume-Out (LOVO) mode (``index`` is an integer), the model
        fits on all frames except ``index`` and predicts the held-out frame.
        In single-fit mode (``index is None``), the model fits once on all
        frames, locks the fit (``_locked_fit = True``), and returns ``None``
        so subsequent ``fit_predict(index=<int>)`` calls reuse the fit without
        refitting.

        Predictions for times earlier than the configured start time will return
        the prediction for the start time.
        """

        n_jobs = kwargs.pop("n_jobs", min(cpu_count() or 1, 8))

        # If a single-fit has already locked the model, reuse the stored
        # coefficients directly from _locked_fit instead of refitting.
        if self._locked_fit is not None:
            # A repeated request to lock (index=None) an already locked fit
            # produces no prediction
            if index is None:
                return None
            coefficients = self._locked_fit
        else:
            # Generate a time mask for the frames to fit: start with all frames included;
            # in LOVO mode, mask out the held-out frame
            x_mask = np.ones(len(self._dataset), dtype=bool)
            if index is not None:
                x_mask[index] = False

            # Mid-frame times for the training frames
            x = self._dataset.midframe[x_mask].tolist()

            # A_fit.shape = (T, K - order - 1)
            # where t = /n_timepoints (frames), K = n_knots (with padding), so (T, K - 4)
            A_fit = BSpline.design_matrix(x, t=self._t, k=self._order, extrapolate=False)

            # Get data as 2D array (n_timepoints x n_voxels)
            data = (
                self._dataset.dataobj.reshape((len(self._dataset), -1))
                if self._dataset.brainmask is None
                else self._dataset.dataobj[:, self._dataset.brainmask]
            )

            # Perform a least-squares approximation
            X = la.lstsq(
                A_fit.toarray().astype("float64"),
                data[x_mask].astype("float64"),
                cond=None,
                lapack_driver="gelsd",
            )
            coefficients = X[0].T.astype("float32")  # (n_voxels, n_coeffs)

            # In single-fit mode (index=None), lock the fit by storing the
            # coefficients in _locked_fit and return None (no single-frame prediction)
            if index is None:
                self._locked_fit = coefficients
                return None

        # Evaluate the B-spline basis at the target frame's midframe time
        A_pred = BSpline.design_matrix(
            [self._dataset.midframe[index]], self._t, k=self._order, extrapolate=False
        )

        # Multiply basis row (1, n_coeffs) by voxel coefficients (n_voxels, n_coeffs).T
        # to get a 1D prediction vector over the fitted voxels
        # A is T (n_timepoints) x C (n_coeffs)
        # coefficients is V (n_voxels) x C (n_coeffs)
        predicted = np.asarray(
            np.squeeze(A_pred @ coefficients.T), dtype=self._dataset.dataobj.dtype
        )

        brainmask = self._dataset.brainmask
        datashape = self._dataset.shape3d

        # Without a brainmask, 'predicted' covers all voxels in row-major order
        if brainmask is None:
            return np.asarray(predicted.reshape(datashape))

        # With a brainmask, map predictions back into a zero-filled 3D volume
        retval = np.zeros(datashape, dtype=self._dataset.dataobj.dtype)
        retval[brainmask] = predicted
        return retval
