"""Royston-Sauerbrei D and R2_D explained-variation measure for a risk score.

D is the log-hazard-ratio per unit of a rank-based normal-scores transform of the
score, scaled so that it estimates the separation of the prognostic index on a
standard-deviation scale (Royston and Sauerbrei 2004, Stat Med 23:723-748). R2_D
converts D to a proportion of explained variation under the Cox model's extreme-value
error variance, pi^2/6 (Royston 2006, Stata J 6:83-96).

The estimator replaces the score by its Blom normal scores (average ranks for ties),
divides them by kappa = sqrt(8/pi), and fits a univariable Cox model with no age term.
Because only ranks enter, any strictly monotone transform of the score leaves D
exactly unchanged, and the sign of D follows the score's direction.
"""

import math
from typing import Literal, TypedDict, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm, rankdata

from hrgaming.configuration import CoxFitConfig
from hrgaming.core.hr_metrics import NOT_ESTIMABLE, reference_scale_hr

KAPPA: float = math.sqrt(8 / math.pi)
"""Royston-Sauerbrei scale factor sqrt(8/pi), twice the mean absolute standard normal value."""

BLOM_RANK_OFFSET = 0.375
BLOM_N_OFFSET = 0.25
COX_ERROR_VARIANCE = math.pi**2 / 6
"""Variance of the standard extreme-value error of the Cox model."""

R2DFitStatus = Literal["ok", "constant_score", "not_estimable"]
R2D_FIT_STATUSES: tuple[R2DFitStatus, ...] = get_args(R2DFitStatus)
"""Every fit status an R2_D row may carry.

The R2_D producer (``producers/r2d.py``), the ``extended_data_figure_3`` data loader and the
external merge checks (``producers/external_merge.py``, ``producers/merge_contracts.py``)
all validate ``fit_status`` against it.
"""


class RoystonD(TypedDict):
    """Royston-Sauerbrei D, R2_D and the fit status behind them."""

    D: float
    R2_D: float
    signed_R2_D: float
    fit_status: R2DFitStatus
    convergence: str
    weak_identification: bool
    n: int
    n_events: int


def blom_scores(score: ArrayLike) -> NDArray[np.float64]:
    """Return Blom normal scores of a score, using average ranks for ties.

    Args:
        score: Score per subject, with no missing values.

    Returns:
        ``norm.ppf((rank - 3/8) / (n + 1/4))`` for each subject, in input order.
    """
    values = np.asarray(score, dtype=float)
    ranks = rankdata(values, method="average")
    return np.asarray(
        norm.ppf((ranks - BLOM_RANK_OFFSET) / (values.size + BLOM_N_OFFSET)), dtype=float
    )


def r2d_from_d(d: float) -> float:
    """Convert D to R2_D = (D^2/kappa^2) / (pi^2/6 + D^2/kappa^2).

    Args:
        d: Royston-Sauerbrei D (sign is ignored).

    Returns:
        R2_D in [0, 1).
    """
    scaled = d**2 / KAPPA**2
    return scaled / (COX_ERROR_VARIANCE + scaled)


def null_floor(n_events: int) -> float:
    """Return the null-floor R2_D, 1 / (1 + d * pi^2/6) for d events.

    Args:
        n_events: Number of events in the frame.

    Returns:
        The approximate expected R2_D of a non-prognostic score. It is the plug-in
        value at E[D^2] ~ kappa^2/d under no association, and it is a reference
        level, not a test threshold.
    """
    return 1.0 / (1.0 + n_events * COX_ERROR_VARIANCE)


def royston_d(
    score: ArrayLike, time: ArrayLike, event: ArrayLike, *, cox_fit: CoxFitConfig
) -> RoystonD:
    """Estimate D and R2_D for one score on one survival frame.

    Args:
        score: Score per subject.
        time: Follow-up time per subject.
        event: Event indicator (1 = event, 0 = censored).
        cox_fit: Immutable Cox fit configuration passed to ``reference_scale_hr``.

    Returns:
        ``RoystonD``. A constant score gives D = R2_D = 0 with ``constant_score``.
        The function fits no model then, so convergence is ``not_estimable``, the
        label ``hr_metrics`` gives a fit it did not run. A frame the Cox fit cannot
        estimate gives NaN with ``not_estimable``.

    Raises:
        ValueError: If supplied arrays do not have equal length.
    """
    score_arr = np.asarray(score, dtype=float)
    time_arr = np.asarray(time, dtype=float)
    event_arr = np.asarray(event, dtype=float)
    if not (score_arr.size == time_arr.size == event_arr.size):
        raise ValueError("score, time and event must have equal length")
    n = int(score_arr.size)
    n_events = int(np.nansum(event_arr))
    if np.unique(score_arr[np.isfinite(score_arr)]).size < 2:
        return {
            "D": 0.0,
            "R2_D": 0.0,
            "signed_R2_D": 0.0,
            "fit_status": "constant_score",
            "convergence": NOT_ESTIMABLE,
            "weak_identification": False,
            "n": n,
            "n_events": n_events,
        }
    fit = reference_scale_hr(blom_scores(score_arr) / KAPPA, time_arr, event_arr, cox_fit=cox_fit)
    d = float(fit["beta"])
    if not math.isfinite(d) or fit["status"] != "ok":
        return {
            "D": math.nan,
            "R2_D": math.nan,
            "signed_R2_D": math.nan,
            "fit_status": "not_estimable",
            "convergence": fit["convergence"],
            "weak_identification": fit["weak_identification"],
            "n": int(fit["n"]),
            "n_events": int(fit["n_events"]),
        }
    r2 = r2d_from_d(d)
    return {
        "D": d,
        "R2_D": r2,
        "signed_R2_D": math.copysign(r2, d),
        "fit_status": "ok",
        "convergence": fit["convergence"],
        "weak_identification": fit["weak_identification"],
        "n": int(fit["n"]),
        "n_events": int(fit["n_events"]),
    }
