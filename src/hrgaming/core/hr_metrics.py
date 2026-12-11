"""Standardized, age-adjusted mortality hazard ratio.

The steps match BioLearn's biolearn/mortality.calculate_mortality_hazard_ratios:
  1. Standardize the risk score across subjects (z-score).
  2. Fit a lifelines Cox PH model with the z-scored score and age as covariates, adding
     age only when it is available.
  3. Report HR = exp(beta_score), the age-adjusted hazard ratio per SD.

lifelines 0.30.3 ``CoxPHFitter`` handles ties in follow-up time with Efron's
approximation in the semiparametric partial likelihood
(``_newton_raphson_for_efron_model``). This module configures no other tie handling.

This module decides convergence itself. Every fit runs the configured escalating Cox
Newton ladder and reports which rung produced the returned estimate, whether that rung
returned without a captured convergence warning, and the flatness and collinearity
diagnostics of the fitted design. Callers must read those fields. The module records and
consumes each lifelines ``ConvergenceWarning``, so none reaches a caller's warning filter.

The module also computes Harrell's C-index for the same score. It does not implement
Uno's C.
"""

import warnings
from collections.abc import Mapping
from typing import Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError, ConvergenceWarning
from lifelines.utils import concordance_index, inv_normal_cdf
from numpy.typing import ArrayLike, NDArray

from hrgaming.configuration import CoxFitConfig

NORMAL_95_QUANTILE = float(inv_normal_cdf(0.975))
"""Two-sided 95% normal quantile, from the same helper that lifelines uses for its intervals."""

CONVERGED = "converged"
NOT_CONVERGED = "not_converged"
NOT_ESTIMABLE = "not_estimable"
NUMERICAL_ESTIMATOR = "cox_newton_raphson"

CONVERGED_ESTIMABLE = "converged_estimable"
WEAKLY_IDENTIFIED = "weakly_identified"
NONESTIMABLE = "nonestimable"
FIT_FAILED = "fit_failed"
REPORTABLE_FINITE_FIT_STATUSES = frozenset({"ok", WEAKLY_IDENTIFIED})
"""Values of ``fit_status`` whose Cox estimates are finite and reportable."""
CoxStatus = Literal[
    "converged_estimable",
    "weakly_identified",
    "nonestimable",
    "fit_failed",
]
"""Exhaustive scientific classification of a returned Cox result."""
CoxLegacyStatus = Literal[
    "ok",
    "invalid_analysis_frame",
    "not_identifiable",
    "constant_score",
    "no_within_age_variation",
    "fit_failed",
    "nonfinite_estimate",
]
"""Outcome of the estimator itself, before it is mapped to a fit status and reportability."""
CoxFitStatus = Literal["ok", "weakly_identified", "nonestimable", "fit_failed"]
"""Fit status written to the results tables and used to select reportable estimates."""
CoxConvergenceStatus = Literal["converged", "not_converged", "not_estimable"]
"""Numerical convergence state of the coefficient that a result reports."""


class CoxFitAttempt(TypedDict):
    """Audit record for one attempted Newton-ladder rung."""

    rung: str
    fit_options: dict[str, int | float] | None
    outcome: Literal["converged", "convergence_warning", "convergence_error"]
    convergence_warnings: tuple[str, ...]
    error: str


class DesignDiagnostics(TypedDict):
    """Scale-free diagnostics for a Cox design matrix."""

    design_condition_number: float
    design_rank: int
    score_kurtosis: float
    max_abs_standardized_score: float


class CoxResult(TypedDict):
    """Typed Cox result with separate numerical and scientific statuses."""

    hr: float
    ci_low: float
    ci_high: float
    p: float
    beta: float
    se: float
    n: int
    n_events: int
    status: CoxLegacyStatus
    score_sd: float
    hr_estimator: str
    fit_rung: str
    convergence: CoxConvergenceStatus
    weak_identification: bool
    fit_attempts: tuple[CoxFitAttempt, ...]
    cox_status: CoxStatus
    fit_status: CoxFitStatus
    design_condition_number: float
    score_kurtosis: float
    max_abs_standardized_score: float
    error: NotRequired[str]
    scale: NotRequired[Literal["fixed_reference", "residual_sd"]]


def reportable_finite_estimate_mask(statuses: pd.Series) -> pd.Series:
    """Return a mask of the rows whose estimates can enter numeric reports and plots.

    Args:
        statuses: ``fit_status`` values.

    Returns:
        Boolean Series aligned to ``statuses``. Both converged-estimable (``ok``)
        and finite ``weakly_identified`` rows are reportable.
    """
    return statuses.isin(REPORTABLE_FINITE_FIT_STATUSES)


def _cox_status_fields(cox_status: CoxStatus) -> dict[str, str]:
    """Return the typed ``cox_status`` and the table ``fit_status`` for one classification."""
    return {
        "cox_status": cox_status,
        "fit_status": "ok" if cox_status == CONVERGED_ESTIMABLE else cox_status,
    }


def complete_case_mask(
    score: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    age: ArrayLike | None = None,
) -> NDArray[np.bool_]:
    """Return the analysis-cohort mask of finite inputs with positive follow-up time.

    The mask checks age only when ``age`` is supplied.

    Raises:
        ValueError: If supplied arrays do not have equal length.
    """
    score_values = np.ravel(np.asarray(score, float))
    time_values = np.ravel(np.asarray(time, float))
    event_values = np.ravel(np.asarray(event, float))
    age_values = None if age is None else np.ravel(np.asarray(age, float))
    lengths = {len(score_values), len(time_values), len(event_values)}
    if age_values is not None:
        lengths.add(len(age_values))
    if len(lengths) != 1:
        raise ValueError("score, time, event, and age must have equal length")
    mask = np.isfinite(score_values) & np.isfinite(time_values) & np.isfinite(event_values)
    mask &= time_values > 0
    if age_values is not None:
        mask &= np.isfinite(age_values)
    return mask


def _cox_analysis_frame(score, time, event, age=None, covariates=None):
    """Return the complete-case Cox frame restricted to positive follow-up.

    Args:
        score (np.ndarray): Risk score per subject.
        time (np.ndarray): Follow-up time per subject.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        age (np.ndarray | None): Optional age covariate per subject.
        covariates (dict | None): Optional mapping {name: array} of extra covariates.

    Returns:
        pd.DataFrame: Columns ``score``, ``time``, ``event``, ``age`` when supplied,
            and one column per extra covariate. Rows with any non-finite value or with
            ``time <= 0`` are dropped.

    Raises:
        ValueError: If supplied arrays do not have equal length.
    """
    raw = {
        "score": np.ravel(np.asarray(score, float)),
        "time": np.ravel(np.asarray(time, float)),
        "event": np.ravel(np.asarray(event, float)),
    }
    if age is not None:
        raw["age"] = np.ravel(np.asarray(age, float))
    if covariates:
        raw.update(
            {name: np.ravel(np.asarray(values, float)) for name, values in covariates.items()}
        )
    if len({len(values) for values in raw.values()}) != 1:
        raise ValueError("all Cox input arrays must have equal length")
    df = pd.DataFrame(raw).replace([np.inf, -np.inf], np.nan).dropna()
    return df[df["time"] > 0].copy()


def design_diagnostics(df: pd.DataFrame) -> DesignDiagnostics:
    """Return flatness and collinearity diagnostics for one Cox analysis frame.

    The function computes every diagnostic on the column-standardized design, so none
    depends on the units of the submitted score or of age.

    Args:
        df (pd.DataFrame): Complete-case Cox frame with a ``score`` column, a
            ``time`` column, an ``event`` column, and one column per remaining
            covariate. Row grain is one subject. All values must be finite.

    Returns:
        dict: ``design_condition_number`` (2-norm condition number of the
            column-standardized covariate matrix; 1.0 for a single covariate,
            ``inf`` for a degenerate column, and large when the score is nearly
            collinear with age), ``design_rank`` (numerical rank of that matrix),
            ``score_kurtosis`` (excess kurtosis of the standardized score, biased
            Fisher definition ``m4 / m2**2 - 3``; large values mean a few extreme
            points dominate the partial likelihood), and
            ``max_abs_standardized_score`` (largest absolute standardized score).
            Kurtosis and the maximum are NaN for a constant score.
    """
    covariates = [name for name in df.columns if name not in {"time", "event"}]
    design = df.loc[:, covariates].to_numpy(float)
    design_sd = design.std(axis=0, ddof=0)
    if design.size == 0 or np.any(~np.isfinite(design_sd)) or np.any(design_sd <= 0.0):
        condition_number = float("inf")
        rank = 0
    else:
        standardized_design = (design - design.mean(axis=0)) / design_sd
        condition_number = float(np.linalg.cond(standardized_design))
        rank = int(np.linalg.matrix_rank(standardized_design))
    score = df["score"].to_numpy(float)
    centred = score - score.mean()
    second_moment = float((centred**2).mean())
    if second_moment > 0.0:
        kurtosis = float((centred**4).mean() / second_moment**2 - 3.0)
        max_abs = float(np.abs(centred / np.sqrt(second_moment)).max())
    else:
        kurtosis = float("nan")
        max_abs = float("nan")
    return {
        "design_condition_number": condition_number,
        "design_rank": rank,
        "score_kurtosis": kurtosis,
        "max_abs_standardized_score": max_abs,
    }


_EMPTY_DIAGNOSTICS = {
    "design_condition_number": float("nan"),
    "design_rank": 0,
    "score_kurtosis": float("nan"),
    "max_abs_standardized_score": float("nan"),
}


def _fit_diagnostic_fields(diagnostics):
    """Project design diagnostics onto the reported result fields."""
    return {
        "design_condition_number": float(diagnostics["design_condition_number"]),
        "score_kurtosis": float(diagnostics["score_kurtosis"]),
        "max_abs_standardized_score": float(diagnostics["max_abs_standardized_score"]),
    }


def coherent_cox_estimates(
    result: Mapping[str, object],
) -> tuple[NDArray[np.float64], str, str]:
    """Return Cox estimates with a status and error that cannot overstate success.

    Args:
        result: Estimator output carrying ``hr``, ``ci_low``, ``ci_high``, ``p``,
            ``status`` and an optional ``error``.

    Returns:
        tuple: The four estimates as a float64 array in (hr, ci_low, ci_high, p)
        order; the coherent status, which is ``"ok"`` only for a successful fit
        whose estimates are finite, positive, CI-ordered and whose p lies in
        ``[0, 1]``; and the coherent error, ``""`` exactly when the status is ok.
    """
    status = str(result["status"])
    error = str(result.get("error", ""))
    estimates = np.asarray(
        [result["hr"], result["ci_low"], result["ci_high"], result["p"]], dtype=float
    )
    finite = np.all(np.isfinite(estimates))
    valid_estimates = (
        finite
        and estimates[0] > 0.0
        and estimates[1] > 0.0
        and estimates[2] > 0.0
        and estimates[1] <= estimates[0] <= estimates[2]
        and 0.0 <= estimates[3] <= 1.0
    )
    if status == "ok" and valid_estimates:
        return estimates, "ok", ""
    if status == "ok":
        status = "invalid_result"
        error = error or ("nonfinite_cox_estimate" if not finite else "invalid_cox_estimate")
    return estimates, status, error or "cox_fit_failed"


def _convergence_warning_text(caught) -> tuple[str, ...]:
    """Return the messages of every captured lifelines ``ConvergenceWarning``."""
    return tuple(
        str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)
    )


def _fit_cox_ladder(df, config: CoxFitConfig):
    """Fit one Cox model along the declared escalating Newton ladder.

    Args:
        df (pd.DataFrame): Complete-case Cox frame with ``time`` and ``event``.
        config: Immutable Cox fit ladder and weak-identification threshold.

    Returns:
        tuple: ``(fit, rung, converged, error, attempts)``. ``fit`` is the reported
            ``CoxPHFitter``, or None when every rung raised ``ConvergenceError``,
            in which case ``error`` holds the last exception. ``rung`` names the
            reported ladder rung, and ``converged`` records whether that rung returned
            without any captured ``ConvergenceWarning``. If none did, the reported rung
            is the first one that returned a finite iterate, even when earlier rungs
            raised. ``attempts`` retains each rung's settings, convergence-warning text,
            and outcome in execution order.
    """
    finite_attempts = []
    attempt_records: list[CoxFitAttempt] = []
    error = None
    for configured_rung in config.rungs:
        rung = configured_rung.name
        options = configured_rung.fit_options
        recorded_options = None if options is None else dict(options)
        fit_kwargs = {} if options is None else {"fit_options": dict(options)}
        caught = []
        try:
            # lifelines signals a stalled Newton solve with a ConvergenceWarning, which
            # is recorded here rather than left to escape into a caller's filter stack.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                fit = CoxPHFitter().fit(df, duration_col="time", event_col="event", **fit_kwargs)
        except ConvergenceError as exc:
            error = exc
            attempt_records.append(
                {
                    "rung": rung,
                    "fit_options": recorded_options,
                    "outcome": "convergence_error",
                    "convergence_warnings": _convergence_warning_text(caught),
                    "error": type(exc).__name__,
                }
            )
            continue
        warning_text = _convergence_warning_text(caught)
        converged = not warning_text
        finite_attempts.append((rung, fit))
        attempt_records.append(
            {
                "rung": rung,
                "fit_options": recorded_options,
                "outcome": "converged" if converged else "convergence_warning",
                "convergence_warnings": warning_text,
                "error": "",
            }
        )
        if converged:
            return fit, rung, True, None, tuple(attempt_records)
    if not finite_attempts:
        return None, "none", False, error, tuple(attempt_records)
    rung, fit = finite_attempts[0]
    return fit, rung, False, None, tuple(attempt_records)


def _score_wald_estimates(cph):
    """Return ``(beta, se, hr, ci_low, ci_high)`` for the ``score`` coefficient.

    The function suppresses numpy overflow and invalid warnings while exponentiating,
    so an unrepresentable hazard ratio comes back as a non-finite value for the caller
    to check.
    """
    beta = float(cph.params_["score"])
    se = float(cph.standard_errors_["score"])
    ci = cph.confidence_intervals_.loc["score"].to_numpy(float)
    with np.errstate(over="ignore", invalid="ignore"):
        hr, ci_low, ci_high = np.exp([beta, ci[0], ci[1]])
    return beta, se, hr, ci_low, ci_high


def _failed_fit(
    df,
    status,
    error=None,
    *,
    score_sd=float("nan"),
    diagnostics=None,
    fit_attempts=(),
):
    """Build a non-estimable Cox result with NaN estimates instead of an infinite HR.

    Args:
        df (pd.DataFrame): Complete-case Cox analysis frame.
        status (str): Machine-readable failure status.
        error (Exception | None): Exception raised during the fit, if any. Only its
            class name is stored.
        score_sd (float): Standardization constant, if the caller already computed it.
        diagnostics (dict | None): Output of ``design_diagnostics`` when the frame
            reached the point where it could be computed.
        fit_attempts (tuple): Ordered Newton-rung audit records already collected.

    Returns:
        dict: NaN estimates with sample size, event count, failure status, and the
            same convergence and diagnostic fields a successful fit reports.
    """
    result = {
        "hr": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p": float("nan"),
        "beta": float("nan"),
        "se": float("nan"),
        "n": len(df),
        "n_events": int(df["event"].sum()) if len(df) else 0,
        "status": status,
        "score_sd": float(score_sd),
        "hr_estimator": NUMERICAL_ESTIMATOR,
        "fit_rung": "none",
        "convergence": NOT_ESTIMABLE,
        "weak_identification": True,
        "fit_attempts": tuple(fit_attempts),
        **_cox_status_fields(FIT_FAILED if status == FIT_FAILED else NONESTIMABLE),
        **_fit_diagnostic_fields(diagnostics or _EMPTY_DIAGNOSTICS),
    }
    if error is not None:
        result["error"] = type(error).__name__
    return result


def standardized_hr(
    score: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    age: ArrayLike | None = None,
    covariates: Mapping[str, ArrayLike] | None = None,
    *,
    cox_fit: CoxFitConfig,
) -> CoxResult:
    """Return the age-adjusted per-SD Cox hazard ratio for a risk score.

    The function standardizes the score after restricting the Cox analysis frame to
    complete cases with positive follow-up. The hazard ratio is therefore per one
    standard deviation of the *submitted* score within the analysis cohort, and
    ``score_sd`` holds that divisor. Ties in ``time`` use Efron's approximation (the
    lifelines 0.30.3 default). Non-estimable fits return NaN estimates and a
    machine-readable status instead of an infinite hazard ratio.

    This function, not the caller, decides convergence. The fit escalates through the
    configured Cox fit rungs, and the returned ``convergence``, ``fit_rung`` and
    ``weak_identification`` fields state whether the reported coefficient comes from a
    warning-free fit. A captured ``ConvergenceWarning`` marks its rung as not converged
    and moves the fit to the next rung. The function never reads warning text as
    success, and no captured warning escapes it.

    Args:
        score (np.ndarray): Risk score per subject, any finite units. Rows with a
            non-finite score, time, event, or age are dropped before fitting.
        time (np.ndarray): Follow-up time per subject; must be > 0 to be used.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        age (np.ndarray | None): Optional age per subject to adjust for, in years.
        covariates (dict | None): Optional mapping {name: array} of extra covariates.
        cox_fit: Immutable Cox fit ladder and weak-identification threshold.

    Returns:
        dict: ``hr``, ``ci_low``, ``ci_high`` (per-SD hazard ratio and its 95%
            Wald interval), ``p``, ``beta``, ``se`` (log-hazard scale), ``n``,
            ``n_events``, reportability ``status``, ``fit_status`` (``ok`` only for a
            converged estimable fit), typed ``cox_status``, ``score_sd`` (the
            standardization constant, population SD with ddof=0), ``hr_estimator``,
            ``fit_rung``, ordered ``fit_attempts``, ``convergence``,
            ``weak_identification``, ``design_condition_number``, ``score_kurtosis``,
            and ``max_abs_standardized_score``.

    Raises:
        ValueError: If supplied arrays do not have equal length.
    """
    df = _cox_analysis_frame(score, time, event, age, covariates)
    if len(df) < 10 or not set(df["event"].unique()).issubset({0.0, 1.0}):
        return _failed_fit(df, "invalid_analysis_frame")
    if df["event"].sum() < 5:
        return _failed_fit(df, "not_identifiable")
    sd = float(df["score"].std(ddof=0))
    if not np.isfinite(sd) or sd <= 0 or df["score"].nunique() < 2:
        return _failed_fit(df, "constant_score", score_sd=sd)
    df["score"] = (df["score"] - df["score"].mean()) / sd
    diagnostics = design_diagnostics(df)

    try:
        cph, rung, converged, ladder_error, fit_attempts = _fit_cox_ladder(df, cox_fit)
    except Exception as exc:
        return _failed_fit(df, "fit_failed", exc, score_sd=sd, diagnostics=diagnostics)
    if cph is None:
        return _failed_fit(
            df,
            "fit_failed",
            ladder_error,
            score_sd=sd,
            diagnostics=diagnostics,
            fit_attempts=fit_attempts,
        )

    beta, se, hr, ci_low, ci_high = _score_wald_estimates(cph)
    if not np.all(np.isfinite([hr, ci_low, ci_high, beta, se])):
        return _failed_fit(
            df,
            "nonfinite_estimate",
            score_sd=sd,
            diagnostics=diagnostics,
            fit_attempts=fit_attempts,
        )
    return {
        "hr": float(hr),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p": float(cph.summary.loc["score", "p"]),
        "beta": beta,
        "se": se,
        "n": len(df),
        "n_events": int(df["event"].sum()),
        "status": "ok",
        "score_sd": sd,
        "hr_estimator": NUMERICAL_ESTIMATOR,
        "fit_rung": rung,
        "convergence": CONVERGED if converged else NOT_CONVERGED,
        "weak_identification": not converged,
        "fit_attempts": fit_attempts,
        **_cox_status_fields(CONVERGED_ESTIMABLE if converged else WEAKLY_IDENTIFIED),
        **_fit_diagnostic_fields(diagnostics),
    }


def _reference_result_metadata(result, score_sd, design_condition_number):
    """Attach fixed-reference diagnostics to a Cox result."""
    result["score_sd"] = float(score_sd)
    result["design_condition_number"] = float(design_condition_number)
    result["scale"] = "fixed_reference"
    return result


def reference_scale_hr(
    score: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    age: ArrayLike | None = None,
    covariates: Mapping[str, ArrayLike] | None = None,
    *,
    cox_fit: CoxFitConfig,
) -> CoxResult:
    """Fit a Cox HR per one fixed score unit without re-standardizing the score.

    A constant score has no within-age variation, so the function reports it as
    HR = 1 with NaN uncertainty. Other non-estimable fits return NaN estimates.

    Ties in ``time`` use Efron's approximation (the lifelines 0.30.3 default). This
    estimator runs the single default Newton solve, not the escalating ladder of
    ``standardized_hr``. It records ``convergence`` and ``weak_identification`` so a
    stalled solve shows in the output rather than passing as an unqualified fit.

    Args:
        score (np.ndarray): Fixed-reference score per subject.
        time (np.ndarray): Follow-up time per subject.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        age (np.ndarray | None): Optional chronological-age covariate.
        covariates (dict | None): Optional mapping of additional Cox covariates.
        cox_fit: Immutable Cox fit ladder. Only the first rung's name is used, as the
            reported ``fit_rung``.

    Returns:
        dict: Cox estimates, fit status, score SD, standardized-design condition
            number, score kurtosis, maximum absolute standardized score, and the
            convergence fields described in ``standardized_hr``. HR is per one
            supplied score unit.
    """
    df = _cox_analysis_frame(score, time, event, age, covariates)
    score_sd = float(df["score"].std(ddof=0)) if len(df) else float("nan")
    if len(df) < 10 or not set(df["event"].unique()).issubset({0.0, 1.0}):
        return _reference_result_metadata(
            _failed_fit(df, "invalid_analysis_frame"), score_sd, float("nan")
        )
    if df["event"].sum() < 5:
        return _reference_result_metadata(
            _failed_fit(df, "not_identifiable"), score_sd, float("nan")
        )
    if not np.isfinite(score_sd) or score_sd <= 0 or df["score"].nunique() < 2:
        result = _failed_fit(df, "no_within_age_variation")
        result.update({"hr": 1.0, "beta": 0.0})
        return _reference_result_metadata(result, 0.0, float("nan"))

    covariate_names = [name for name in df if name not in {"time", "event"}]
    diagnostics = design_diagnostics(df)
    condition_number = float(diagnostics["design_condition_number"])
    if diagnostics["design_rank"] < len(covariate_names):
        return _reference_result_metadata(
            _failed_fit(df, "not_identifiable", diagnostics=diagnostics),
            score_sd,
            condition_number,
        )

    try:
        # Run the single default Newton solve and record its convergence warnings
        # instead of letting them escape.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            cph = CoxPHFitter().fit(df, duration_col="time", event_col="event")
        warning_text = _convergence_warning_text(caught)
        converged = not warning_text
    except Exception as exc:
        return _reference_result_metadata(
            _failed_fit(df, "fit_failed", exc, diagnostics=diagnostics),
            score_sd,
            condition_number,
        )

    beta, se, hr, ci_low, ci_high = _score_wald_estimates(cph)
    if not np.all(np.isfinite([hr, ci_low, ci_high, beta, se])):
        return _reference_result_metadata(
            _failed_fit(df, "nonfinite_estimate", diagnostics=diagnostics),
            score_sd,
            condition_number,
        )
    result = {
        "hr": float(hr),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p": float(cph.summary.loc["score", "p"]),
        "beta": beta,
        "se": se,
        "n": len(df),
        "n_events": int(df["event"].sum()),
        "status": "ok",
        "hr_estimator": NUMERICAL_ESTIMATOR,
        "fit_rung": cox_fit.rungs[0].name,
        "convergence": CONVERGED if converged else NOT_CONVERGED,
        "weak_identification": not converged,
        "fit_attempts": (
            {
                "rung": cox_fit.rungs[0].name,
                "fit_options": None,
                "outcome": "converged" if converged else "convergence_warning",
                "convergence_warnings": warning_text,
                "error": "",
            },
        ),
        **_cox_status_fields(CONVERGED_ESTIMABLE if converged else WEAKLY_IDENTIFIED),
        **_fit_diagnostic_fields(diagnostics),
    }
    return _reference_result_metadata(result, score_sd, condition_number)


def c_index(score: ArrayLike, time: ArrayLike, event: ArrayLike) -> float:
    """Return Harrell's C-index for a risk score.

    A higher score means higher risk (shorter survival). lifelines
    ``concordance_index`` expects predicted survival times, so the function passes
    ``-score``. Subjects with a non-finite input or ``time <= 0`` are left out.

    Returns:
        float: The concordance index, or NaN if it cannot be computed.
    """
    m = np.isfinite(score) & np.isfinite(time) & np.isfinite(event) & (np.asarray(time) > 0)
    try:
        return float(
            concordance_index(
                np.asarray(time)[m], -np.asarray(score, float)[m], np.asarray(event)[m]
            )
        )
    except Exception:  # lifelines raises ZeroDivisionError on an all-tied comparable set
        return float("nan")
