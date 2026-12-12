"""Estimate each score's percentile given age without using survival outcomes.

The Cox standard errors treat the fitted percentiles as known. They omit
uncertainty from estimating the quantile curves.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from hrgaming.arrays import as_float_vector
from hrgaming.configuration import CoxFitConfig, RobustHrConfig
from hrgaming.core.hr_metrics import complete_case_mask, reference_scale_hr


@dataclass(frozen=True)
class ConditionalPercentileDetails:
    """Fitted conditional quantiles and inversion knots, in the original score units."""

    percentiles: NDArray[np.float64]
    levels: NDArray[np.float64]
    quantiles: NDArray[np.float64]
    knots: tuple[NDArray[np.float64], ...]
    knot_levels: tuple[NDArray[np.float64], ...]


def quadratic_age_design(age: ArrayLike, *, config: RobustHrConfig) -> NDArray[np.float64]:
    """Return an orthogonal basis for intercept, standardized age and its square.

    Each column has mean square 1. The function raises ``ValueError`` when the basis
    is rank-deficient.
    """
    ages = as_float_vector(age, "age")
    if len(ages) < 3 or not np.isfinite(ages).all():
        raise ValueError("age requires at least three finite observations")
    spread = float(np.std(ages))
    if not np.isfinite(spread) or spread == 0:
        raise ValueError("rank-deficient quadratic age design")
    z = (ages - float(np.mean(ages))) / spread
    raw = np.column_stack((np.ones(len(ages)), z, z**config.age_basis_degree))
    q, r = np.linalg.qr(raw)
    if np.linalg.matrix_rank(r) < 3:
        raise ValueError("rank-deficient quadratic age design")
    return q * np.sqrt(len(ages))


def _fit_quantiles(
    target: NDArray[np.float64],
    design: NDArray[np.float64],
    levels: NDArray[np.float64],
    config: RobustHrConfig,
) -> NDArray[np.float64]:
    """Solve the dual quantile regressions, one equality per age basis column."""
    objective = -target
    column_sums = design.sum(axis=0)
    options = {
        "dual_feasibility_tolerance": config.solver_tolerance,
        "primal_feasibility_tolerance": config.solver_tolerance,
    }
    fitted = np.empty((len(target), len(levels)))
    for j, tau in enumerate(levels):
        solution = linprog(
            objective,
            A_eq=design.T,
            b_eq=(1.0 - tau) * column_sums,
            bounds=(0.0, 1.0),
            method="highs",
            options=options,
        )
        if not solution.success:
            raise RuntimeError(f"conditional quantile LP failed at tau={tau}: {solution.message}")
        # Minimizing the negative dual objective reverses the sign of the coefficients.
        fitted[:, j] = design @ -solution.eqlin.marginals
    return fitted


def _inversion_knots(
    curve: NDArray[np.float64], levels: NDArray[np.float64], tolerance: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Replace each run of tied quantiles by its mean score and mean level."""
    separate = np.diff(curve) > tolerance
    if separate.all():
        return curve, levels

    edges = np.r_[0, np.flatnonzero(separate) + 1, len(curve)]
    knots, probabilities = curve[edges[:-1]], levels[edges[:-1]]
    for j in np.flatnonzero(np.diff(edges) > 1):
        group = slice(edges[j], edges[j + 1])
        knots[j] = curve[group].mean()
        probabilities[j] = levels[group].mean()
    return knots, probabilities


def _transform(
    score: ArrayLike,
    design: NDArray[np.float64],
    config: RobustHrConfig,
    *,
    keep_details: bool = False,
) -> tuple[NDArray[np.float64], dict[str, Any], ConditionalPercentileDetails | None]:
    """Fit one score on the supplied age basis and optionally retain the curves."""
    scores = as_float_vector(score, "score")
    if len(scores) != len(design) or not np.isfinite(scores).all():
        raise ValueError("score and age must have matching finite values")
    residual = scores - design @ np.linalg.lstsq(design, scores, rcond=None)[0]
    residual_sd, score_sd = float(np.std(residual)), float(np.std(scores))
    levels = np.linspace(config.quantile_min, config.quantile_max, config.quantile_count)
    _, score_counts = np.unique(scores, return_counts=True)
    diagnostics: dict[str, Any] = {
        "age_basis_degree": config.age_basis_degree,
        "quantile_min": config.quantile_min,
        "quantile_max": config.quantile_max,
        "quantile_count": config.quantile_count,
        "score_tied_row_fraction": float(score_counts[score_counts > 1].sum() / len(scores)),
        "score_residual_sd": residual_sd,
    }
    details = None
    if score_sd == 0 or residual_sd <= config.degeneracy_tolerance * max(
        score_sd, np.finfo(float).tiny
    ):
        diagnostics.update(
            quantile_crossing_row_fraction=0.0,
            quantile_plateau_row_fraction=1.0,
            quantile_lower_tail_fraction=0.0,
            quantile_upper_tail_fraction=0.0,
            percentile_sd=0.0,
            robust_transform_sd=0.0,
            degenerate_score=True,
        )
        if keep_details:
            details = ConditionalPercentileDetails(
                np.full(len(scores), 0.5),
                levels,
                np.repeat(scores[:, None], len(levels), axis=1),
                tuple(np.array([value]) for value in scores),
                tuple(np.array([0.5]) for _ in scores),
            )
        return np.zeros_like(scores), diagnostics, details

    target = residual / residual_sd
    fitted = _fit_quantiles(target, design, levels, config)
    crossings = np.any(fitted[:, 1:] < fitted[:, :-1], axis=1)
    fitted.sort(axis=1)
    max_abs = np.maximum(np.abs(fitted[:, 0]), np.abs(fitted[:, -1]))
    tolerances = config.plateau_tolerance * np.maximum(1.0, np.maximum(np.abs(target), max_abs))
    percentile = np.empty(len(scores), dtype=float)
    plateaus = lower = upper = 0
    knots: list[NDArray[np.float64]] = []
    knot_levels: list[NDArray[np.float64]] = []
    for i, (value, curve, tolerance) in enumerate(zip(target, fitted, tolerances, strict=True)):
        values, probabilities = _inversion_knots(curve, levels, tolerance)
        plateaus += len(values) < len(levels)
        if keep_details:
            knots.append(values * residual_sd + (scores[i] - residual[i]))
            knot_levels.append(probabilities.copy())
        equal = np.abs(values - value) <= tolerance
        if equal.any():
            percentile[i] = probabilities[equal].mean()
        else:
            percentile[i] = np.interp(
                value, values, probabilities, left=levels[0], right=levels[-1]
            )
            lower += int(value < values[0])
            upper += int(value > values[-1])

    z = np.sqrt(12.0) * (percentile - 0.5)
    diagnostics.update(
        quantile_crossing_row_fraction=float(np.mean(crossings)),
        quantile_plateau_row_fraction=plateaus / len(scores),
        quantile_lower_tail_fraction=lower / len(scores),
        quantile_upper_tail_fraction=upper / len(scores),
        percentile_sd=float(np.std(percentile)),
        robust_transform_sd=float(np.std(z)),
        degenerate_score=False,
    )
    if keep_details:
        details = ConditionalPercentileDetails(
            percentile,
            levels,
            fitted * residual_sd + (scores - residual)[:, None],
            tuple(knots),
            tuple(knot_levels),
        )
    return z, diagnostics, details


def conditional_percentile_details(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> ConditionalPercentileDetails:
    """Return the fitted quantiles and interpolation knots used in Fig. 2."""
    design = quadratic_age_design(age, config=config)
    _, _, details = _transform(score, design, config, keep_details=True)
    assert details is not None
    return details


def robust_transform_with_diagnostics(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Fit the quantile model once and return Z with its numerical diagnostics."""
    design = quadratic_age_design(age, config=config)
    z, diagnostics, _ = _transform(score, design, config)
    return z, diagnostics


def robust_transform(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> NDArray[np.float64]:
    """Return Z = sqrt(12) * (U - 0.5) for the conditional percentile U.

    Z has unit variance when U is uniform, so the function does not re-standardize it.
    """
    return robust_transform_with_diagnostics(score, age, config=config)[0]


def robust_transform_diagnostics(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> dict[str, Any]:
    """Return the quantile-crossing, plateau, tail-clipping and variation diagnostics."""
    return robust_transform_with_diagnostics(score, age, config=config)[1]


def robust_transform_matrix(
    scores: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> NDArray[np.float64]:
    """Fit each score column independently on a shared age basis."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("scores must be a nonempty two-dimensional matrix")
    design = quadratic_age_design(age, config=config)
    transformed = np.empty_like(values)
    for j, column in enumerate(values.T):
        transformed[:, j], _, _ = _transform(column, design, config)
    return transformed


def robust_hr(
    score: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    age: ArrayLike,
    *,
    config: RobustHrConfig,
    cox_fit: CoxFitConfig,
) -> dict[str, Any]:
    """Return the robust HR, exp(beta) for Z in a Cox model with the quadratic age basis.

    The Cox model adjusts for the same linear and quadratic age columns that the
    transform conditions on. A score with no variation within age gives NaN estimates
    with status ``no_within_age_variation``.
    """
    inputs = (
        as_float_vector(score, "score"),
        as_float_vector(time, "time"),
        as_float_vector(event, "event"),
        as_float_vector(age, "age"),
    )
    mask = complete_case_mask(*inputs)
    scores, times, events, ages = (value[mask] for value in inputs)
    design = quadratic_age_design(ages, config=config)
    transformed, diagnostics, _ = _transform(scores, design, config)
    result: dict[str, Any] = dict(
        reference_scale_hr(
            transformed,
            times,
            events,
            covariates={"age_linear": design[:, 1], "age_quadratic": design[:, 2]},
            cox_fit=cox_fit,
        )
    )
    if diagnostics["degenerate_score"]:
        result.update(
            hr=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            p=float("nan"),
            beta=float("nan"),
            se=float("nan"),
            status="no_within_age_variation",
            fit_status="nonestimable",
        )
        inference_status = "not_applicable"
    elif result["status"] == "ok":
        inference_status = "working_model_generated_covariate"
    else:
        inference_status = "unavailable"
    event_times = times[events == 1]
    has_ties = bool(len(np.unique(event_times)) < len(event_times))
    result.update(
        diagnostics,
        transform="conditional_percentile_quadratic_age",
        inference_status=inference_status,
        covariance_estimator="model_based",
        covariance_status="working_model_generated_covariate",
        has_tied_event_times=has_ties,
        provisional_sandwich_status=(
            "not_reported_lifelines_event_tie_limitation"
            if has_ties
            else "not_reported_unvalidated_generated_covariate"
        ),
    )
    return result


__all__ = [
    "ConditionalPercentileDetails",
    "conditional_percentile_details",
    "quadratic_age_design",
    "robust_hr",
    "robust_transform",
    "robust_transform_diagnostics",
    "robust_transform_matrix",
    "robust_transform_with_diagnostics",
]
