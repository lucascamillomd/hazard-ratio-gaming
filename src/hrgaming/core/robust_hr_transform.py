"""Robust HR from a pooled conditional-percentile transform of the score.

The transform maps each score to its percentile given age and never reads the
outcome. The fixed-reference Cox fit on the transformed score reports the working
model-based covariance. That covariance treats the transformed score as known, so it
is not a calibrated unconditional uncertainty.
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


def _percentiles(
    score: ArrayLike,
    age: ArrayLike,
    config: RobustHrConfig,
    *,
    details: list[ConditionalPercentileDetails] | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    scores, ages = as_float_vector(score, "score"), as_float_vector(age, "age")
    if scores.shape != ages.shape or not np.isfinite(scores).all():
        raise ValueError("score and age must have matching finite values")
    design = quadratic_age_design(ages, config=config)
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
    if score_sd == 0 or residual_sd <= config.degeneracy_tolerance * max(
        score_sd, np.finfo(float).tiny
    ):
        percentile = np.full(len(scores), 0.5)
        diagnostics.update(
            quantile_crossing_row_fraction=0.0,
            quantile_plateau_row_fraction=1.0,
            quantile_lower_tail_fraction=0.0,
            quantile_upper_tail_fraction=0.0,
            percentile_sd=0.0,
            robust_transform_sd=0.0,
            degenerate_score=True,
        )
        if details is not None:
            details.append(
                ConditionalPercentileDetails(
                    percentile,
                    levels,
                    np.repeat(scores[:, None], len(levels), axis=1),
                    tuple(np.array([value]) for value in scores),
                    tuple(np.array([0.5]) for _ in scores),
                )
            )
        return percentile, diagnostics
    target = residual / residual_sd
    fitted_columns = []
    for tau in levels:
        # Solve the dual of the unpenalized check-loss LP. The dual has only three
        # equality constraints, so large cohorts cost far less than in the primal LP.
        solution = linprog(
            -target,
            A_eq=design.T,
            b_eq=(1.0 - float(tau)) * design.sum(axis=0),
            bounds=(0.0, 1.0),
            method="highs",
            options={
                "dual_feasibility_tolerance": config.solver_tolerance,
                "primal_feasibility_tolerance": config.solver_tolerance,
            },
        )
        if not solution.success:
            raise RuntimeError(f"conditional quantile LP failed at tau={tau}: {solution.message}")
        # The equality marginals are those of min(-y @ a), so the coefficients are
        # their negatives.
        fitted_columns.append(design @ -solution.eqlin.marginals)
    fitted = np.column_stack(fitted_columns)
    crossings = np.any(np.diff(fitted, axis=1) < 0, axis=1)
    fitted.sort(axis=1)
    percentile = np.empty(len(scores), dtype=float)
    plateaus = np.zeros(len(scores), dtype=bool)
    lower = np.zeros(len(scores), dtype=bool)
    upper = np.zeros(len(scores), dtype=bool)
    knots: list[NDArray[np.float64]] = []
    knot_levels: list[NDArray[np.float64]] = []
    for i, (value, curve) in enumerate(zip(target, fitted, strict=True)):
        tolerance = config.plateau_tolerance * max(1.0, abs(value), float(np.max(np.abs(curve))))
        starts = np.r_[0, np.flatnonzero(np.diff(curve) > tolerance) + 1]
        stops = np.r_[starts[1:], len(curve)]
        unique = np.array([curve[j:k].mean() for j, k in zip(starts, stops, strict=True)])
        unique_levels = np.array([levels[j:k].mean() for j, k in zip(starts, stops, strict=True)])
        if details is not None:
            fitted_age_component = scores[i] - residual[i]
            knots.append(unique * residual_sd + fitted_age_component)
            knot_levels.append(unique_levels)
        plateaus[i] = bool(np.any(stops - starts > 1))
        equal = np.abs(unique - value) <= tolerance
        if equal.any():
            percentile[i] = float(np.mean(unique_levels[equal]))
        else:
            percentile[i] = float(
                np.interp(value, unique, unique_levels, left=levels[0], right=levels[-1])
            )
            lower[i], upper[i] = value < unique[0], value > unique[-1]
    diagnostics.update(
        quantile_crossing_row_fraction=float(np.mean(crossings)),
        quantile_plateau_row_fraction=float(np.mean(plateaus)),
        quantile_lower_tail_fraction=float(np.mean(lower)),
        quantile_upper_tail_fraction=float(np.mean(upper)),
        percentile_sd=float(np.std(percentile)),
        robust_transform_sd=float(np.std(np.sqrt(12.0) * (percentile - 0.5))),
        degenerate_score=False,
    )
    if details is not None:
        details.append(
            ConditionalPercentileDetails(
                percentile,
                levels,
                fitted * residual_sd + (scores - residual)[:, None],
                tuple(knots),
                tuple(knot_levels),
            )
        )
    return percentile, diagnostics


def conditional_percentile_details(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> ConditionalPercentileDetails:
    """Return the fitted quantile model that the transform uses, for the Fig. 2 illustration."""
    details: list[ConditionalPercentileDetails] = []
    _percentiles(score, age, config, details=details)
    return details[0]


def robust_transform_with_diagnostics(
    score: ArrayLike, age: ArrayLike, *, config: RobustHrConfig
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Fit the quantile model once and return Z with its numerical diagnostics."""
    percentile, diagnostics = _percentiles(score, age, config)
    return np.sqrt(12.0) * (percentile - 0.5), diagnostics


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
    """Return the transform of each score-matrix column, each from its own quantile model."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("scores must be a nonempty two-dimensional matrix")
    return np.column_stack(
        [robust_transform(values[:, j], age, config=config) for j in range(values.shape[1])]
    )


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
    inputs = [
        as_float_vector(value, name)
        for value, name in zip(
            (score, time, event, age), ("score", "time", "event", "age"), strict=True
        )
    ]
    if len({len(value) for value in inputs}) != 1:
        raise ValueError("score, time, event, and age must have equal length")
    mask = complete_case_mask(*inputs)
    scores, times, events, ages = (value[mask] for value in inputs)
    transformed, diagnostics = robust_transform_with_diagnostics(scores, ages, config=config)
    design = quadratic_age_design(ages, config=config)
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
    if result["status"] == "ok":
        inference_status = "working_model_generated_covariate"
    elif diagnostics["degenerate_score"]:
        inference_status = "not_applicable"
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
