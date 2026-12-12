"""Fixed score transformations and exploratory sweeps of their parameters."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from hrgaming.configuration import MONOTONE_VARIANTS, CoxFitConfig, FixedAttacksConfig
from hrgaming.core.hr_metrics import (
    NONESTIMABLE,
    NORMAL_95_QUANTILE,
    NOT_ESTIMABLE,
    CoxResult,
    _fit_diagnostic_fields,
    c_index,
    complete_case_mask,
    design_diagnostics,
    standardized_hr,
)
from hrgaming.core.transforms import iter_log1p, logistic_saturate, power_root, rank_gauss
from hrgaming.frame_grid import FIXED_STATE_METHODS, ORIGINAL_CANDIDATE


class AgeBlendResult(CoxResult):
    """Cox result for the exact age-blend reparameterization."""

    blend_weight: float
    wald_z: float


class SweepHrFields(TypedDict):
    """Reported estimates shared by every exploratory sweep row."""

    HR: float
    p: float
    CI_low: float
    CI_high: float
    C: float


def _hr_row_fields(hr: CoxResult, concordance: float) -> SweepHrFields:
    """Map Cox estimates and concordance to the sweep table columns."""
    return {
        "HR": hr["hr"],
        "p": hr["p"],
        "CI_low": hr["ci_low"],
        "CI_high": hr["ci_high"],
        "C": concordance,
    }


def apply_monotone_variant(score: ArrayLike, variant: str) -> NDArray[np.float64]:
    """Apply one of the configured monotone score transformations."""
    if variant not in MONOTONE_VARIANTS:
        raise ValueError(f"unknown monotone variant: {variant}")
    if variant == "identity":
        return np.asarray(score, float)
    if variant.startswith("log1p_x"):
        return iter_log1p(score, int(variant.split("x", 1)[1]))
    if variant.startswith("power_root_"):
        return power_root(score, float(variant.rsplit("_", 1)[1]))
    if variant.startswith("logistic_x"):
        return logistic_saturate(score, int(variant.split("x", 1)[1]))
    if variant == "rank_gauss":
        return rank_gauss(score)
    raise AssertionError(f"declared monotone variant has no implementation: {variant}")


def _standardize(values: np.ndarray, name: str) -> NDArray[np.float64]:
    """Use the population SD of a finite vector."""
    sd = values.std(ddof=0)
    if sd == 0.0:
        raise ValueError(f"{name} has zero variance")
    if not np.isfinite(sd) or sd < 0.0:
        raise ValueError(f"{name} must have a positive finite population SD")
    return (values - values.mean()) / sd


def age_blend_score(
    score: ArrayLike,
    age: ArrayLike,
    weight: float,
) -> NDArray[np.float64]:
    """Blend score and age after standardizing each by its population SD."""
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("score must be a 1D finite array")
    if age.ndim != 1 or not np.isfinite(age).all():
        raise ValueError("age must be a 1D finite array")
    if score.shape != age.shape:
        raise ValueError("score and age must have matching shapes")
    zscore = _standardize(score, "score")
    zage = _standardize(age, "age")
    return (1.0 - weight) * zscore + weight * zage


AGE_BLEND_ESTIMATOR = "analytic_age_blend_reparameterization"
"""Estimator label of an age-blend HR computed algebraically instead of by a Cox fit."""


def _non_estimable_blend(status, error):
    """Return the fields that mark an age-blend estimate as not reportable."""
    return {
        "hr": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p": float("nan"),
        "beta": float("nan"),
        "se": float("nan"),
        "wald_z": float("nan"),
        "status": status,
        "fit_status": NONESTIMABLE,
        "cox_status": NONESTIMABLE,
        "error": error,
        "convergence": NOT_ESTIMABLE,
        "weak_identification": True,
    }


_REPARAMETERIZATION_RESIDUAL_TOLERANCE = 1e-8
"""Relative residual above which a submitted blend lies outside the span of the fitted model."""


def _blend_score_coefficient(blend, score, age, mask):
    """Solve z(blend) = a z(score) + b z(age) + c for a on the analysis cohort.

    The blend may have been constructed before excluding missing follow-up.
    Refitting this identity on the retained rows accounts for the change in SD.
    Return None if a column is constant or the identity fails numerically.
    """
    columns = []
    for values in (blend[mask], score[mask], age[mask]):
        sd = float(np.std(values, ddof=0))
        if not np.isfinite(sd) or sd <= 0.0:
            return None
        columns.append((values - values.mean()) / sd)
    standardized_blend, standardized_score, standardized_age = columns
    design = np.column_stack(
        [standardized_score, standardized_age, np.ones(len(standardized_blend))]
    )
    coefficients, *_ = np.linalg.lstsq(design, standardized_blend, rcond=None)
    residual = float(np.max(np.abs(design @ coefficients - standardized_blend)))
    if residual > _REPARAMETERIZATION_RESIDUAL_TOLERANCE * max(
        1.0, float(np.max(np.abs(standardized_blend)))
    ):
        return None
    coefficient = float(coefficients[0])
    if not np.isfinite(coefficient) or coefficient == 0.0:
        return None
    return coefficient


def age_blend_hr(
    score: ArrayLike,
    age: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    weight: float,
    *,
    cox_fit: CoxFitConfig,
) -> AgeBlendResult:
    """Derive the age-adjusted HR per SD of the blend from the original Cox fit.

    For X = (1 - w) z(score) + w z(age) and w < 1, fitting X alongside age
    preserves the original model's linear predictor. On the same cohort,
    both the coefficient and its standard error scale by SD(X) / (1 - w).
    The Wald statistic and P value stay fixed. At w = 1, X is age alone
    and the score coefficient is unidentifiable.

    This avoids a near-collinear Cox fit at high weights. Convergence refers
    to the original fit. The score SD and design diagnostics describe the blend.
    """
    weight = float(weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("age-blend weight must be a finite fraction in [0, 1]")
    blend = age_blend_score(score, age, weight)
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    mask = complete_case_mask(blend, time, event, age)
    frame = pd.DataFrame(
        {
            "score": blend[mask],
            "time": time[mask],
            "event": event[mask],
            "age": age[mask],
        }
    )
    blend_sd = float(frame["score"].std(ddof=0)) if len(frame) else float("nan")
    if len(frame):
        frame["score"] = (frame["score"] - frame["score"].mean()) / (
            blend_sd if blend_sd > 0.0 else 1.0
        )
        diagnostics = design_diagnostics(frame)
    else:
        diagnostics = None

    baseline = standardized_hr(score, time, event, age=age, cox_fit=cox_fit)
    result: AgeBlendResult = {
        **baseline,
        "hr_estimator": AGE_BLEND_ESTIMATOR,
        "blend_weight": weight,
        "score_sd": blend_sd,
        "wald_z": float("nan"),
    }
    if diagnostics is not None:
        result.update(_fit_diagnostic_fields(diagnostics))
    if weight == 1.0:
        result.update(
            _non_estimable_blend("not_identifiable", "age_blend_weight_one_is_exactly_age")
        )
        return result
    if baseline["status"] != "ok":
        return result
    if not np.isfinite(blend_sd) or blend_sd <= 0.0:
        result.update(_non_estimable_blend("constant_score", "age_blend_has_no_variation"))
        return result
    if not np.isfinite(baseline["se"]) or baseline["se"] <= 0.0:
        result.update(
            _non_estimable_blend("not_identifiable", "original_standard_error_is_not_positive")
        )
        return result
    coefficient = _blend_score_coefficient(blend, score, age, mask)
    if coefficient is None:
        result.update(
            _non_estimable_blend(
                "not_identifiable", "age_blend_is_not_an_identified_reparameterization"
            )
        )
        return result

    beta = float(baseline["beta"]) / coefficient
    se = float(baseline["se"]) / abs(coefficient)
    bounds = (beta - NORMAL_95_QUANTILE * se, beta + NORMAL_95_QUANTILE * se)
    with np.errstate(over="ignore", invalid="ignore"):
        hr, ci_low, ci_high = np.exp([beta, bounds[0], bounds[1]])
    result.update(
        {
            "beta": beta,
            "se": se,
            "wald_z": beta / se,
            "hr": float(hr),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
        }
    )
    if not np.all(np.isfinite([hr, ci_low, ci_high, beta, se])) or ci_low <= 0.0:
        # A finite log-hazard ratio can overflow when exponentiated.
        result.update(
            _non_estimable_blend(
                "nonfinite_estimate", "age_blend_hazard_ratio_exceeds_double_precision"
            )
        )
    return result


def apply_fixed_attacks(
    score: ArrayLike,
    age: ArrayLike,
    config: FixedAttacksConfig,
) -> dict[str, NDArray[np.float64]]:
    """Return the original score, the monotone transform and the age blend in that order."""
    return {
        "original": np.array(score, dtype=float, copy=True),
        "monotone": apply_monotone_variant(score, config.monotone_variant),
        "age_blend": age_blend_score(score, age, config.age_blend_weight),
    }


def fixed_attack_labels(fixed_attacks: FixedAttacksConfig) -> Mapping[str, str]:
    """Return the variant labels used in the fixed-attack table."""
    return MappingProxyType(
        {
            "monotone": fixed_attacks.monotone_variant,
            "age_blend": f"w={fixed_attacks.age_blend_weight}",
        }
    )


def fixed_score_states(fixed_attacks: FixedAttacksConfig) -> Mapping[str, tuple[str, str]]:
    """Map each fixed score state to its method and candidate label in reporting order."""
    labels = {"original": ORIGINAL_CANDIDATE, **fixed_attack_labels(fixed_attacks)}
    return MappingProxyType(
        {state: (method, labels[method]) for state, method in FIXED_STATE_METHODS.items()}
    )


def fixed_state_dose(method: str, candidate: str) -> tuple[str, float]:
    """Locate a fixed state on its sweep. The original score is monotone dose zero."""
    if method == "original" and candidate == ORIGINAL_CANDIDATE:
        return "monotone", 0.0
    if method == "monotone" and candidate.startswith("log1p_x"):
        iterations = candidate.removeprefix("log1p_x")
        if iterations.isdecimal():
            return method, float(int(iterations))
    if method == "age_blend" and candidate.startswith("w="):
        return method, float(candidate.removeprefix("w="))
    raise ValueError(f"fixed state {method}/{candidate} has no declared sweep dose")


def method_monotone(
    score: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    age: ArrayLike | None,
    *,
    cox_fit: CoxFitConfig,
    variants: tuple[str, ...],
) -> pd.DataFrame:
    """Fit every monotone variant in the order supplied."""
    rows = []
    for variant in variants:
        transformed = apply_monotone_variant(score, variant)
        hr = standardized_hr(transformed, time, event, age=age, cox_fit=cox_fit)
        rows.append({"variant": variant, **_hr_row_fields(hr, c_index(transformed, time, event))})
    return pd.DataFrame(rows)


def method_age_blend(
    score: ArrayLike,
    age: ArrayLike | None,
    time: ArrayLike,
    event: ArrayLike,
    *,
    cox_fit: CoxFitConfig,
    weights: tuple[float, ...],
) -> pd.DataFrame | None:
    """Fit each age blend numerically on the same complete cases.

    Return None without age or with fewer than 20 subjects or 5 events.
    """
    if age is None or np.all(~np.isfinite(age)):
        return None

    mask = complete_case_mask(score, time, event, age)
    score, age, time, event = (
        np.asarray(values, float)[mask] for values in (score, age, time, event)
    )
    if len(score) < 20 or event.sum() < 5:
        return None

    rows = []
    for w in weights:
        blend = age_blend_score(score, age, w)
        hr = standardized_hr(blend, time, event, age=age, cox_fit=cox_fit)
        rows.append(
            dict(
                w=w,
                **_hr_row_fields(hr, c_index(blend, time, event)),
                corr_age=np.corrcoef(blend, age)[0, 1],
            )
        )

    return pd.DataFrame(rows)
