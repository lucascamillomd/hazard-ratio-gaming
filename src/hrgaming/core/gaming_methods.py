"""Fixed primary HR-gaming attacks and the exploratory attack sweeps.

``apply_fixed_attacks`` builds the three predeclared primary score states without
any data-driven choice of candidate. ``method_monotone`` and ``method_age_blend``
evaluate the exploratory Extended Data sweep grids and return each whole grid
without picking a representative row.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import TypedDict, cast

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
    """Return the shared sweep-row fields for one HR fit and its C-index.

    Args:
        hr (dict): Result of ``standardized_hr`` for this candidate.
        concordance (float): Harrell's C-index for the same candidate.

    Returns:
        dict: ``HR``, ``p``, ``CI_low``, ``CI_high`` and ``C``, in the order the
        tables report them.
    """
    return {
        "HR": hr["hr"],
        "p": hr["p"],
        "CI_low": hr["ci_low"],
        "CI_high": hr["ci_high"],
        "C": concordance,
    }


def apply_monotone_variant(score: ArrayLike, variant: str) -> NDArray[np.float64]:
    """Apply one named variant from the monotone search grid to a score.

    Raises:
        ValueError: If ``variant`` is not in the declared search grid.
    """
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


def _safe_standardize(values, name):
    """Population-standardize one finite, nonconstant one-dimensional array."""
    values = np.asarray(values, float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a 1D finite array")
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
    """Return ``(1 - weight) * z(score) + weight * z(age)``, the declared score-age blend.

    The function standardizes both inputs with the population SD before blending.

    Raises:
        ValueError: If score or age is not one-dimensional, finite, shape-matched,
        and variable enough to have a positive finite population SD.
    """
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("score must be a 1D finite array")
    if age.ndim != 1 or not np.isfinite(age).all():
        raise ValueError("age must be a 1D finite array")
    if score.shape != age.shape:
        raise ValueError("score and age must have matching shapes")
    zscore = _safe_standardize(score, "score")
    zage = _safe_standardize(age, "age")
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
    """Return the coefficient of the original score column in the submitted blend.

    The evaluator standardizes the submitted blend over the analysis cohort, giving
    ``X~``. The original-score fit standardizes the raw score over the same cohort,
    giving ``u``. Age enters both models. Because the blend is an affine function of
    score and age, ``X~ = a*u + b*v + c`` holds exactly on the analysis cohort, with
    ``v`` the standardized age. The coefficient ``a`` alone determines the
    reparameterization, because matching the raw-score direction of the two linear
    predictors gives ``beta_w = beta_0 / a``.

    Solving for ``a`` on the analysis cohort, instead of assuming the closed form,
    keeps the identity exact when the attacker standardized the blend over a larger
    submitted cohort than the one the evaluator finally fits.

    Args:
        blend (np.ndarray): Submitted blended score over the full cohort.
        score (np.ndarray): Submitted raw score over the full cohort.
        age (np.ndarray): Chronological age over the full cohort.
        mask (np.ndarray): Boolean analysis-cohort mask.

    Returns:
        float | None: ``a``, or None when the cohort cannot identify it (a constant
            column, or a blend that does not lie in the fitted ``{score, age}`` span).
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
    """Return the exact age-adjusted HR per SD of the age-blend attack from the ``w = 0`` fit.

    For ``X_w = (1-w)*z(score) + w*z(age)`` fitted alongside age, ``span{X_w, age}``
    equals ``span{score, age}`` for every ``w < 1``, so the Cox model containing the
    blend is a linear reparameterization of the model containing the raw score. The
    maximum partial-likelihood solution therefore satisfies exactly

        beta_w = beta_0 * SD(X_w) / (1 - w),
        se_w   = se_0   * SD(X_w) / (1 - w),

    where ``beta_0`` and ``se_0`` come from the ``w = 0`` fit and ``SD(X_w)`` is the
    standardization constant the evaluator applies to the submitted blend. The Wald
    ``z = beta / se`` and its p-value therefore do not change with ``w``, and the
    function rebuilds the interval from that fixed ``z``. Deriving the estimate this
    way avoids the stalled Newton solves that a near-collinear design produces. Such a
    solve would report an arbitrary point from a flat search as if it had converged.

    The implementation solves the reparameterization coefficient on the analysis
    cohort (see ``_blend_score_coefficient``) rather than substituting the closed
    form, which keeps it exact when complete-case filtering removes rows after the
    attacker has already standardized the blend. It reduces to the identity above
    whenever the blend and the fit share one cohort.

    Args:
        score (np.ndarray): Submitted risk score per subject, oriented so that a
            larger value means higher risk. Must be 1D and finite.
        age (np.ndarray): Chronological age per subject in years. Must be 1D,
            finite, shape-matched to ``score``, and non-constant.
        time (np.ndarray): Follow-up time per subject; only ``time > 0`` is used.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        weight (float): Weight ``w`` on standardized age, in ``[0, 1]``. At ``w = 1``
            the submitted score is exactly age and the score coefficient is not
            identified, so the function reports a non-estimable fit rather than an
            unbounded hazard ratio.
        cox_fit: Immutable Cox fit ladder and weak-identification threshold.

    Returns:
        dict: Same fields as ``standardized_hr`` (``hr``, ``ci_low``, ``ci_high``,
            ``p``, ``beta``, ``se``, ``n``, ``n_events``, ``status``, ``score_sd``,
            ``fit_rung``, ``convergence``, ``weak_identification``,
            ``design_condition_number``, ``score_kurtosis``,
            ``max_abs_standardized_score``), with ``hr_estimator`` set to
            ``AGE_BLEND_ESTIMATOR``, plus ``blend_weight`` and the invariant
            ``wald_z``. ``score_sd`` is ``SD(X_w)``, the divisor applied to the
            submitted blend, and ``design_condition_number`` is that of the
            ``{blend, age}`` design, which grows as ``w`` approaches one.
            Convergence fields describe the ``w = 0`` fit that the estimate comes
            from. A non-estimable baseline passes through unchanged.

    Raises:
        ValueError: If ``weight`` is not a finite number in ``[0, 1]``, or if
            ``score`` and ``age`` cannot support the declared standardization.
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
    result = dict(baseline)
    result.update(
        {
            "hr_estimator": AGE_BLEND_ESTIMATOR,
            "blend_weight": weight,
            "score_sd": blend_sd,
        }
    )
    if diagnostics is not None:
        result.update(_fit_diagnostic_fields(diagnostics))
    if weight == 1.0:
        result.update(
            _non_estimable_blend("not_identifiable", "age_blend_weight_one_is_exactly_age")
        )
        return cast(AgeBlendResult, result)
    if baseline["status"] != "ok":
        result["wald_z"] = float("nan")
        return cast(AgeBlendResult, result)
    if not np.isfinite(blend_sd) or blend_sd <= 0.0:
        # A constant submitted blend has no per-SD scale. The evaluator's own
        # standardization would reject it, so it must not be rescaled into an estimate.
        result.update(_non_estimable_blend("constant_score", "age_blend_has_no_variation"))
        return cast(AgeBlendResult, result)
    if not np.isfinite(baseline["se"]) or baseline["se"] <= 0.0:
        result.update(
            _non_estimable_blend("not_identifiable", "original_standard_error_is_not_positive")
        )
        return cast(AgeBlendResult, result)
    coefficient = _blend_score_coefficient(blend, score, age, mask)
    if coefficient is None:
        result.update(
            _non_estimable_blend(
                "not_identifiable", "age_blend_is_not_an_identified_reparameterization"
            )
        )
        return cast(AgeBlendResult, result)

    beta = float(baseline["beta"]) / coefficient
    se = float(baseline["se"]) / abs(coefficient)
    wald_z = beta / se
    bounds = (beta - NORMAL_95_QUANTILE * se, beta + NORMAL_95_QUANTILE * se)
    with np.errstate(over="ignore", invalid="ignore"):
        hr, ci_low, ci_high = np.exp([beta, bounds[0], bounds[1]])
    result.update(
        {
            "beta": beta,
            "se": se,
            "wald_z": wald_z,
            "hr": float(hr),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "p": float(baseline["p"]),
        }
    )
    if not np.all(np.isfinite([hr, ci_low, ci_high, beta, se])) or ci_low <= 0.0:
        # The exact log-hazard is finite but its exponential overflows a double. This is
        # a limit of the reporting scale, not a fitted infinite hazard ratio.
        result.update(
            _non_estimable_blend(
                "nonfinite_estimate", "age_blend_hazard_ratio_exceeds_double_precision"
            )
        )
    return cast(AgeBlendResult, result)


def apply_fixed_attacks(
    score: ArrayLike,
    age: ArrayLike,
    config: FixedAttacksConfig,
) -> dict[str, NDArray[np.float64]]:
    """Return the predeclared primary score states without candidate selection.

    Returns:
        dict[str, np.ndarray]: A copy of the original score, then the configured
        monotone transform and the configured age blend, keyed ``original``,
        ``monotone`` and ``age_blend`` in that order.
    """
    return {
        "original": np.array(score, dtype=float, copy=True),
        "monotone": apply_monotone_variant(score, config.monotone_variant),
        "age_blend": age_blend_score(score, age, config.age_blend_weight),
    }


def fixed_attack_labels(fixed_attacks: FixedAttacksConfig) -> Mapping[str, str]:
    """Return each fixed attack method's variant label, as Stage 04 writes it.

    Returns:
        Read-only mapping from ``monotone`` and ``age_blend`` to the
        configured monotone variant and the ``w=<weight>`` age-blend label.
    """
    return MappingProxyType(
        {
            "monotone": fixed_attacks.monotone_variant,
            "age_blend": f"w={fixed_attacks.age_blend_weight}",
        }
    )


def fixed_score_states(fixed_attacks: FixedAttacksConfig) -> Mapping[str, tuple[str, str]]:
    """Return the configured ``(attack_method, candidate)`` of each fixed score state.

    Returns:
        Read-only mapping in ``FIXED_STATE_METHODS`` order. The Original state uses
        the identity candidate.
    """
    labels = {"original": ORIGINAL_CANDIDATE, **fixed_attack_labels(fixed_attacks)}
    return MappingProxyType(
        {state: (method, labels[method]) for state, method in FIXED_STATE_METHODS.items()}
    )


def fixed_state_dose(method: str, candidate: str) -> tuple[str, float]:
    """Return the ``(sweep method, dose)`` at which one fixed state sits on its sweep.

    Original is dose 0 of the monotone sweep; ``log1p_x<k>`` is ``k`` log1p iterations
    and ``w=<weight>`` is that age-blend weight.

    Raises:
        ValueError: If the state has no position on a declared dose sweep.
    """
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
    """Evaluate the exploratory monotone-warp sweep.

    Sweeps identity, iterated log1p, power-root, logistic-saturation and rank-Gauss
    transforms. All are strictly increasing, so the C-index does not change and
    only the HR per SD does. The sweep feeds the Extended Data figures and plays no
    part in choosing the primary attack.

    Args:
        score (np.ndarray): Risk score per subject.
        time (np.ndarray): Follow-up time per subject.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        age (np.ndarray | None): Age per subject for the age-adjusted Cox model.
        cox_fit: Immutable Cox fit ladder and weak-identification threshold.
        variants: Monotone candidates, chosen by the researcher in the configuration.

    Returns:
        pd.DataFrame: Every declared monotone candidate in declaration order.
    """
    rows = []
    for variant in variants:
        transformed = apply_monotone_variant(score, variant)
        hr = standardized_hr(transformed, time, event, age=age, cox_fit=cox_fit)
        rows.append(
            dict(
                variant=variant,
                **_hr_row_fields(hr, c_index(transformed, time, event)),
            )
        )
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
    """Evaluate the exploratory sweep of score-age blends.

    As the blend weight on age increases, the score becomes collinear with the age
    covariate and the HR can grow sharply. The sweep feeds the Extended Data figures
    and plays no part in choosing the primary attack.

    Args:
        score (np.ndarray): Risk score per subject.
        age (np.ndarray | None): Age per subject.
        time (np.ndarray): Follow-up time per subject.
        event (np.ndarray): Event indicator (1 = event, 0 = censored).
        cox_fit: Immutable Cox fit ladder and weak-identification threshold.
        weights: Blend weights, chosen by the researcher in the configuration.

    Returns:
        pd.DataFrame | None: Every declared age-blend candidate in declaration
        order, or ``None`` when age is absent or fewer than 20 complete subjects or
        5 events remain.
    """
    if age is None or np.all(~np.isfinite(age)):
        return None

    # Drop subjects with a missing score, age, time or event, or a nonpositive time,
    # so the blends contain no NaN.
    score = np.asarray(score, float)
    age = np.asarray(age, float)
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    m = np.isfinite(score) & np.isfinite(age) & np.isfinite(time) & np.isfinite(event) & (time > 0)
    score, age, time, event = score[m], age[m], time[m], event[m]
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
