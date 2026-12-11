"""Exact worked-example blend effects recovered from the frozen primary estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd

ANALYTIC_DISPLAY_MAX_WEIGHT = 0.999
"""Largest age-blend weight drawn in Main Figure 1j, whose HR exists only as a logarithm."""

ANALYTIC_COLUMNS = (
    "analytic_log_HR",
    "analytic_HR",
    "analytic_p",
    "analytic_blend_sd",
    "analytic_HR_status",
)


def add_analytic_doses(
    detail: pd.DataFrame, effects: pd.DataFrame, *, fixed_weight: float
) -> pd.DataFrame:
    """Append analytic age-blend effects and leave every direct-sweep column unchanged.

    The primary fixed-blend estimate gives SD(X_w) = log(HR_w) * (1 - w) / log(HR_original),
    and the score-age correlation follows from that SD. The calculation uses the frozen
    estimates and neither refits a model nor reconstructs the scores. The log HR is the
    authoritative column because the HR at w = 0.999 exceeds the float64 range.
    """
    fixed = effects.loc[
        effects.dataset.eq("NHANES_III")
        & effects.clock.eq("phenoage")
        & effects.method.eq("age_blend")
    ]
    if len(fixed) != 1 or not 0 < fixed_weight < 1:
        raise ValueError("analytic doses require one primary fixed-blend estimate")
    row = fixed.iloc[0]
    beta = float(np.log(row.original_HR))
    if beta == 0:
        raise ValueError("cannot recover blend moments from a zero score coefficient")
    fixed_sd = float(np.log(row.attacked_HR)) * (1 - fixed_weight) / beta
    rho = (fixed_sd**2 - (1 - fixed_weight) ** 2 - fixed_weight**2) / (
        2 * fixed_weight * (1 - fixed_weight)
    )
    if not np.isfinite(rho) or not -1 - 1e-10 <= rho <= 1 + 1e-10:
        raise ValueError("primary blend estimate implies invalid score-age correlation")
    rho = float(np.clip(rho, -1, 1))
    result = detail.copy(deep=True)
    weights = result.dose.to_numpy(float)
    blend = result.method.eq("age_blend").to_numpy()
    if np.any((weights[blend] < 0) | (weights[blend] >= 1)):
        raise ValueError("analytic blend weights must be in [0, 1)")
    sd = np.sqrt(
        (1 - weights[blend]) ** 2
        + weights[blend] ** 2
        + 2 * weights[blend] * (1 - weights[blend]) * rho
    )
    log_hr = np.log(result.HR.to_numpy(float))
    log_hr[blend] = beta * sd / (1 - weights[blend])
    result["analytic_log_HR"] = log_hr
    representable = log_hr <= np.log(np.finfo(float).max)
    result["analytic_HR"] = np.exp(np.where(representable, log_hr, np.nan))
    result["analytic_p"] = result.p.to_numpy(float)
    result.loc[blend, "analytic_p"] = float(row.original_p)
    result["analytic_blend_sd"] = np.nan
    result.loc[blend, "analytic_blend_sd"] = sd
    result["analytic_HR_status"] = np.where(representable, "ok", "log_only_overflow")
    return result
