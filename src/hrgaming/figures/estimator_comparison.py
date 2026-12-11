"""Per-frame fixed-attack HR ratios under the standard, residualized and Robust HRs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import declared_frame_keys, repository_frame_keys
from hrgaming.external_frames import declared_external_deliveries

ESTIMATORS = ("standard", "residualized", "robust")
ATTACKS = ("monotone", "age_blend")
COMPARISON_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "estimator",
    "hr_unit",
    "age_covariates",
    "original_hr",
    "original_ci_low",
    "original_ci_high",
    "attacked_hr",
    "attacked_ci_low",
    "attacked_ci_high",
    "hr_ratio",
    "original_fit_status",
    "attacked_fit_status",
    "original_fit_algorithm",
    "attacked_fit_algorithm",
    "status",
)
_SPECS = (
    ("standard", "standard", "per score-state population SD", "linear age"),
    ("residualized", "residualized", "per residual-score population SD", "linear age"),
    ("robust", "robust", "per fixed Z unit", "quadratic age"),
)


def comparison_frame_keys() -> tuple[tuple[str, str], ...]:
    """Return the frames that have all three estimators, in declared frame order.

    The residualized HR needs the participant-level scores, so it exists for every
    in-repository frame but for an external frame only when its delivery includes the
    age-residualized fits (``age_residualization`` in ``config/external_frames.yaml``).
    """
    delivered = {
        (dataset.dataset, clock)
        for delivery in declared_external_deliveries()
        if delivery.tables["age_residualization"] is not None
        for dataset in delivery.datasets
        for clock in dataset.clocks
    }
    covered = set(repository_frame_keys()) | delivered
    return tuple(key for key in declared_frame_keys() if key in covered)


def expected_row_count() -> int:
    """Return the expected row count, the product of comparison frames, attacks and estimators."""
    return len(comparison_frame_keys()) * len(ATTACKS) * len(ESTIMATORS)


def build_estimator_comparison(
    age_source: pd.DataFrame, robust_source: pd.DataFrame, standard_source: pd.DataFrame
) -> pd.DataFrame:
    """Join the published standard, residualized and robust fits by fixed state."""
    keys = [
        "dataset",
        "modality",
        "clock",
        "endpoint",
        "n",
        "n_events",
        "score_state",
        "attack_method",
        "candidate",
    ]
    if any(frame.duplicated(keys).any() for frame in (age_source, robust_source, standard_source)):
        raise ValueError("comparison inputs contain duplicate frame/state keys")
    covered = set(comparison_frame_keys())
    if set(age_source[["dataset", "clock"]].itertuples(index=False, name=None)) != covered:
        raise ValueError("residualized fit coverage differs from the comparison frames")

    def compared(frame: pd.DataFrame) -> pd.DataFrame:
        keys_of = frame[["dataset", "clock"]].itertuples(index=False, name=None)
        return frame.loc[[key in covered for key in keys_of]]

    robust_source, standard_source = compared(robust_source), compared(standard_source)
    joined = age_source.merge(
        robust_source, on=keys, how="outer", validate="one_to_one", indicator=True
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("comparison inputs have different frame/state coverage")
    standard = standard_source.rename(
        columns={
            "hr": "standard_hr",
            "ci_low": "standard_ci_low",
            "ci_high": "standard_ci_high",
            "fit_status": "standard_fit_status",
            "hr_estimator": "standard_fit_algorithm",
        }
    )
    joined = joined.drop(columns="_merge").merge(
        standard[
            [
                *keys,
                "standard_hr",
                "standard_ci_low",
                "standard_ci_high",
                "standard_fit_status",
                "standard_fit_algorithm",
            ]
        ],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("standard fits have different frame/state coverage")
    expected = {
        (dataset, clock, state)
        for dataset, clock in comparison_frame_keys()
        for state in ("original", *ATTACKS)
    }
    observed = set(joined[["dataset", "clock", "score_state"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError("comparison inputs do not cover all declared fixed-state frames")
    rows: list[dict[str, object]] = []
    frame_keys = ["dataset", "clock"]
    for _, group in joined.groupby(frame_keys, sort=False):
        original = group.loc[group.score_state.eq("original")].iloc[0]
        for state in ATTACKS:
            attacked = group.loc[group.score_state.eq(state)].iloc[0]
            for estimator, prefix, unit, age_covariates in _SPECS:
                original_hr = float(original[f"{prefix}_hr"])
                attacked_hr = float(attacked[f"{prefix}_hr"])
                original_status = str(original[f"{prefix}_fit_status"])
                attacked_status = str(attacked[f"{prefix}_fit_status"])
                available = (
                    original_status in {"ok", "weakly_identified"}
                    and attacked_status in {"ok", "weakly_identified"}
                    and np.isfinite(original_hr)
                    and np.isfinite(attacked_hr)
                    and original_hr > 0
                    and attacked_hr > 0
                )
                ratio = attacked_hr / original_hr if available else float("nan")
                if estimator == "robust":
                    recorded = float(attacked["robust_hr_ratio"])
                    if available and not np.isclose(ratio, recorded, rtol=1e-12, atol=0):
                        raise ValueError("primary comparison ratio differs from current validation")
                    ratio = recorded if available else float("nan")
                rows.append(
                    {
                        **{key: attacked[key] for key in keys if key != "score_state"},
                        "score_state": state,
                        "estimator": estimator,
                        "hr_unit": unit,
                        "age_covariates": age_covariates,
                        "original_hr": original_hr,
                        "original_ci_low": float(original[f"{prefix}_ci_low"]),
                        "original_ci_high": float(original[f"{prefix}_ci_high"]),
                        "attacked_hr": attacked_hr,
                        "attacked_ci_low": float(attacked[f"{prefix}_ci_low"]),
                        "attacked_ci_high": float(attacked[f"{prefix}_ci_high"]),
                        "hr_ratio": ratio,
                        "original_fit_status": original_status,
                        "attacked_fit_status": attacked_status,
                        "original_fit_algorithm": str(original["standard_fit_algorithm"])
                        if estimator == "standard"
                        else "linear_age_OLS_then_Cox"
                        if estimator == "residualized"
                        else "conditional_percentile_quadratic_age_Cox",
                        "attacked_fit_algorithm": str(attacked["standard_fit_algorithm"])
                        if estimator == "standard"
                        else "linear_age_OLS_then_Cox"
                        if estimator == "residualized"
                        else "conditional_percentile_quadratic_age_Cox",
                        "status": (
                            "weakly_identified"
                            if available
                            and "weakly_identified" in (original_status, attacked_status)
                            else "ok"
                            if available
                            else "unavailable"
                        ),
                    }
                )
    result = pd.DataFrame(rows, columns=pd.Index(COMPARISON_COLUMNS))
    if (
        len(result) != expected_row_count()
        or result.duplicated(["dataset", "clock", "score_state", "estimator"]).any()
    ):
        raise ValueError(
            "comparison must contain the declared frames by two attacks by three estimators"
        )
    return result
