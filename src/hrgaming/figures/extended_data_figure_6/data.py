"""Strict validation for the residualized-estimator source of Extended Data Figure 6."""

from __future__ import annotations

from typing import get_args

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.core.hr_metrics import REPORTABLE_FINITE_FIT_STATUSES, CoxFitStatus
from hrgaming.figures.common.validation import (
    finite_real_series,
    integer_series,
)
from hrgaming.figures.estimator_comparison import comparison_frame_keys
from hrgaming.figures.extended_data_figure_6.source_builder import (
    AGE_RESIDUALIZATION_COLUMNS,
    canonical_frame_state_order,
)
from hrgaming.frame_grid import table_fixed_states

ED6_STATE_ORDER = ("original", "monotone", "age_blend")
ED6_FIT_STATUSES = get_args(CoxFitStatus)
_ESTIMATE_PREFIXES = ("residualized",)
_AGE_ORTHOGONALITY_TOLERANCE = 1e-10
_AGE_BLEND_RATIO_TOLERANCE = 1e-10


def _check_tcga_shared_counts(frame: pd.DataFrame) -> None:
    """Require each TCGA cohort's declared clocks to share its patient/event mask."""
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        expected = {clock for cohort, clock in declared_frame_keys() if cohort == dataset}
        tcga = frame.loc[frame["dataset"].eq(dataset)]
        if set(tcga["clock"]) != expected or any(
            tcga[column].nunique(dropna=False) != 1 for column in ("n", "n_events")
        ):
            raise ValueError(f"{dataset} frames must share one patient and event count")


def _validate_fit(frame: pd.DataFrame, prefix: str) -> None:
    status = frame[f"{prefix}_fit_status"]
    error = frame[f"{prefix}_fit_error"]
    estimates = [f"{prefix}_hr", f"{prefix}_ci_low", f"{prefix}_ci_high", f"{prefix}_p"]
    ok = status.isin(REPORTABLE_FINITE_FIT_STATUSES)
    if not status.isin(ED6_FIT_STATUSES).all():
        raise ValueError(f"{prefix} fit status is invalid")
    if not error.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"{prefix} fit errors must be strings")
    if not error.loc[ok].eq("").all() or not error.loc[~ok].str.strip().ne("").all():
        raise ValueError(f"{prefix} fit status and error fields are inconsistent")
    if frame.loc[ok, estimates].isna().any(axis=None):
        raise ValueError(f"successful {prefix} fits require complete estimates")
    if frame.loc[~ok, estimates].notna().any(axis=None):
        raise ValueError(f"non-ok {prefix} fits must have missing estimates")
    successful = frame.loc[ok]
    if (
        (successful[[f"{prefix}_hr", f"{prefix}_ci_low", f"{prefix}_ci_high"]] <= 0).any(axis=None)
        or not successful[f"{prefix}_ci_low"].le(successful[f"{prefix}_hr"]).all()
        or not successful[f"{prefix}_hr"].le(successful[f"{prefix}_ci_high"]).all()
        or not successful[f"{prefix}_p"].between(0, 1, inclusive="both").all()
    ):
        raise ValueError(f"successful {prefix} estimates are incoherent")


def _check_declared_frame_metadata(frame: pd.DataFrame) -> None:
    """Require modality and endpoint to match the canonical frame declaration."""
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    expected_modalities = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(frame["dataset"], frame["clock"], strict=True)
    ]
    if not frame["modality"].eq(expected_modalities).all():
        raise ValueError("dataset modality must match its declaration")
    if not frame["endpoint"].eq(frame["dataset"].map(endpoints)).all():
        raise ValueError("dataset endpoint must match its declaration")


def _check_frame_state_coverage(frame: pd.DataFrame, message: str) -> None:
    """Require each declared frame and fixed attack state exactly once."""
    keys = ["dataset", "clock", "score_state"]
    expected = {
        (dataset, clock, state)
        for dataset, clock in comparison_frame_keys()
        for state in ED6_STATE_ORDER
    }
    actual = set(frame[keys].itertuples(index=False, name=None))
    if frame.duplicated(keys).any() or actual != expected:
        raise ValueError(message)


def _check_state_coupling(frame: pd.DataFrame, message: str) -> None:
    """Bind each fixed state to its declared attack method and candidate."""
    if not frame["score_state"].isin(ED6_STATE_ORDER).all():
        raise ValueError(message)
    table_fixed_states(frame, method_column="attack_method", message=message)


def validate_age_residualization_source(source: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy after enforcing the complete ED6 contract."""
    if not isinstance(source, pd.DataFrame):
        raise ValueError("age-residualization source must be a DataFrame")
    if tuple(source.columns) != AGE_RESIDUALIZATION_COLUMNS:
        raise ValueError("age-residualization source columns must match the exact schema")
    frame = source.copy(deep=True)
    string_fields = (
        "dataset",
        "modality",
        "clock",
        "endpoint",
        "score_state",
        "attack_method",
        "candidate",
        "residualized_fit_status",
    )
    if any(
        frame[field].isna().any()
        or not frame[field].map(lambda value: isinstance(value, str)).all()
        for field in string_fields
    ):
        raise ValueError("age-residualization categorical fields must be nonmissing strings")
    _check_state_coupling(frame, "score-state, attack-method, and candidate coupling is invalid")

    frame["n"] = integer_series(frame["n"], "n", positive=True)
    frame["n_events"] = integer_series(frame["n_events"], "n_events")
    if (frame["n_events"] > frame["n"]).any():
        raise ValueError("n_events must not exceed n")
    numeric = [
        *(
            f"{prefix}_{field}"
            for prefix in _ESTIMATE_PREFIXES
            for field in ("hr", "ci_low", "ci_high", "p")
        ),
        "residualized_hr_ratio",
    ]
    for field in numeric:
        frame[field] = finite_real_series(frame[field], field, missing=True)
    frame["residual_sd"] = finite_real_series(frame["residual_sd"], "residual_sd")
    frame["residual_age_correlation"] = finite_real_series(
        frame["residual_age_correlation"], "residual_age_correlation"
    )
    if (frame["residual_sd"] <= 0).any():
        raise ValueError("residual SD must be positive")
    if (frame["residual_age_correlation"].abs() > _AGE_ORTHOGONALITY_TOLERANCE).any():
        raise ValueError("post-attack residuals must be orthogonal to age")

    _check_declared_frame_metadata(frame)
    _check_frame_state_coverage(
        frame, "age-residualization source must contain every declared frame/state once"
    )
    _check_tcga_shared_counts(frame)

    for prefix in _ESTIMATE_PREFIXES:
        _validate_fit(frame, prefix)
    original = frame.loc[
        frame["score_state"].eq("original"),
        ["dataset", "clock", "residualized_hr", "residualized_fit_status"],
    ].rename(
        columns={
            "residualized_hr": "_original_hr",
            "residualized_fit_status": "_original_status",
        }
    )
    merged = frame.merge(original, on=["dataset", "clock"], how="left", validate="many_to_one")
    ratio_ok = merged["residualized_fit_status"].isin(REPORTABLE_FINITE_FIT_STATUSES) & merged[
        "_original_status"
    ].isin(REPORTABLE_FINITE_FIT_STATUSES)
    expected_ratio = merged["residualized_hr"] / merged["_original_hr"]
    if (
        merged.loc[ratio_ok, "residualized_hr_ratio"].isna().any()
        or merged.loc[~ratio_ok, "residualized_hr_ratio"].notna().any()
        or not np.allclose(
            merged.loc[ratio_ok, "residualized_hr_ratio"],
            expected_ratio.loc[ratio_ok],
            rtol=0,
            atol=1e-12,
        )
    ):
        raise ValueError("residualized HR ratios must match the same-frame original")
    age_blend = merged["score_state"].eq("age_blend") & ratio_ok
    if not age_blend.any() or not np.allclose(
        merged.loc[age_blend, "residualized_hr_ratio"],
        1.0,
        rtol=0,
        atol=_AGE_BLEND_RATIO_TOLERANCE,
    ):
        raise ValueError("post-attack residualization must neutralize the fixed age blend")
    return canonical_frame_state_order(frame)


__all__ = ["AGE_RESIDUALIZATION_COLUMNS", "validate_age_residualization_source"]
