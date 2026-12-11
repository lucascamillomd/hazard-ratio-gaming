"""Strict validation for the long fixed-state ED7 interval source.

These checks run whenever a panel is rendered, independently of ``make verify``, which
compares reproduced outputs and would reproduce a deterministic error unchanged.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.core.hr_metrics import WEAKLY_IDENTIFIED, reportable_finite_estimate_mask
from hrgaming.frame_grid import table_fixed_states

ED7_INTERVAL_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "method",
    "candidate",
    "HR",
    "CI_low",
    "CI_high",
    "p",
    "fit_status",
    "fit_error",
)
ED7_STATE_ORDER = ("original", "monotone", "age_blend")
ED7_FIT_STATUSES = (
    "ok",
    WEAKLY_IDENTIFIED,
    "invalid_analysis_frame",
    "not_identifiable",
    "constant_score",
    "fit_failed",
    "nonfinite_estimate",
    "invalid_result",
)
_STRINGS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "score_state",
    "method",
    "candidate",
    "fit_status",
)
_ESTIMATES = ("HR", "CI_low", "CI_high", "p")


def _integer(series: pd.Series, name: str) -> pd.Series:
    values = []
    for value in series:
        # bool is a Real and would pass as 0 or 1, so reject it explicitly.
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must contain integer values")
        number = float(value)
        if not np.isfinite(number) or number != np.floor(number):
            raise ValueError(f"{name} must contain integer values")
        values.append(int(number))
    return pd.Series(values, index=series.index, dtype=np.int64)


def _numeric(series: pd.Series, name: str) -> pd.Series:
    values = []
    for value in series:
        if pd.isna(value):
            values.append(np.nan)
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must contain numeric values or missing values")
        else:
            values.append(float(value))
    return pd.Series(values, index=series.index, dtype=float)


def _check_schema(intervals: pd.DataFrame) -> None:
    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a pandas DataFrame")
    if tuple(intervals.columns) != ED7_INTERVAL_COLUMNS:
        raise ValueError("interval source columns must match the exact schema")


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if any(
        not frame[c].map(lambda x: isinstance(x, str) and bool(x.strip())).all() for c in _STRINGS
    ):
        raise ValueError("interval categorical fields must contain nonempty strings")
    if not frame["fit_status"].isin(ED7_FIT_STATUSES).all():
        raise ValueError("interval fit status is unknown")
    # This catches a row relabelled into the wrong experimental arm, and a producer that
    # adds a best-of-k selection step.
    table_fixed_states(
        frame,
        method_column="method",
        message="interval rows must use the exact fixed state candidates",
    )
    # Recompute modality and endpoint from the declaration. This catches a mislabelled
    # cohort, which would pool incomparable endpoints.
    modalities, endpoints = declared_frame_modalities(), declared_dataset_endpoints()
    expected_modalities = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(frame["dataset"], frame["clock"], strict=True)
    ]
    if not frame["modality"].eq(expected_modalities).all():
        raise ValueError("interval dataset modality is invalid")
    if not frame["endpoint"].eq(frame["dataset"].map(endpoints)).all():
        raise ValueError("interval dataset endpoint is invalid")

    frame["n"] = _integer(frame["n"], "n")
    frame["n_events"] = _integer(frame["n_events"], "n_events")
    # Events are a subset of a nonempty sample. This catches a join that multiplied rows.
    if (
        (frame["n"] <= 0).any()
        or (frame["n_events"] < 0).any()
        or (frame["n_events"] > frame["n"]).any()
    ):
        raise ValueError("interval counts are invalid")
    for column in _ESTIMATES:
        frame[column] = _numeric(frame[column], column)
    # The coherence check in _check_fit_rows tests `.eq("")`, which is False for a
    # non-string. Without this check, a non-ok row carrying a numeric "reason" would pass
    # with no valid failure reason.
    errors = frame["fit_error"].fillna("").map(lambda x: x.strip() if isinstance(x, str) else x)
    if not errors.map(lambda x: isinstance(x, str)).all():
        raise ValueError("fit_error must contain strings or missing values")
    frame["fit_error"] = errors
    return frame


def _check_fit_rows(frame: pd.DataFrame) -> None:
    ok = reportable_finite_estimate_mask(frame["fit_status"])
    estimates = list(_ESTIMATES)
    # This catches a stale estimate left on a row whose fit failed, which would plot as real.
    if frame.loc[ok, estimates].isna().any(axis=None) or frame.loc[~ok, estimates].notna().any(
        axis=None
    ):
        raise ValueError("non-ok interval estimates must be missing and ok estimates finite")
    # This catches a producer that swallowed an exception and emitted a fit anyway.
    if frame.loc[ok, "fit_error"].ne("").any() or frame.loc[~ok, "fit_error"].eq("").any():
        raise ValueError("interval status/error coherence is invalid")


def _check_interval_geometry(frame: pd.DataFrame) -> None:
    ok = reportable_finite_estimate_mask(frame["fit_status"])
    if not np.isfinite(frame.loc[ok, list(_ESTIMATES)].to_numpy(float)).all():
        raise ValueError("ok interval estimates must be finite")
    # A Cox HR and its bounds are exponentiated log-hazards, so they are strictly
    # positive, and the interval must bracket the point estimate. This catches transposed
    # bounds and an interval left on the log scale.
    if (frame.loc[ok, ["HR", "CI_low", "CI_high"]] <= 0).any(axis=None):
        raise ValueError("ok HR and interval estimates must be positive")
    if not (
        frame.loc[ok, "CI_low"].le(frame.loc[ok, "HR"])
        & frame.loc[ok, "HR"].le(frame.loc[ok, "CI_high"])
    ).all():
        raise ValueError("confidence intervals must contain HR")
    # This catches a chi-square statistic in the p column, which would read as significance.
    if not frame.loc[ok, "p"].between(0, 1).all():
        raise ValueError("p must be between 0 and 1")


def _check_coverage(frame: pd.DataFrame) -> None:
    # Coverage is checked against declared_frame_keys(), not a hardcoded total. Full
    # coverage implies the row count (declared frames times three states), so an
    # expanded declaration passes instead of failing.
    keys = declared_frame_keys()
    actual = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    if set(actual) != set(keys):
        raise ValueError("interval source must contain every canonical frame")
    for _, rows in frame.groupby(["dataset", "clock"], sort=False):
        # Check both count and identity, so a duplicated state cannot mask a missing one.
        if len(rows) != 3 or set(rows["score_state"]) != set(ED7_STATE_ORDER):
            raise ValueError("every frame must contain the exact three states")
        # Within one cohort and clock, n and endpoint cannot vary. This catches a bad merge key.
        if any(
            rows[c].nunique(dropna=False) != 1 for c in ("modality", "endpoint", "n", "n_events")
        ):
            raise ValueError("frame metadata must be consistent")
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        expected = {clock for cohort, clock in keys if cohort == dataset}
        tcga = frame.loc[frame["dataset"].eq(dataset)]
        if set(tcga["clock"]) != expected or any(
            tcga[field].nunique(dropna=False) != 1 for field in ("n", "n_events")
        ):
            raise ValueError(f"{dataset} clocks must share one exact sample/event mask")


def _order_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    key_order = {key: i for i, key in enumerate(declared_frame_keys())}
    actual = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    state_order = {state: i for i, state in enumerate(ED7_STATE_ORDER)}
    return (
        frame.assign(
            _f=[key_order[k] for k in actual],
            _s=frame["score_state"].map(state_order),
        )
        .sort_values(["_f", "_s"], kind="mergesort")
        .drop(columns=["_f", "_s"])
        .reset_index(drop=True)
    )


def validate_interval_source(intervals: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, deterministically ordered copy of the fixed-state interval rows.

    Returns:
        The validated table, with one row per declared frame and score state.

    Raises:
        ValueError: If any schema, invariant, or coverage contract is violated.
    """
    _check_schema(intervals)
    frame = _normalize(intervals.copy(deep=True))
    _check_fit_rows(frame)
    _check_interval_geometry(frame)
    _check_coverage(frame)
    return _order_intervals(frame).loc[:, ED7_INTERVAL_COLUMNS]


def validate_interval_panel_rows(intervals: pd.DataFrame) -> pd.DataFrame:
    """Validate the scientific row contract for one projected cohort panel."""
    _check_schema(intervals)
    frame = _normalize(intervals.copy(deep=True))
    _check_fit_rows(frame)
    _check_interval_geometry(frame)
    for _, rows in frame.groupby(["dataset", "clock"], sort=False):
        if any(
            rows[column].nunique(dropna=False) != 1
            for column in ("modality", "endpoint", "n", "n_events")
        ):
            raise ValueError("interval panel frame metadata must be consistent")
    return frame.loc[:, ED7_INTERVAL_COLUMNS]


__all__ = [
    "ED7_FIT_STATUSES",
    "ED7_INTERVAL_COLUMNS",
    "ED7_STATE_ORDER",
    "validate_interval_panel_rows",
    "validate_interval_source",
]
