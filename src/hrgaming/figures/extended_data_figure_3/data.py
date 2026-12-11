"""Validate the signed Royston-Sauerbrei R2_D figure data.

The validator recomputes each dose summary from the estimable detail rows at that dose.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import declared_frame_keys, declared_frame_modalities
from hrgaming.configuration import QuartilesConfig, SweepsConfig
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.core.r2d import R2D_FIT_STATUSES
from hrgaming.figures.common.encodings import MODALITY_ORDER
from hrgaming.figures.common.validation import (
    exact_columns,
    finite_real_series,
    integer_series,
    string_columns,
)
from hrgaming.frame_grid import FIXED_ATTACK_METHODS

R2D_DOSE_DETAIL_FILENAME = "extended_data_figure_3_dose_detail.csv"
R2D_DOSE_SUMMARY_FILENAME = "extended_data_figure_3_dose_summary.csv"
R2D_EFFECTS_FILENAME = "extended_data_figure_3_effects.csv"
R2D_DOSE_DETAIL_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "method",
    "dose",
    "dose_label",
    "signed_R2_D",
    "null_floor",
    "fit_status",
)
R2D_DOSE_SUMMARY_COLUMNS = (
    "modality",
    "method",
    "dose",
    "R2D_median",
    "R2D_q25",
    "R2D_q75",
    "n_frames",
    "n_not_estimable",
    "null_floor_median",
)
# ``fit_status`` is the Main Figure 2 HR attack status, copied unchanged so that the HR
# ratio is masked exactly as Main Figure 2 masks it. The two R2_D fits keep their own
# statuses.
R2D_EFFECT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "n",
    "n_events",
    "method",
    "candidate",
    "original_signed_R2_D",
    "attacked_signed_R2_D",
    "delta_signed_r2d",
    "null_floor",
    "original_r2d_status",
    "attacked_r2d_status",
    "fit_status",
    "log10_hr_ratio",
)
_LABELS = {"monotone": "log1p iterations", "age_blend": "age-blend weight w"}
# The check repeats NumPy's interpolation on the same rows, so only float rounding
# separates the two.
_TOLERANCE = 1e-12


def _doses(sweeps: SweepsConfig) -> dict[str, tuple[float, ...]]:
    return {
        "monotone": tuple(map(float, sweeps.log1p_doses)),
        "age_blend": tuple(map(float, sweeps.age_blend_doses)),
    }


def require_coherent_r2d(values: pd.Series, statuses: pd.Series, *, label: str) -> None:
    """Require missing values exactly on ``not_estimable`` rows and zero on constant scores.

    Args:
        values: Signed R2_D values, NaN where the fit was not estimable.
        statuses: The matching R2_D fit statuses.
        label: Table name used in the raised message.

    Raises:
        ValueError: If a status is unknown, a non-estimable row carries a value, an
            estimable row lacks one, a constant score is nonzero, or |value| > 1.
    """
    if not statuses.isin(R2D_FIT_STATUSES).all():
        raise ValueError(f"{label} contains an unknown R2_D fit status")
    missing = values.isna()
    not_estimable = statuses.eq("not_estimable")
    if (missing != not_estimable).any():
        raise ValueError(f"{label} signed_R2_D must be missing exactly on not_estimable rows")
    if values[statuses.eq("constant_score")].ne(0.0).any():
        raise ValueError(f"{label} constant_score rows must report signed_R2_D = 0")
    if values[~missing].abs().gt(1.0).any():
        raise ValueError(f"{label} signed_R2_D must lie in [-1, 1]")


def _require_declared_modalities(frame: pd.DataFrame, label: str) -> None:
    modalities = declared_frame_modalities()
    expected = [
        modalities.get((dataset, clock))
        for dataset, clock in zip(frame["dataset"], frame["clock"], strict=True)
    ]
    if not frame["modality"].eq(pd.Series(expected, index=frame.index)).all():
        raise ValueError(f"{label} modality must match each declared frame")


def _require_null_floor(values: pd.Series, label: str) -> pd.Series:
    floors = finite_real_series(values, f"{label}.null_floor")
    if not ((floors > 0.0) & (floors <= 1.0)).all():
        raise ValueError(f"{label}.null_floor must lie in (0, 1]")
    return floors


def _validate_dose_detail(dose_detail: pd.DataFrame, sweeps: SweepsConfig) -> pd.DataFrame:
    exact_columns(dose_detail, R2D_DOSE_DETAIL_COLUMNS, role="R2_D dose detail")
    detail = dose_detail.copy(deep=True)
    label = "R2_D dose detail"
    string_columns(
        detail, ("dataset", "modality", "clock", "method", "dose_label", "fit_status"), role=label
    )
    detail["dose"] = finite_real_series(detail["dose"], f"{label}.dose")
    detail["signed_R2_D"] = finite_real_series(
        detail["signed_R2_D"], f"{label}.signed_R2_D", missing=True
    )
    detail["null_floor"] = _require_null_floor(detail["null_floor"], label)
    require_coherent_r2d(detail["signed_R2_D"], detail["fit_status"], label=label)
    _require_declared_modalities(detail, label)
    # The null floor depends only on the frame's events, so it cannot vary with dose.
    if detail.groupby(["dataset", "clock"])["null_floor"].nunique().gt(1).any():
        raise ValueError(f"{label} null_floor must be constant within each frame")
    frame_keys = set(declared_frame_keys())
    if set(detail["method"]) != set(_LABELS):
        raise ValueError(f"{label} must contain exactly the two sweep methods")
    for method, doses in _doses(sweeps).items():
        rows = detail.loc[detail["method"].eq(method)]
        if set(rows["dose_label"]) != {_LABELS[method]}:
            raise ValueError(f"{label} dose_label is invalid for {method}")
        actual = list(zip(rows["dataset"], rows["clock"], rows["dose"], strict=True))
        expected = {(dataset, clock, dose) for dataset, clock in frame_keys for dose in doses}
        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError(f"{label} must contain every frame/dose exactly once")
    return detail


def _summary_group(detail: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    return detail.loc[
        detail["modality"].eq(row["modality"])
        & detail["method"].eq(row["method"])
        & detail["dose"].eq(row["dose"])
    ]


def summarize_signed_r2d(
    values: np.ndarray, quartiles: QuartilesConfig
) -> tuple[float, float, float]:
    """Return the NaN-excluding configured quartiles, or NaNs when nothing is estimable.

    Args:
        values: Signed R2_D values, NaN where the fit was not estimable.
        quartiles: Configured summary probabilities, the triple Extended Data 2 reports.

    Returns:
        The (q25, median, q75) columns, at the configured probabilities.
    """
    finite = np.asarray(values, dtype=float)
    if not np.isfinite(finite).any():
        return (np.nan, np.nan, np.nan)
    low, middle, high = np.nanquantile(finite, quartiles.probabilities)
    return float(low), float(middle), float(high)


def _validate_dose_summary(
    dose_summary: pd.DataFrame,
    detail: pd.DataFrame,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
) -> pd.DataFrame:
    exact_columns(dose_summary, R2D_DOSE_SUMMARY_COLUMNS, role="R2_D dose summary")
    summary = dose_summary.copy(deep=True)
    label = "R2_D dose summary"
    string_columns(summary, ("modality", "method"), role=label)
    summary["dose"] = finite_real_series(summary["dose"], f"{label}.dose")
    for column in ("R2D_median", "R2D_q25", "R2D_q75"):
        summary[column] = finite_real_series(summary[column], f"{label}.{column}", missing=True)
    for column in ("n_frames", "n_not_estimable"):
        summary[column] = integer_series(summary[column], f"{label}.{column}")
    summary["null_floor_median"] = finite_real_series(
        summary["null_floor_median"], f"{label}.null_floor_median"
    )
    expected = {
        (modality, method, dose)
        for modality in MODALITY_ORDER
        for method, doses in _doses(sweeps).items()
        for dose in doses
    }
    keys = list(zip(summary["modality"], summary["method"], summary["dose"], strict=True))
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError(f"{label} coverage is invalid")
    modality_counts = Counter(declared_frame_modalities().values())
    for row in summary.to_dict("records"):
        group = _summary_group(detail, row)
        values = group["signed_R2_D"].to_numpy(float)
        if (row["n_frames"], row["n_not_estimable"]) != (
            len(group),
            int(np.count_nonzero(np.isnan(values))),
        ) or row["n_frames"] != modality_counts[row["modality"]]:
            raise ValueError(f"{label} counts do not match the detail")
        actual = np.asarray([row["R2D_q25"], row["R2D_median"], row["R2D_q75"]], dtype=float)
        recomputed = np.asarray(summarize_signed_r2d(values, quartiles))
        if not np.allclose(actual, recomputed, rtol=_TOLERANCE, atol=_TOLERANCE, equal_nan=True):
            raise ValueError(f"{label} quartiles do not match the estimable detail")
        floor = float(np.median(group["null_floor"].to_numpy(float)))
        if not np.isclose(row["null_floor_median"], floor, rtol=_TOLERANCE, atol=_TOLERANCE):
            raise ValueError(f"{label} null_floor_median does not match the detail")
    return summary


def validate_extended_data_3_dose_sources(
    dose_detail: pd.DataFrame,
    dose_summary: pd.DataFrame,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate the per-frame signed R2_D dose detail and its recomputed summary.

    Args:
        dose_detail: One row per frame, sweep method and dose.
        dose_summary: One row per modality, sweep method and dose.
        quartiles: Configured summary probabilities the summary must reproduce.
        sweeps: Declared dose grid.

    Returns:
        The validated detail and summary, in method, modality, then key order.

    Raises:
        ValueError: If any schema, coverage, coherence, count or recomputation fails.
    """
    detail = _validate_dose_detail(dose_detail, sweeps)
    summary = _validate_dose_summary(dose_summary, detail, quartiles, sweeps)
    return (
        _ordered(detail, ["dataset", "clock", "dose"]),
        _ordered(summary, ["dose"]),
    )


def _ordered(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    methods = {method: index for index, method in enumerate(FIXED_ATTACK_METHODS)}
    modalities = {modality: index for index, modality in enumerate(MODALITY_ORDER)}
    return (
        frame.assign(_m=frame["method"].map(methods), _mod=frame["modality"].map(modalities))
        .sort_values(["_m", "_mod", *keys], kind="mergesort")
        .drop(columns=["_m", "_mod"])
        .reset_index(drop=True)
    )


def validate_extended_data_3_effects(effects: pd.DataFrame) -> pd.DataFrame:
    """Validate the per-frame Δ signed R2_D and Main Figure 2 HR-fold effect points.

    Args:
        effects: One row per declared frame and fixed attack.

    Returns:
        The validated effect points in method, modality, then frame order.

    Raises:
        ValueError: If any schema, coverage, status, or difference identity fails.
    """
    label = "R2_D effects"
    exact_columns(effects, R2D_EFFECT_COLUMNS, role=label)
    frame = effects.copy(deep=True)
    string_columns(
        frame,
        (
            "dataset",
            "modality",
            "clock",
            "method",
            "candidate",
            "original_r2d_status",
            "attacked_r2d_status",
            "fit_status",
        ),
        role=label,
    )
    for column in ("n", "n_events"):
        frame[column] = integer_series(frame[column], f"{label}.{column}", positive=column == "n")
    for column in (
        "original_signed_R2_D",
        "attacked_signed_R2_D",
        "delta_signed_r2d",
        "log10_hr_ratio",
    ):
        frame[column] = finite_real_series(frame[column], f"{label}.{column}", missing=True)
    frame["null_floor"] = _require_null_floor(frame["null_floor"], label)
    _require_declared_modalities(frame, label)
    expected = {(d, c, m) for d, c in declared_frame_keys() for m in FIXED_ATTACK_METHODS}
    actual = list(zip(frame["dataset"], frame["clock"], frame["method"], strict=True))
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError(f"{label} must contain every frame/attack exactly once")
    for state in ("original", "attacked"):
        require_coherent_r2d(
            frame[f"{state}_signed_R2_D"], frame[f"{state}_r2d_status"], label=label
        )
    delta = frame["attacked_signed_R2_D"] - frame["original_signed_R2_D"]
    if not np.allclose(
        frame["delta_signed_r2d"], delta, rtol=_TOLERANCE, atol=_TOLERANCE, equal_nan=True
    ):
        raise ValueError(f"{label} delta_signed_r2d must equal attacked minus original")
    reportable = reportable_finite_estimate_mask(frame["fit_status"])
    fold = frame["log10_hr_ratio"]
    if fold[reportable].isna().any() or fold[~reportable].notna().any():
        raise ValueError(f"{label} log10_hr_ratio must be finite exactly on reportable HR fits")
    return _ordered(frame, ["dataset", "clock"])


def validate_extended_data_3_sources(
    dose_detail: pd.DataFrame,
    dose_summary: pd.DataFrame,
    effects: pd.DataFrame,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate all three Extended Data 3 shared source tables."""
    detail, summary = validate_extended_data_3_dose_sources(
        dose_detail, dose_summary, quartiles, sweeps
    )
    return detail, summary, validate_extended_data_3_effects(effects)


__all__ = [
    "R2D_DOSE_DETAIL_COLUMNS",
    "R2D_DOSE_DETAIL_FILENAME",
    "R2D_DOSE_SUMMARY_COLUMNS",
    "R2D_DOSE_SUMMARY_FILENAME",
    "R2D_EFFECTS_FILENAME",
    "R2D_EFFECT_COLUMNS",
    "R2D_FIT_STATUSES",
    "require_coherent_r2d",
    "summarize_signed_r2d",
    "validate_extended_data_3_dose_sources",
    "validate_extended_data_3_effects",
    "validate_extended_data_3_sources",
]
