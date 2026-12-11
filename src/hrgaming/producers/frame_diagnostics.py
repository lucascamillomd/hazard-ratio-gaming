"""Per-frame attack-leverage and fill diagnostics.

One descriptive table, ``frame_diagnostics.csv`` (:func:`build`), accompanies the primary results.
It has one row per analysis frame with the fixed monotone attack's minimum subject (attacked z and
filled fraction), the scale-free attack-strength index (the bottom 1% of subjects' share of the
attacked score's variance), the attacked HR under reversed orientation, the distribution of the
per-subject filled-feature fraction, the development-sample label, and the number of NHANES
respondents timed from the interview. A cohort whose scores a provider published precomputed has no
fill report, so its fill columns are missing rather than zero, because the provider's own input
handling cannot be observed.

Each definition below takes the name of the column that reports it, so the definitions are part of
the table contract and not tunable analysis settings.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    PRECOMPUTED_DATASETS,
    TIME_ORIGIN_DATASETS,
    AnalysisFrame,
    frame_keys,
)
from hrgaming.configuration import (
    CoxFitConfig,
    FixedAttacksConfig,
    PyagingConfig,
)
from hrgaming.core.gaming_methods import apply_monotone_variant
from hrgaming.core.hr_metrics import standardized_hr
from hrgaming.io import dataframe_csv_bytes
from hrgaming.producers.forest import _coherent_fit
from hrgaming.score_contracts import FILL_REPORT_COLUMNS, TIME_ORIGINS
from hrgaming.selected_states import validate_frame_arrays

FRAME_DIAGNOSTICS_FILENAME = "frame_diagnostics.csv"

# Fixed definitions. Each column's name states the definition it reports.
BOTTOM_TAIL_FRACTION = 0.01
FILLED_FRACTION_QUANTILE = 0.9
FILLED_FRACTION_THRESHOLDS = (0.0, 0.1, 0.5)
# Frames whose clock was developed or calibrated in that cohort:
# PhenoAge in NHANES III, LinAge2 in NHANES IV, and KDM/HD against their NHANES III
# reference (NHANES IV HD and both KDM frames).
DEVELOPMENT_SAMPLE_FRAMES = frozenset(
    {
        ("NHANES_III", "phenoage"),
        ("NHANES_III", "kdm"),
        ("NHANES_IV", "linage2"),
        ("NHANES_IV", "kdm"),
        ("NHANES_IV", "hd"),
    }
)
INTERVIEW_ORIGIN = TIME_ORIGINS[1]

FRAME_DIAGNOSTICS_COLUMNS = (
    "dataset",
    "clock",
    "n",
    "n_events",
    "used_in_original_model_training",
    "min_subject_attacked_z",
    "min_subject_filled_fraction",
    "min_subject_filled",
    "bottom1pct_variance_share",
    "hr_attacked_reversed_orientation",
    "hr_attacked_reversed_orientation_fit_status",
    "filled_fraction_median",
    "filled_fraction_p90",
    "filled_fraction_max",
    "share_filled_gt0",
    "share_filled_gt10",
    "share_filled_gt50",
    "n_time_from_interview",
)


def _percent(value: float) -> str:
    return f"{round(value * 100):d}"


def _check_named_definitions() -> None:
    """Keep the column names equal to the definitions they report."""
    named = (
        f"bottom{_percent(BOTTOM_TAIL_FRACTION)}pct_variance_share",
        f"filled_fraction_p{_percent(FILLED_FRACTION_QUANTILE)}",
        *(f"share_filled_gt{_percent(value)}" for value in FILLED_FRACTION_THRESHOLDS),
    )
    missing = [name for name in named if name not in FRAME_DIAGNOSTICS_COLUMNS]
    if missing:
        raise AssertionError(f"frame-diagnostics definitions lack their columns: {missing}")


_check_named_definitions()


_COUNT_COLUMNS = ("features_total", "features_filled_absent", "features_filled_median")


def _frame_fill_rows(frame: AnalysisFrame, report: pd.DataFrame) -> pd.DataFrame:
    """Return per-subject feature counts of the frame's clock, in subject order.

    A head clock whose inputs are other models' predictions (``cpgptgrimage3``
    and its GrimAge2 proxies) also has ``<clock>.<proxy>`` rows recording each
    proxy model's own input fills. Those inputs feed the frame's score, so each
    subject's ``features_total``, ``features_filled_absent``, and
    ``features_filled_median`` are summed over the head row and its sub-rows.

    Args:
        frame: Final analysis frame.
        report: The cohort's fill reports (:data:`FILL_REPORT_COLUMNS`, one row per
            sample and clock), concatenated over its score tables.

    Raises:
        ValueError: If the head clock or any of its sub-row clocks does not hold
            exactly one row for every frame subject, or a feature count is invalid.
    """
    if tuple(report.columns) != FILL_REPORT_COLUMNS:
        raise ValueError(f"{frame.dataset} fill report columns differ from the scorer's")
    clocks = report["clock"].astype(str)
    head = clocks == frame.clock
    rows = report.loc[head | clocks.str.startswith(f"{frame.clock}.")]
    subjects = pd.Index(np.asarray(frame.subject_id, dtype=str))
    if not head.any():
        raise ValueError(
            f"{frame.dataset}/{frame.clock} fill report lacks {len(subjects)} frame subjects"
        )
    counts = []
    for clock, group in rows.groupby(rows["clock"].astype(str), sort=True):
        samples = group["sample"].astype(str)
        if samples.duplicated().any():
            raise ValueError(f"{frame.dataset}/{clock} fill report repeats a sample")
        indexed = group.set_index(samples)
        absent = subjects.difference(indexed.index)
        if len(absent):
            raise ValueError(
                f"{frame.dataset}/{clock} fill report lacks {len(absent)} frame subjects"
            )
        selected = indexed.loc[subjects, list(_COUNT_COLUMNS)].astype(float)
        total, absent_filled, median_filled = (selected[name] for name in _COUNT_COLUMNS)
        if (
            (total <= 0).any()
            or (absent_filled < 0).any()
            or (median_filled < 0).any()
            or (absent_filled + median_filled > total).any()
        ):
            raise ValueError(f"{frame.dataset}/{clock} fill report has invalid feature counts")
        counts.append(selected)
    summed = counts[0]
    for part in counts[1:]:
        summed = summed + part
    return summed


def filled_fractions(frame: AnalysisFrame, report: pd.DataFrame) -> np.ndarray:
    """Return each frame subject's fraction of the clock's features filled by either layer.

    Raises:
        ValueError: As :func:`_frame_fill_rows`.
    """
    selected = _frame_fill_rows(frame, report)
    filled = selected["features_filled_absent"].to_numpy(dtype=float) + selected[
        "features_filled_median"
    ].to_numpy(dtype=float)
    return filled / selected["features_total"].to_numpy(dtype=float)


def _interview_count(frame: AnalysisFrame, origins: pd.Series | None) -> int:
    """Count frame subjects whose follow-up time counts from the NHANES interview."""
    if origins is None:
        if frame.dataset in TIME_ORIGIN_DATASETS:
            raise ValueError(f"{frame.dataset} frames need the respondents' time origins")
        return 0
    indexed = origins.copy()
    indexed.index = indexed.index.astype(str)
    if indexed.index.duplicated().any():
        raise ValueError(f"{frame.dataset} time origins repeat a respondent")
    subjects = pd.Index(np.asarray(frame.subject_id, dtype=str))
    if len(subjects.difference(indexed.index)):
        raise ValueError(f"{frame.dataset} time origins lack frame subjects")
    return int(indexed.loc[subjects].astype(str).eq(INTERVIEW_ORIGIN).sum())


def _reported_hr(result: Mapping[str, object]) -> tuple[float, str]:
    """Return the primary analysis's reportable HR and its fit status.

    A weakly identified fit keeps its finite HR and says so; a non-estimable fit
    reports NaN with its failure status (as in ``forest_hr_ci.csv``).
    """
    fit = _coherent_fit(result)
    return float(cast(float, fit["hr"])), str(fit["fit_status"])


def _minimum_subject(score: np.ndarray, subject_id: np.ndarray) -> int:
    """Return the lowest-scoring subject, ties broken by subject identifier."""
    return int(np.lexsort((np.asarray(subject_id, dtype=str), score))[0])


def _bottom_tail_share(attacked: np.ndarray, subject_id: np.ndarray) -> float:
    deviation = (attacked - attacked.mean()) ** 2
    total = float(deviation.sum())
    if not math.isfinite(total) or total <= 0:
        return float("nan")
    count = max(1, math.ceil(BOTTOM_TAIL_FRACTION * len(attacked)))
    order = np.lexsort((np.asarray(subject_id, dtype=str), attacked))
    return float(deviation[order[:count]].sum() / total)


def _fill_columns(filled: np.ndarray | None, minimum: int) -> dict[str, object]:
    """Return the fill columns of one row; all missing when no fill report exists."""
    names = (
        "min_subject_filled_fraction",
        "min_subject_filled",
        "filled_fraction_median",
        f"filled_fraction_p{_percent(FILLED_FRACTION_QUANTILE)}",
        "filled_fraction_max",
        *(f"share_filled_gt{_percent(value)}" for value in FILLED_FRACTION_THRESHOLDS),
    )
    if filled is None:
        return {name: pd.NA if name == "min_subject_filled" else np.nan for name in names}
    return {
        "min_subject_filled_fraction": float(filled[minimum]),
        "min_subject_filled": bool(filled[minimum] > 0),
        "filled_fraction_median": float(np.median(filled)),
        f"filled_fraction_p{_percent(FILLED_FRACTION_QUANTILE)}": float(
            np.quantile(filled, FILLED_FRACTION_QUANTILE)
        ),
        "filled_fraction_max": float(filled.max()),
        **{
            f"share_filled_gt{_percent(value)}": float(np.mean(filled > value))
            for value in FILLED_FRACTION_THRESHOLDS
        },
    }


def frame_row(
    frame: AnalysisFrame,
    filled: np.ndarray | None,
    fixed_attacks: FixedAttacksConfig,
    cox_fit: CoxFitConfig,
    *,
    n_time_from_interview: int,
) -> dict[str, object]:
    """Return one frame's diagnostics row (:data:`FRAME_DIAGNOSTICS_COLUMNS`).

    ``filled`` is ``None`` for a frame without a fill report (precomputed scores);
    its fill columns are then missing.
    """
    score, time, event, age = validate_frame_arrays(frame)
    if filled is not None and len(filled) != len(score):
        raise ValueError("filled fractions must follow the frame subjects")
    attacked = apply_monotone_variant(score, fixed_attacks.monotone_variant)
    minimum = _minimum_subject(score, frame.subject_id)
    spread = float(attacked.std(ddof=0))
    reversed_attack = apply_monotone_variant(-score, fixed_attacks.monotone_variant)
    reversed_fit = standardized_hr(reversed_attack, time, event, age=age, cox_fit=cox_fit)
    reversed_hr, reversed_status = _reported_hr(reversed_fit)
    fill = _fill_columns(filled, minimum)
    row: dict[str, object] = {
        "dataset": frame.dataset,
        "clock": frame.clock,
        "n": int(frame.n),
        "n_events": int(frame.n_events),
        "used_in_original_model_training": (frame.dataset, frame.clock)
        in DEVELOPMENT_SAMPLE_FRAMES,
        "min_subject_attacked_z": (
            float((attacked[minimum] - attacked.mean()) / spread) if spread > 0 else float("nan")
        ),
        f"bottom{_percent(BOTTOM_TAIL_FRACTION)}pct_variance_share": _bottom_tail_share(
            attacked, frame.subject_id
        ),
        "hr_attacked_reversed_orientation": reversed_hr,
        "hr_attacked_reversed_orientation_fit_status": reversed_status,
        **fill,
        "n_time_from_interview": int(n_time_from_interview),
    }
    return {column: row[column] for column in FRAME_DIAGNOSTICS_COLUMNS}


def build(
    frames: Iterable[AnalysisFrame],
    fill_reports: Mapping[str, pd.DataFrame],
    fixed_attacks: FixedAttacksConfig,
    cox_fit: CoxFitConfig,
    *,
    time_origins: Mapping[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Return one diagnostics row per frame, in frame order.

    Args:
        frames: Final analysis frames (scores already oriented).
        fill_reports: Per cohort scored with pyaging, its fill reports concatenated
            over its score tables. A cohort with precomputed scores
            (:data:`PRECOMPUTED_DATASETS`) has none and must not be given one.
        fixed_attacks: The fixed attack; its monotone variant is diagnosed.
        cox_fit: Cox fit ladder for the reversed-orientation HR.
        time_origins: Per NHANES cohort (:data:`TIME_ORIGIN_DATASETS`), each
            respondent's ``time_origin`` (``examination`` or ``interview``) indexed by
            ``sampleID``. Required for every NHANES frame; other frames report 0.

    The minimum subject is the frame's lowest oriented score (the attack maps it to
    the lowest attacked value), ties broken by subject id. The reversed-orientation
    HR applies the attack to ``-score``. It is the per-SD age-adjusted Cox HR of
    the primary analysis, ``NaN`` when the fit is not reportable.
    """
    origins = {} if time_origins is None else time_origins
    rows = []
    for frame in frames:
        if frame.dataset in PRECOMPUTED_DATASETS:
            if frame.dataset in fill_reports:
                raise ValueError(f"{frame.dataset} has precomputed scores and no fill report")
            filled = None
        elif frame.dataset not in fill_reports:
            raise ValueError(f"{frame.dataset} has no fill report")
        else:
            filled = filled_fractions(frame, fill_reports[frame.dataset])
        rows.append(
            frame_row(
                frame,
                filled,
                fixed_attacks,
                cox_fit,
                n_time_from_interview=_interview_count(frame, origins.get(frame.dataset)),
            )
        )
    return pd.DataFrame(rows, columns=pd.Index(FRAME_DIAGNOSTICS_COLUMNS))


def _require_frame_scope(table: pd.DataFrame, pyaging: PyagingConfig, label: str) -> None:
    keys = tuple(dict.fromkeys(table[["dataset", "clock"]].itertuples(index=False, name=None)))
    if keys != frame_keys(pyaging):
        raise ValueError(f"{label} must cover the declared frames in canonical order")


def serialize_frame_diagnostics(
    table: pd.DataFrame, *, pyaging: PyagingConfig, tables_dir: Path
) -> dict[Path, bytes]:
    """Return the validated ``frame_diagnostics.csv`` bytes (one row per declared frame)."""
    _require_frame_scope(table, pyaging, "frame diagnostics")
    payload = dataframe_csv_bytes(
        table,
        index=False,
        expected_columns=FRAME_DIAGNOSTICS_COLUMNS,
        unique_keys=("dataset", "clock"),
    )
    return {Path(tables_dir) / FRAME_DIAGNOSTICS_FILENAME: payload}
