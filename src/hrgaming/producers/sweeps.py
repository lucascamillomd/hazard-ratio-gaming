"""Compute dose-response trajectories for the two score-only methods.

For each dataset and clock, the module sweeps the score across dose levels for the monotone log1p
method (dose = iterations) and the collinearity method (dose = age-blend weight w). It reads the
caller's declared analysis frames and produces one row per dataset, clock, method and dose level for
gaming_sweeps.csv.

These sweeps are exploratory. They keep the *numerical* Cox solve (``standardized_hr``) for the
collinearity arm on purpose, including at the top blend weights where that solve stalls, because a
naive lifelines evaluator gets the same values and the trajectory is meant to show them. The primary
tables use the exact analytic reparameterization (``age_blend_hr``) instead, which gives no finite
HR at w = 0.999. One estimand is therefore reported by one estimator here and by another in the
primary tables, so every row has an ``hr_estimator`` column naming the estimator that produced it.
That value comes from the estimator's own report and is not declared here.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    AnalysisFrame,
    frame_modalities,
    shared_complete_case_mask,
)
from hrgaming.configuration import AnalysisConfig
from hrgaming.core.gaming_methods import age_blend_score
from hrgaming.core.hr_metrics import c_index, standardized_hr
from hrgaming.core.transforms import iter_log1p
from hrgaming.frame_grid import require_declared_modalities
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import REPOSITORY_TABLES, require_repository_destination

CURRENT_SWEEP_METHODS = ("log1p", "age_blend")
SWEEP_RESULT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "method",
    "dose",
    "dose_label",
    "HR",
    "p",
    "C",
    "hr_estimator",
)


class _SweepCohort(NamedTuple):
    """Aligned analysis inputs shared by every dose-sweep clock."""

    frame: pd.DataFrame
    clocks: list[str]
    time: np.ndarray
    event: np.ndarray
    age: np.ndarray


def _sweep_result_row(
    attacked: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray,
    analysis: AnalysisConfig,
    *,
    dataset: str,
    modality: str,
    clock: str,
    method: str,
    dose: float,
    dose_label: str,
) -> dict[str, object]:
    estimate = standardized_hr(attacked, time, event, age=age, cox_fit=analysis.cox_fit)
    return dict(
        dataset=dataset,
        modality=modality,
        clock=clock,
        method=method,
        dose=dose,
        dose_label=dose_label,
        HR=estimate["hr"],
        p=estimate["p"],
        C=c_index(attacked, time, event),
        hr_estimator=estimate["hr_estimator"],
    )


def _sweep_rows(cohort: _SweepCohort, analysis: AnalysisConfig, *, dataset, modality):
    """Sweep both score attacks for each clock on one shared analysis cohort."""
    frame = cohort.frame
    time = cohort.time
    event = cohort.event
    age = cohort.age
    shared_mask = shared_complete_case_mask(
        frame.loc[:, cohort.clocks].to_numpy(dtype=float), time, event, age
    )
    if shared_mask.sum() < 25 or event[shared_mask].sum() < 5:
        return []
    analysis_time = time[shared_mask]
    analysis_event = event[shared_mask]
    complete_age = age[shared_mask]
    rows = []
    for clock in cohort.clocks:
        score = frame[clock].values.astype(float)[shared_mask]
        for dose in analysis.sweeps.log1p_doses:
            attacked = iter_log1p(score, dose) if dose > 0 else score
            rows.append(
                _sweep_result_row(
                    attacked,
                    analysis_time,
                    analysis_event,
                    complete_age,
                    analysis,
                    dataset=dataset,
                    modality=modality,
                    clock=clock,
                    method="log1p",
                    dose=dose,
                    dose_label="log1p iterations",
                )
            )
        for dose in analysis.sweeps.age_blend_doses:
            attacked = age_blend_score(score, complete_age, dose)
            rows.append(
                _sweep_result_row(
                    attacked,
                    analysis_time,
                    analysis_event,
                    complete_age,
                    analysis,
                    dataset=dataset,
                    modality=modality,
                    clock=clock,
                    method="age_blend",
                    dose=dose,
                    dose_label="age-blend weight w",
                )
            )
    return rows


def run_analysis_frame(frame: AnalysisFrame, analysis: AnalysisConfig) -> list[dict[str, object]]:
    """Evaluate both declared sweep grids for one canonical analysis frame."""
    cohort = _SweepCohort(
        frame=pd.DataFrame({frame.clock: np.asarray(frame.score, dtype=float)}),
        clocks=[frame.clock],
        time=np.asarray(frame.time, dtype=float),
        event=np.asarray(frame.event, dtype=float),
        age=np.asarray(frame.age, dtype=float),
    )
    return _sweep_rows(cohort, analysis, dataset=frame.dataset, modality=frame.modality)


def _validate_declared_scope(rows: pd.DataFrame, analysis: AnalysisConfig) -> None:
    """Require the rows to match the declared frame, method, dose and modality grid exactly."""
    scope = frame_modalities(analysis.pyaging)
    expected = {
        (dataset, clock, method, float(dose))
        for dataset, clock in scope
        for method, doses in (
            ("log1p", analysis.sweeps.log1p_doses),
            ("age_blend", analysis.sweeps.age_blend_doses),
        )
        for dose in doses
    }
    actual = set(rows[["dataset", "clock", "method", "dose"]].itertuples(index=False, name=None))
    if rows.duplicated(["dataset", "clock", "method", "dose"]).any() or actual != expected:
        raise RuntimeError("gaming sweeps must contain the exact declared frame-method-dose grid")
    require_declared_modalities(
        rows, message="gaming sweep modality must match its frame declaration", scope=scope
    )


def serialize_gaming_sweeps(
    rows: pd.DataFrame, *, analysis: AnalysisConfig, tables_dir: Path = REPOSITORY_TABLES
) -> dict[Path, bytes]:
    """Return the validated canonical sweep payload without publishing it."""
    _validate_declared_scope(rows, analysis)
    payload = dataframe_csv_bytes(
        rows,
        index=False,
        expected_columns=SWEEP_RESULT_COLUMNS,
        unique_keys=("dataset", "clock", "method", "dose"),
    )
    return {require_repository_destination(tables_dir) / "gaming_sweeps.csv": payload}


def write_gaming_sweeps(
    rows: pd.DataFrame, *, analysis: AnalysisConfig, tables_dir: Path = REPOSITORY_TABLES
) -> Path:
    """Validate, serialize, reopen, and publish the exploratory sweep table.

    Args:
        rows: Result rows for the declared frame-by-method-by-dose grid.
        analysis: Versioned sweep settings.
        tables_dir: Existing directory that receives the canonical CSV.

    Returns:
        The published CSV path.

    Raises:
        RuntimeError: If the declared scientific grid is incomplete or duplicated.
        ValueError: If the serialized CSV violates its row, column, or key contract.
    """
    return publish_bytes(serialize_gaming_sweeps(rows, analysis=analysis, tables_dir=tables_dir))[0]


def calculate_gaming_sweeps(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> pd.DataFrame:
    """Calculate and validate all declared frame-method-dose combinations."""
    result = pd.DataFrame(
        [row for frame in frames for row in run_analysis_frame(frame, analysis)],
        columns=pd.Index(SWEEP_RESULT_COLUMNS),
    )
    _validate_declared_scope(result, analysis)
    return result
