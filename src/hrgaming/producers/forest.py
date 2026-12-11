#!/usr/bin/env python3
"""Build Cox HR/CI rows for the three fixed score states."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame, frame_modalities
from hrgaming.configuration import AnalysisConfig, PyagingConfig
from hrgaming.core.gaming_methods import age_blend_hr
from hrgaming.core.hr_metrics import (
    REPORTABLE_FINITE_FIT_STATUSES,
    coherent_cox_estimates,
    standardized_hr,
)
from hrgaming.frame_grid import require_declared_modalities
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import REPOSITORY_TABLES, require_repository_destination
from hrgaming.selected_states import ScoreState, score_states, validate_frame_arrays

FOREST_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "hr",
    "ci_low",
    "ci_high",
    "p",
    "fit_status",
    "fit_error",
    "score_sd",
    "hr_estimator",
    "fit_rung",
    "convergence",
    "weak_identification",
    "design_condition_number",
)
_DIAGNOSTIC_DEFAULTS: dict[str, object] = {
    "score_sd": np.nan,
    "hr_estimator": "",
    "fit_rung": "",
    "convergence": "",
    "weak_identification": None,
    "design_condition_number": np.nan,
}
_SCORE_STATES_PER_FRAME = 3


def _expected_forest_rows(pyaging: PyagingConfig) -> int:
    """Return the forest grid size: three score states for every declared frame."""
    return len(frame_modalities(pyaging)) * _SCORE_STATES_PER_FRAME


def _fit_diagnostics(result: Mapping[str, object]) -> dict[str, object]:
    """Return the persisted per-fit convergence and design diagnostics."""
    diagnostics: dict[str, object] = {}
    for field, default in _DIAGNOSTIC_DEFAULTS.items():
        value = result.get(field, default)
        if field in {"hr_estimator", "fit_rung", "convergence"}:
            diagnostics[field] = "" if value is None else str(value)
        elif field == "weak_identification":
            diagnostics[field] = None if value is None else bool(value)
        else:
            diagnostics[field] = float("nan") if value is None else float(cast(float | str, value))
    return diagnostics


def _coherent_fit(result: Mapping[str, object]) -> dict[str, object]:
    """Keep finite weakly identified fits and mark failed Cox estimates as unavailable."""
    estimates, status, error = coherent_cox_estimates(result)
    diagnostics = _fit_diagnostics(result)
    if status == "ok":
        fit_status = str(result.get("fit_status", "ok"))
        if fit_status not in REPORTABLE_FINITE_FIT_STATUSES:
            raise ValueError("coherent forest fit has a non-reportable fit status")
        weak = diagnostics["weak_identification"]
        if weak is not None and bool(weak) != (fit_status == "weakly_identified"):
            raise ValueError("forest fit status contradicts weak-identification diagnostics")
        return {
            "hr": float(estimates[0]),
            "ci_low": float(estimates[1]),
            "ci_high": float(estimates[2]),
            "p": float(estimates[3]),
            "fit_status": fit_status,
            "fit_error": "",
            **diagnostics,
        }
    return {
        "hr": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p": np.nan,
        "fit_status": status,
        "fit_error": error,
        **diagnostics,
    }


def _state_estimate(
    state: ScoreState, score, time, event, age, analysis: AnalysisConfig
) -> Mapping[str, object]:
    """Estimate one fixed score state with the estimator declared for its method.

    The age-collinearity state is an exact linear reparameterization of the ``{score, age}`` Cox
    model, so ``age_blend_hr`` estimates it algebraically instead of by a near-collinear Newton
    solve. Every other state uses the ordinary standardized Cox fit.
    """
    if state["attack_method"] == "age_blend":
        return age_blend_hr(
            score,
            age,
            time,
            event,
            analysis.fixed_attacks.age_blend_weight,
            cox_fit=analysis.cox_fit,
        )
    return standardized_hr(state["score"], time, event, age=age, cox_fit=analysis.cox_fit)


def forest_rows(frame: AnalysisFrame, analysis: AnalysisConfig) -> list[dict[str, object]]:
    """Fit the HR and CI for each of the three shared fixed score states."""
    score, time, event, age = validate_frame_arrays(frame)
    rows = []
    for state in score_states(frame, analysis.fixed_attacks):
        fit = _coherent_fit(_state_estimate(state, score, time, event, age, analysis))
        rows.append(
            {
                "dataset": frame.dataset,
                "modality": frame.modality,
                "clock": frame.clock,
                "endpoint": frame.endpoint,
                "n": frame.n,
                "n_events": frame.n_events,
                "score_state": state["score_state"],
                "attack_method": state["attack_method"],
                "candidate": state["candidate"],
                **fit,
            }
        )
    return rows


def _validate_forest_results(result: pd.DataFrame, pyaging: PyagingConfig) -> None:
    """Require the forest grid to hold each declared frame-by-state pair exactly once."""
    scope = frame_modalities(pyaging)
    expected_rows = _expected_forest_rows(pyaging)
    if len(result) != expected_rows:
        raise RuntimeError(f"forest table must contain {expected_rows} rows, found {len(result)}")
    observed = set(result[["dataset", "clock"]].itertuples(index=False, name=None))
    if observed != set(scope):
        raise RuntimeError("forest table must contain the exact declared dataset-clock keys")
    if result.duplicated(["dataset", "clock", "score_state"]).any():
        raise RuntimeError("forest table contains duplicate frame-state keys")
    require_declared_modalities(
        result, message="forest table modality must match its frame declaration", scope=scope
    )


def serialize_forest_results(
    result: pd.DataFrame, *, pyaging: PyagingConfig, tables_dir: Path = REPOSITORY_TABLES
) -> dict[Path, bytes]:
    """Return the validated forest-table bytes without publishing them."""
    _validate_forest_results(result, pyaging)
    payload = dataframe_csv_bytes(
        result,
        index=False,
        expected_columns=FOREST_COLUMNS,
        unique_keys=("dataset", "clock", "score_state"),
    )
    return {require_repository_destination(tables_dir) / "forest_hr_ci.csv": payload}


def write_forest_results(
    result: pd.DataFrame, *, pyaging: PyagingConfig, tables_dir: Path = REPOSITORY_TABLES
) -> Path:
    """Validate, serialize, reopen, and publish the forest interval table.

    Args:
        result: Interval rows for the declared frame-by-score-state grid.
        pyaging: Clock contract that declares the frame scope.
        tables_dir: Existing directory that receives the canonical CSV.

    Returns:
        The published CSV path.

    Raises:
        RuntimeError: If the declared scientific grid is incomplete or duplicated.
        ValueError: If the serialized CSV violates its row, column, or key contract.
    """
    return publish_bytes(serialize_forest_results(result, pyaging=pyaging, tables_dir=tables_dir))[
        0
    ]


def calculate_forest_results(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> pd.DataFrame:
    """Calculate and validate the complete declared forest state grid."""
    result = pd.DataFrame(
        [row for frame in frames for row in forest_rows(frame, analysis)],
        columns=pd.Index(FOREST_COLUMNS),
    )
    _validate_forest_results(result, analysis.pyaging)
    return result
