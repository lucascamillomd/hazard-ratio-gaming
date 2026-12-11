"""Full fixed-state validation of the robust HR."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame, frame_modalities
from hrgaming.configuration import AnalysisConfig, PyagingConfig, RobustHrConfig
from hrgaming.core.hr_metrics import REPORTABLE_FINITE_FIT_STATUSES
from hrgaming.core.robust_hr_transform import robust_hr
from hrgaming.io import dataframe_csv_bytes
from hrgaming.paths import REPOSITORY_TABLES, require_repository_destination
from hrgaming.selected_states import score_states, validate_frame_arrays

METHOD = "conditional_percentile_quadratic_age"
UNIT = "fixed_uniform_sd_reference"
SCORE_STATES = ("original", "monotone", "age_blend")
ROBUST_VALIDATION_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "method",
    "hr_unit",
    "robust_hr",
    "robust_ci_low",
    "robust_ci_high",
    "robust_p",
    "robust_fit_status",
    "robust_fit_error",
    "fit_rung",
    "convergence",
    "weak_identification",
    "inference_status",
    "covariance_estimator",
    "covariance_status",
    "has_tied_event_times",
    "provisional_sandwich_status",
    "robust_hr_ratio",
    "age_basis_degree",
    "quantile_min",
    "quantile_max",
    "quantile_count",
    "quantile_crossing_row_fraction",
    "quantile_plateau_row_fraction",
    "quantile_lower_tail_fraction",
    "quantile_upper_tail_fraction",
    "percentile_sd",
    "robust_transform_sd",
    "score_tied_row_fraction",
    "score_residual_sd",
    "degenerate_score",
)
_DIAGNOSTICS = ROBUST_VALIDATION_COLUMNS[ROBUST_VALIDATION_COLUMNS.index("age_basis_degree") :]


def validate_frame(frame: AnalysisFrame, analysis: AnalysisConfig) -> pd.DataFrame:
    """Fit the three submitted score states independently on one analysis frame."""
    _, fit_time, fit_event, age = validate_frame_arrays(frame)
    states = score_states(frame, analysis.fixed_attacks)
    rows: list[dict[str, object]] = []
    for state in states:
        fit = robust_hr(
            state["score"],
            fit_time,
            fit_event,
            age,
            config=analysis.robust_hr,
            cox_fit=analysis.cox_fit,
        )
        if int(fit["n"]) != frame.n or int(fit["n_events"]) != frame.n_events:
            raise ValueError("conditional-percentile Cox fit changed the analysis population")
        status = str(fit.get("fit_status", fit["status"]))
        ok = status in REPORTABLE_FINITE_FIT_STATUSES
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
                "method": METHOD,
                "hr_unit": UNIT,
                "robust_hr": float(fit["hr"]) if ok else float("nan"),
                "robust_ci_low": float(fit["ci_low"]) if ok else float("nan"),
                "robust_ci_high": float(fit["ci_high"]) if ok else float("nan"),
                "robust_p": float(fit["p"]) if ok else float("nan"),
                "robust_fit_status": status,
                "robust_fit_error": "" if ok else str(fit.get("error") or status),
                "fit_rung": str(fit.get("fit_rung", "unavailable")),
                "convergence": str(fit.get("convergence", "unavailable")),
                "weak_identification": bool(fit.get("weak_identification", False)),
                "inference_status": str(fit["inference_status"]),
                "covariance_estimator": str(fit["covariance_estimator"]),
                "covariance_status": str(fit["covariance_status"]),
                "has_tied_event_times": bool(fit["has_tied_event_times"]),
                "provisional_sandwich_status": str(fit["provisional_sandwich_status"]),
                "robust_hr_ratio": float("nan"),
                **{name: fit[name] for name in _DIAGNOSTICS},
            }
        )
    original = rows[0]
    baseline = float(cast(float, original["robust_hr"]))
    if np.isfinite(baseline):
        for row in rows:
            estimate = float(cast(float, row["robust_hr"]))
            if np.isfinite(estimate):
                row["robust_hr_ratio"] = estimate / baseline
    return pd.DataFrame(rows, columns=pd.Index(ROBUST_VALIDATION_COLUMNS))


def expected_row_count(pyaging: PyagingConfig) -> int:
    """Return each frame ``pyaging`` declares (the in-repository frames) crossed with each state."""
    return len(frame_modalities(pyaging)) * len(SCORE_STATES)


def validate_table(
    results: pd.DataFrame, *, pyaging: PyagingConfig, config: RobustHrConfig | None = None
) -> pd.DataFrame:
    """Require exact coverage of the frames ``pyaging`` declares and the primary schema."""
    if not isinstance(results, pd.DataFrame) or tuple(results.columns) != ROBUST_VALIDATION_COLUMNS:
        raise ValueError("conditional-percentile validation requires exact columns")
    modalities = frame_modalities(pyaging)
    expected = tuple(modalities)
    rows = expected_row_count(pyaging)
    if len(results) != rows or len(expected) * len(SCORE_STATES) != rows:
        raise ValueError(f"conditional-percentile validation requires {rows} rows")
    if results.duplicated(["dataset", "clock", "score_state"]).any():
        raise ValueError("conditional-percentile validation has duplicate frame/state keys")
    observed = set(zip(results["dataset"], results["clock"], strict=True))
    if observed != set(expected):
        raise ValueError("conditional-percentile validation frame coverage differs")
    for dataset, clock in expected:
        group = results.loc[results["dataset"].eq(dataset) & results["clock"].eq(clock)]
        if set(group["score_state"]) != set(SCORE_STATES):
            raise ValueError("conditional-percentile validation requires three fixed states")
        if not group["modality"].eq(modalities[(dataset, clock)]).all():
            raise ValueError("conditional-percentile modality differs from declaration")
        if group[["endpoint", "n", "n_events"]].nunique().max() != 1:
            raise ValueError("conditional-percentile frame metadata differs among states")
    if not results["method"].eq(METHOD).all() or not results["hr_unit"].eq(UNIT).all():
        raise ValueError("conditional-percentile method or HR unit is invalid")
    from hrgaming.figures.main_figure_2.data import validate_robust_source

    return validate_robust_source(results, config=config, frame_count=len(expected))


def serialize_validation_output(
    results: pd.DataFrame,
    *,
    pyaging: PyagingConfig,
    config: RobustHrConfig | None = None,
    tables_dir: Path = REPOSITORY_TABLES,
) -> dict[Path, bytes]:
    """Validate the complete primary table before Stage 05 publication."""
    validated = validate_table(results, pyaging=pyaging, config=config)
    return {
        require_repository_destination(tables_dir) / "robust_validation.csv": dataframe_csv_bytes(
            validated,
            index=False,
            expected_columns=ROBUST_VALIDATION_COLUMNS,
        )
    }


def calculate_robust_validation(
    frames: Iterable[AnalysisFrame],
    analysis: AnalysisConfig,
    *,
    progress: Callable[[int, int, AnalysisFrame], None] | None = None,
) -> pd.DataFrame:
    """Calculate every declared frame without subset or best-of-grid selection."""
    frame_list = list(frames)
    if tuple((frame.dataset, frame.clock) for frame in frame_list) != tuple(
        frame_modalities(analysis.pyaging)
    ):
        raise RuntimeError("conditional-percentile frame order or population differs")
    parts = []
    for index, frame in enumerate(frame_list, 1):
        parts.append(validate_frame(frame, analysis))
        if progress is not None:
            progress(index, len(frame_list), frame)
    return validate_table(
        pd.concat(parts, ignore_index=True), pyaging=analysis.pyaging, config=analysis.robust_hr
    )
