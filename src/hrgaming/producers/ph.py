"""Score-term proportional-hazards diagnostics for fixed score states."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import (
    ConvergenceError,
    ProportionalHazardAssumptionError,
    StatError,
)
from lifelines.statistics import proportional_hazard_test
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import AnalysisFrame, frame_modalities
from hrgaming.configuration import AnalysisConfig, PyagingConfig
from hrgaming.core.hr_metrics import complete_case_mask
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
    validate_ph_source,
)
from hrgaming.frame_grid import require_declared_modalities
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import require_not_merge_owned, require_repository_destination
from hrgaming.selected_states import score_states, validate_frame_arrays

PH_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "primary_endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "ph_representation",
    "ph_p",
    "ph_status",
    "ph_error",
)
_SCORE_STATES_PER_FRAME = 3
PH_OUTPUT_COLUMNS = (
    *PH_COLUMNS,
    "q_p",
    "multiplicity_planned_n",
    "multiplicity_estimable_n",
    "multiplicity_failed_n",
    "multiplicity_adjustment_policy",
)
_EXPECTED_PH_FAILURES = (
    ConvergenceError,
    ProportionalHazardAssumptionError,
    StatError,
    np.linalg.LinAlgError,
    FloatingPointError,
    OverflowError,
    ZeroDivisionError,
)


def _coherent_ph_result(result):
    """Normalize one P value, status and error triplet to the persistence contract."""
    p_value = float(result["p"])
    status = result["status"]
    error = result.get("error", "")
    if not np.isfinite(p_value):
        if status == "ok":
            return {"p": np.nan, "status": "invalid_result", "error": "nonfinite_p_value"}
        return {"p": np.nan, "status": status, "error": error or "nonfinite_p_value"}
    if not 0.0 <= p_value <= 1.0:
        return {"p": np.nan, "status": "invalid_result", "error": "p_value_outside_unit_interval"}
    if status != "ok":
        return {
            "p": np.nan,
            "status": status,
            "error": error or "non_ok_status_with_finite_p_value",
        }
    return {"p": p_value, "status": "ok", "error": error}


def ph_test_result(score, time, event, age):
    """Return an auditable score-term Schoenfeld PH-test result."""
    score = np.asarray(score, float)
    time = np.asarray(time, float)
    event = np.asarray(event, float)
    mask = complete_case_mask(score, time, event, age)
    score = score[mask]
    time = time[mask]
    event = event[mask]
    age_values = np.asarray(age, float)[mask] if age is not None else None
    if len(score) < 10:
        return {
            "p": np.nan,
            "status": "not_identifiable",
            "error": "fewer_than_10_complete_observations",
        }
    if event.sum() < 5:
        return {"p": np.nan, "status": "not_identifiable", "error": "fewer_than_5_events"}
    sd = score.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return {"p": np.nan, "status": "not_identifiable", "error": "score_has_no_finite_variation"}
    fit_frame = pd.DataFrame({"score": (score - score.mean()) / sd, "time": time, "event": event})
    if age_values is not None:
        fit_frame["age"] = age_values
    try:
        cph = CoxPHFitter().fit(fit_frame, "time", "event")
        test = proportional_hazard_test(cph, fit_frame, time_transform="rank")
    except _EXPECTED_PH_FAILURES as error:
        return {"p": np.nan, "status": "fit_failed", "error": f"{type(error).__name__}: {error}"}
    return _coherent_ph_result(
        {"p": float(test.summary.loc["score", "p"]), "status": "ok", "error": ""}
    )


def ph_p(score, time, event, age):
    """Return the score-term p-value, or NaN for an explicit failed fit."""
    return float(ph_test_result(score, time, event, age)["p"])


def ph_rows(frame: AnalysisFrame, analysis: AnalysisConfig) -> list[dict[str, object]]:
    """Fit the stable states and derive the blend test by exact reparameterization.

    For x_w = ((1-w) z_s + w z_a) / SD(blend), the score coefficient, the scaled Schoenfeld residual
    and the SE are all multiplied by SD(blend)/(1-w), and the rank-time score test is unchanged.
    This avoids a near-collinear refit of the blend.
    """
    _, time, event, age = validate_frame_arrays(frame)
    rows = []
    original_result = None
    for state in score_states(frame, analysis.fixed_attacks):
        if state["score_state"] == "age_blend":
            if original_result is None:
                raise RuntimeError("original PH state must precede age blend")
            result = original_result
            representation = "analytic_age_blend_reparameterization"
        else:
            result = _coherent_ph_result(ph_test_result(state["score"], time, event, age))
            representation = "direct_score_age"
            if state["score_state"] == "original":
                original_result = result
        rows.append(
            {
                "dataset": frame.dataset,
                "modality": frame.modality,
                "clock": frame.clock,
                "primary_endpoint": frame.endpoint,
                "n": frame.n,
                "n_events": frame.n_events,
                "score_state": state["score_state"],
                "attack_method": state["attack_method"],
                "candidate": state["candidate"],
                "ph_representation": representation,
                "ph_p": result["p"],
                "ph_status": result["status"],
                "ph_error": result["error"],
            }
        )
    return rows


def _validate_ph_result_coherence(frame):
    """Reject P value, status and error triplets that could misstate whether the fit succeeded."""
    finite = np.isfinite(frame["ph_p"].to_numpy(float))
    statuses = frame["ph_status"]
    errors = frame["ph_error"].fillna("")
    coherent = (statuses.eq("ok") & finite & errors.eq("")) | (
        statuses.ne("ok") & ~finite & errors.ne("")
    )
    if not coherent.all():
        raise RuntimeError("incoherent PH result triplet")


def _serialize_output_pair(
    table: pd.DataFrame,
    source: pd.DataFrame,
    *,
    table_path: Path,
    source_path: Path,
) -> dict[Path, bytes]:
    """Serialize the in-repository PH table and its Extended Data PH source projection as one pair.

    The published Extended Data PH source comes from the merge step
    (:mod:`hrgaming.producers.external_merge`), and this projection is its input.
    """
    for path in (Path(table_path), Path(source_path)):
        require_repository_destination(path.parent)
        require_not_merge_owned(path)
    return {
        Path(table_path): dataframe_csv_bytes(
            table, index=False, expected_columns=PH_OUTPUT_COLUMNS
        ),
        Path(source_path): dataframe_csv_bytes(
            source, index=False, expected_columns=ED8_PH_COLUMNS
        ),
    }


def _write_output_pair(
    table: pd.DataFrame,
    source: pd.DataFrame,
    *,
    table_path: Path,
    source_path: Path,
) -> None:
    """Publish the PH analysis table and the Extended Data PH source as one rollback-safe pair."""
    publish_bytes(
        _serialize_output_pair(table, source, table_path=table_path, source_path=source_path)
    )


def _expected_ph_rows(pyaging: PyagingConfig) -> int:
    """Return the PH grid size: three score states for every declared frame."""
    return len(frame_modalities(pyaging)) * _SCORE_STATES_PER_FRAME


def calculate_ph_outputs(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate the fixed-state PH table and the validated Extended Data PH source together."""
    result = pd.DataFrame(
        [row for frame in frames for row in ph_rows(frame, analysis)], columns=pd.Index(PH_COLUMNS)
    )
    scope = frame_modalities(analysis.pyaging)
    expected_rows = _expected_ph_rows(analysis.pyaging)
    if len(result) != expected_rows:
        raise RuntimeError(f"PH table must contain {expected_rows} rows, found {len(result)}")
    expected_keys = set(scope)
    observed_keys = set(result[["dataset", "clock"]].itertuples(index=False, name=None))
    if observed_keys != expected_keys:
        raise RuntimeError("PH table must contain the exact declared dataset-clock keys")
    if result.duplicated(["dataset", "clock", "score_state"]).any():
        raise RuntimeError("PH table contains duplicate frame-state keys")
    require_declared_modalities(
        result, message="PH table modality must match its frame declaration", scope=scope
    )
    _validate_ph_result_coherence(result)
    estimable = result["ph_p"].notna().to_numpy()
    adjusted = multipletests(result["ph_p"].fillna(1.0), method="fdr_bh")[1]
    result["q_p"] = np.where(estimable, adjusted, np.nan)
    result["multiplicity_planned_n"] = expected_rows
    result["multiplicity_estimable_n"] = int(estimable.sum())
    result["multiplicity_failed_n"] = int((~estimable).sum())
    result["multiplicity_adjustment_policy"] = ED8_ADJUSTMENT_POLICY
    source = (
        result.rename(columns={"primary_endpoint": "endpoint"})
        .loc[:, ED8_PH_COLUMNS]
        .copy(deep=True)
    )
    return result, validate_ph_source(source, frame_keys=tuple(scope))
