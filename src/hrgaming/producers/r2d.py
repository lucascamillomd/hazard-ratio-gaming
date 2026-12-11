"""Compute score-only Royston-Sauerbrei D and R2_D for fixed attacks and dose sweeps.

Scores are ranked within each frame's complete-case population. Iterated log1p can merge distinct
floating-point scores, so each monotone dose must reproduce the original Blom scores exactly. The
rows include the frame's null floor and age-only reference.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame, frame_modalities
from hrgaming.configuration import (
    AnalysisConfig,
    CoxFitConfig,
    FixedAttacksConfig,
    PyagingConfig,
)
from hrgaming.core.gaming_methods import (
    age_blend_score,
    apply_fixed_attacks,
    fixed_score_states,
    fixed_state_dose,
)
from hrgaming.core.r2d import R2D_FIT_STATUSES, RoystonD, blom_scores, null_floor, royston_d
from hrgaming.core.transforms import iter_log1p
from hrgaming.frame_grid import require_declared_modalities
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import REPOSITORY_TABLES, require_repository_destination

R2D_RESULT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "n",
    "n_events",
    "state_kind",
    "method",
    "dose",
    "dose_label",
    "D",
    "R2_D",
    "signed_R2_D",
    "null_floor",
    "D_age",
    "R2_D_age",
    "fit_status",
    "convergence",
    "weak_identification",
)
R2D_UNIQUE_KEYS = ("dataset", "clock", "state_kind", "method", "dose")
_LOG1P_LABEL = "log1p iterations"
_BLEND_LABEL = "age-blend weight w"


class SweepDoses(Protocol):
    """Interface for the two Stage 04 dose grids."""

    @property
    def log1p_doses(self) -> tuple[int, ...]:
        """Return the log1p iteration counts in order."""
        ...

    @property
    def age_blend_doses(self) -> tuple[float, ...]:
        """Return the age-blend weights in [0, 1), in order."""
        ...


def _fixed_states(fixed_attacks: FixedAttacksConfig) -> tuple[tuple[str, str, float, str], ...]:
    """Return ``(state, method, dose, dose_label)`` for each fixed state, in grid order."""
    states = fixed_score_states(fixed_attacks)
    return tuple(
        (state, method, fixed_state_dose(method, candidate)[1], candidate)
        for state, (method, candidate) in states.items()
    )


def _require_rank_invariant(
    reference: np.ndarray, transformed: np.ndarray, frame: AnalysisFrame, state: str
) -> None:
    """Reject a monotone transformation that changes the original ranks."""
    if not np.array_equal(blom_scores(transformed), reference):
        raise ValueError(
            f"{frame.dataset} / {frame.clock}: {state} changes the score ranks; the "
            "monotone R2_D state would not be rank-invariant"
        )


def r2d_frame_rows(
    frame: AnalysisFrame,
    *,
    fixed_attacks: FixedAttacksConfig,
    sweeps: SweepDoses,
    cox_fit: CoxFitConfig,
) -> list[dict[str, object]]:
    """Return one D / R2_D row per fixed state and sweep dose of one frame.

    Args:
        frame: Final complete-case analysis frame; its arrays are the ranked population.
        fixed_attacks: Configured fixed monotone variant and age-blend weight.
        sweeps: The log1p and age-blend dose grids.
        cox_fit: Immutable Cox fit configuration.

    Returns:
        Rows in ``R2D_RESULT_COLUMNS`` order: the fixed states (original, monotone,
        age blend), then every log1p dose, then every age-blend dose.

    Raises:
        ValueError: If a monotone state changes the score ranks, or a fit's population
            differs from the frame's own counts.
    """
    score = np.asarray(frame.score, dtype=float)
    time = np.asarray(frame.time, dtype=float)
    event = np.asarray(frame.event, dtype=float)
    age = np.asarray(frame.age, dtype=float)
    if not score.size == time.size == event.size == age.size == frame.n:
        raise ValueError(f"{frame.dataset} / {frame.clock}: frame arrays differ from its n")
    reference_ranks = blom_scores(score)
    age_reference = royston_d(age, time, event, cox_fit=cox_fit)
    floor = null_floor(frame.n_events)
    fixed = apply_fixed_attacks(score, age, fixed_attacks)

    states: list[tuple[str, str, float, str, np.ndarray]] = []
    for state, method, dose, label in _fixed_states(fixed_attacks):
        values = fixed[state]
        if method == "monotone":
            _require_rank_invariant(reference_ranks, values, frame, f"{method} {label}")
        states.append(("fixed", method, dose, label, values))
    for dose in sweeps.log1p_doses:
        values = iter_log1p(score, dose) if dose > 0 else score
        _require_rank_invariant(reference_ranks, values, frame, f"log1p dose {dose:g}")
        states.append(("sweep", "log1p", float(dose), _LOG1P_LABEL, values))
    for dose in sweeps.age_blend_doses:
        values = age_blend_score(score, age, dose)
        states.append(("sweep", "age_blend", float(dose), _BLEND_LABEL, values))

    rows: list[dict[str, object]] = []
    for state_kind, method, dose, label, values in states:
        estimate: RoystonD = royston_d(values, time, event, cox_fit=cox_fit)
        if estimate["n"] != frame.n or estimate["n_events"] != frame.n_events:
            raise ValueError(
                f"{frame.dataset} / {frame.clock}: {method} dose {dose:g} fitted "
                f"n={estimate['n']}, events={estimate['n_events']}, not the frame's "
                f"n={frame.n}, events={frame.n_events}"
            )
        rows.append(
            {
                "dataset": frame.dataset,
                "modality": frame.modality,
                "clock": frame.clock,
                "n": frame.n,
                "n_events": frame.n_events,
                "state_kind": state_kind,
                "method": method,
                "dose": dose,
                "dose_label": label,
                "D": estimate["D"],
                "R2_D": estimate["R2_D"],
                "signed_R2_D": estimate["signed_R2_D"],
                "null_floor": floor,
                "D_age": age_reference["D"],
                "R2_D_age": age_reference["R2_D"],
                "fit_status": estimate["fit_status"],
                "convergence": estimate["convergence"],
                "weak_identification": estimate["weak_identification"],
            }
        )
    return rows


def declared_state_grid(
    fixed_attacks: FixedAttacksConfig, sweeps: SweepDoses
) -> tuple[tuple[str, str, float], ...]:
    """Return the declared within-frame ``(state_kind, method, dose)`` grid, in order."""
    states = [
        ("fixed", method, dose) for _state, method, dose, _label in _fixed_states(fixed_attacks)
    ]
    states += [("sweep", "log1p", float(dose)) for dose in sweeps.log1p_doses]
    states += [("sweep", "age_blend", float(dose)) for dose in sweeps.age_blend_doses]
    return tuple(states)


def _expected_keys(
    pyaging: PyagingConfig, fixed_attacks: FixedAttacksConfig, sweeps: SweepDoses
) -> set[tuple[str, str, str, str, float]]:
    """Return the exact declared (dataset, clock, state_kind, method, dose) grid."""
    return {
        (dataset, clock, kind, method, dose)
        for dataset, clock in frame_modalities(pyaging)
        for kind, method, dose in declared_state_grid(fixed_attacks, sweeps)
    }


def _validate_declared_scope(rows: pd.DataFrame, analysis: AnalysisConfig) -> None:
    """Require the exact declared frame-by-state grid, statuses and modalities."""
    expected = _expected_keys(analysis.pyaging, analysis.fixed_attacks, analysis.sweeps)
    keys = list(R2D_UNIQUE_KEYS)
    actual = set(rows[keys].itertuples(index=False, name=None))
    if rows.duplicated(keys).any() or actual != expected:
        raise RuntimeError("r2d results must contain the exact declared frame-state-dose grid")
    statuses = rows["fit_status"]
    if not statuses.isin(R2D_FIT_STATUSES).all():
        raise RuntimeError("r2d results carry an undeclared fit status")
    if rows.loc[statuses.eq("ok"), ["D", "R2_D", "signed_R2_D"]].isna().any(axis=None):
        raise RuntimeError("r2d results with fit_status ok must have finite D and R2_D")
    require_declared_modalities(
        rows,
        message="r2d result modality must match its frame declaration",
        scope=frame_modalities(analysis.pyaging),
    )


def serialize_r2d_results(
    rows: pd.DataFrame, *, analysis: AnalysisConfig, tables_dir: Path = REPOSITORY_TABLES
) -> dict[Path, bytes]:
    """Return the validated canonical r2d_results.csv payload without publishing it."""
    _validate_declared_scope(rows, analysis)
    payload = dataframe_csv_bytes(
        rows,
        index=False,
        expected_columns=R2D_RESULT_COLUMNS,
        unique_keys=R2D_UNIQUE_KEYS,
    )
    return {require_repository_destination(tables_dir) / "r2d_results.csv": payload}


def write_r2d_results(
    rows: pd.DataFrame, *, analysis: AnalysisConfig, tables_dir: Path = REPOSITORY_TABLES
) -> Path:
    """Validate, serialize, reopen, and publish the R2_D table.

    Args:
        rows: Result rows for the declared frame-by-state grid.
        analysis: Fixed attacks, sweep doses and frame scope.
        tables_dir: Existing directory that receives the canonical CSV.

    Returns:
        The published CSV path.

    Raises:
        RuntimeError: If the declared grid is incomplete, duplicated or malformed.
        ValueError: If the serialized CSV violates its row, column, or key contract.
    """
    return publish_bytes(serialize_r2d_results(rows, analysis=analysis, tables_dir=tables_dir))[0]


def calculate_r2d_results(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> pd.DataFrame:
    """Calculate and validate every declared frame-by-state D and R2_D row."""
    result = pd.DataFrame(
        [
            row
            for frame in frames
            for row in r2d_frame_rows(
                frame,
                fixed_attacks=analysis.fixed_attacks,
                sweeps=analysis.sweeps,
                cox_fit=analysis.cox_fit,
            )
        ],
        columns=pd.Index(R2D_RESULT_COLUMNS),
    )
    _validate_declared_scope(result, analysis)
    return result
