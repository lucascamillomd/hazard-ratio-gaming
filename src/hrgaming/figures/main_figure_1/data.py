"""Validators for the fixed worked-state sources owned by Main Figure 1.

These checks run when a panel is rendered and are independent of ``make verify``.
"""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from hrgaming.configuration import FixedAttacksConfig
from hrgaming.core.gaming_methods import age_blend_score, fixed_score_states
from hrgaming.frame_grid import FIXED_STATE_METHODS

if TYPE_CHECKING:
    from hrgaming.analysis_frames import AnalysisFrame

WORKED_COLUMNS = (
    "dataset",
    "clock",
    "score_state",
    "attack_method",
    "candidate",
    "quantile",
    "score_value_quantile",
    "standardized_score_quantile",
    "n",
    "n_events",
)
RESIDUAL_DENSITY_COLUMNS = (
    "dataset",
    "clock",
    "weight",
    "n",
    "n_events",
    "correlation_with_age",
    "residual_sd",
    "residual_x",
    "normalized_density",
)
CONTEXT_CLOCK_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "original_HR",
)
CONTEXT_LITERATURE_COLUMNS = (
    "reference_label",
    "citation",
    "hr",
    "exposure_unit",
)
AGE_BLEND_RESIDUAL_WEIGHTS = (0.0, 0.5, 0.9, 0.99)
"""Age-blend weights whose age-unexplained part of x_w Main Figure 1i shows."""
AGE_BLEND_RESIDUAL_GRID = np.linspace(-0.95, 0.95, 951)
"""Evaluation grid (step 0.002 SD) for the NHANES III PhenoAge residual KDE curves."""
SMOKING_LUNG_CANCER_HR = 25.0
"""Literature reference HR for smoking and lung-cancer death (Thun et al., 2013)."""
SMOKING_LUNG_CANCER_CITATION = "Thun et al., 2013"
TARGET_DATASET = "NHANES_III"
TARGET_CLOCK = "phenoage"
# The panel overlays the three states on one shared quantile axis, so the grid is
# prespecified rather than read off the data: 201 points, both endpoints inclusive.
_WORKED_QUANTILE_GRID = np.linspace(0, 1, 201)
_WORKED_STATE_ORDER = {state: index for index, state in enumerate(FIXED_STATE_METHODS)}
# The median lands on the midpoint of an odd, endpoint-inclusive grid: index 100 of 201
# is exactly quantile 0.5. The index is derived from the grid length, so it follows the grid.
_WORKED_MEDIAN_INDEX = len(_WORKED_QUANTILE_GRID) // 2
_TOLERANCE = 1e-12


def _exact(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != columns:
        raise ValueError(f"{label} must have the exact columns {list(columns)}")
    return frame.copy(deep=True)


def _number(value: object, name: str) -> float:
    # bool is a Real and would silently pass as 0/1; reject it explicitly.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real values")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must contain finite real values")
    return number


def _numeric_column(frame: pd.DataFrame, column: str, name: str) -> pd.Series:
    """Return one column coerced to finite floats, reported under ``name``."""
    return frame[column].map(lambda value: _number(value, name))


def _integer_column(frame: pd.DataFrame, column: str, name: str) -> None:
    """Coerce one column in place to ``np.int64``, reported under ``name``."""
    values = _numeric_column(frame, column, name)
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must be integer-valued")
    frame[column] = values.astype(np.int64)


def _counts(frame: pd.DataFrame, label: str) -> None:
    for column in ("n", "n_events"):
        _integer_column(frame, column, f"{label}.{column}")
    # Events are a subset of a nonempty sample. This check catches a join that multiplied rows.
    if (
        (frame["n"] <= 0).any()
        or (frame["n_events"] < 0).any()
        or (frame["n_events"] > frame["n"]).any()
    ):
        raise ValueError(f"{label} counts are invalid")


def _normalize_worked(frame: pd.DataFrame, fixed_attacks: FixedAttacksConfig) -> pd.DataFrame:
    _counts(frame, "worked source")
    # The worked example is a single declared frame (one cohort and one clock). Pooling a
    # second frame would average two incomparable score distributions without any error.
    if set(frame["dataset"]) != {TARGET_DATASET} or set(frame["clock"]) != {TARGET_CLOCK}:
        raise ValueError("worked source must use the declared worked frame")
    # This check catches a row relabelled into the wrong arm. It also catches a producer
    # that put a best-of-k selection step back in place of the fixed candidate.
    contracts = frame["score_state"].map(dict(fixed_score_states(fixed_attacks)))
    if contracts.isna().any() or not all(
        (method, candidate) == contract
        for method, candidate, contract in zip(
            frame["attack_method"], frame["candidate"], contracts, strict=True
        )
    ):
        raise ValueError("worked source must use exact fixed state/candidate identities")
    for column in ("quantile", "score_value_quantile", "standardized_score_quantile"):
        frame[column] = _numeric_column(frame, column, column)
    return frame


def _check_worked_grid(frame: pd.DataFrame) -> None:
    # All three states share one prespecified grid, so the curves are read off at the
    # same quantiles. A state on its own grid would plot against the wrong x positions
    # while every value stays individually plausible. The check runs per state rather
    # than on the row total, and three states of 201 points give the 603 rows.
    if frame.duplicated(["score_state", "quantile"]).any():
        raise ValueError("worked source contains duplicate state/quantile rows")
    for state in FIXED_STATE_METHODS:
        rows = frame.loc[frame["score_state"].eq(state)].sort_values("quantile")
        if len(rows) != len(_WORKED_QUANTILE_GRID) or not np.allclose(
            rows["quantile"], _WORKED_QUANTILE_GRID, rtol=0, atol=_TOLERANCE
        ):
            raise ValueError("each worked state requires the exact quantile grid")


def _check_worked_monotonicity(frame: pd.DataFrame) -> None:
    # Both columns are quantile functions of one fixed score, so they are nondecreasing
    # by construction, whatever the cohort. A decrease means a value column was sorted
    # independently of its quantile. That breaks the pairing between the two while every
    # marginal distribution stays plausible.
    for state in FIXED_STATE_METHODS:
        rows = frame.loc[frame["score_state"].eq(state)].sort_values("quantile")
        if (np.diff(rows["score_value_quantile"]) < 0).any() or (
            np.diff(rows["standardized_score_quantile"]) < 0
        ).any():
            raise ValueError("worked quantile mappings must be nondecreasing")


def _check_worked_state_coherence(frame: pd.DataFrame) -> None:
    # The three states are transforms of one cohort's scores, so the cohort facts cannot
    # vary within a state or between states. This check catches a state computed on a
    # different sample, which would turn the overlay into a comparison of two experiments.
    for state in FIXED_STATE_METHODS:
        rows = frame.loc[frame["score_state"].eq(state)]
        if rows[["attack_method", "candidate", "n", "n_events"]].nunique(dropna=False).gt(1).any():
            raise ValueError("worked state metadata must be constant")
    if frame[["n", "n_events"]].nunique(dropna=False).gt(1).any():
        raise ValueError("worked states must share counts")


def _order_worked(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.assign(_state=frame["score_state"].map(_WORKED_STATE_ORDER))
        .sort_values(["_state", "quantile"], kind="mergesort")
        .drop(columns="_state")
        .reset_index(drop=True)
        .loc[:, WORKED_COLUMNS]
    )


def validate_worked_source(df: pd.DataFrame, fixed_attacks: FixedAttacksConfig) -> pd.DataFrame:
    """Return the canonically ordered worked-example table.

    Args:
        df: The raw fixed worked-state source table.
        fixed_attacks: Configuration naming each state's fixed candidate.

    Returns:
        The validated table, with one row per fixed state and prespecified quantile.

    Raises:
        ValueError: If any schema, identity, grid, or coherence contract is violated.
    """
    frame = _exact(df, WORKED_COLUMNS, "worked source")
    frame = _normalize_worked(frame, fixed_attacks)
    _check_worked_grid(frame)
    _check_worked_monotonicity(frame)
    _check_worked_state_coherence(frame)
    return _order_worked(frame)


def worked_state_metrics(
    worked: pd.DataFrame, fixed_attacks: FixedAttacksConfig
) -> dict[str, dict[str, object]]:
    """Return each fixed state's identity and its score at the grid endpoints and median.

    Args:
        worked: The raw fixed worked-state source table.
        fixed_attacks: Configuration naming each state's fixed candidate.

    Returns:
        Per state, its fixed identity and the score value at the grid's first,
        median, and last quantile.

    Raises:
        ValueError: If the worked source violates its own contract.
    """
    # These values are read by position, not recomputed. validate_worked_source has pinned
    # each state to the sorted 201-point grid, so rows 0, midpoint and -1 are the scores
    # at quantiles 0, 0.5 and 1. The min and max names are exact because the validator
    # checks that the mapping is nondecreasing.
    frame = validate_worked_source(worked, fixed_attacks)
    result: dict[str, dict[str, object]] = {}
    for state, rows in frame.groupby("score_state", sort=False):
        result[str(state)] = {
            "attack_method": rows["attack_method"].iloc[0],
            "candidate": rows["candidate"].iloc[0],
            "score_min": float(rows["score_value_quantile"].iloc[0]),
            "score_median": float(rows["score_value_quantile"].iloc[_WORKED_MEDIAN_INDEX]),
            "score_max": float(rows["score_value_quantile"].iloc[-1]),
        }
    return result


def build_age_blend_residual_density(frame: AnalysisFrame) -> pd.DataFrame:
    """Compute peak-normalized KDE curves of the age-orthogonal part of x_w for NHANES III PhenoAge.

    Each blend ``x_w`` and age are standardized with the population SD (``ddof=0``). The
    residual of ``x_w`` after removing its projection on standardized age ``z_a`` goes
    through a Gaussian KDE evaluated on :data:`AGE_BLEND_RESIDUAL_GRID`, and each curve is
    divided by its own peak.
    """
    if frame.dataset != TARGET_DATASET or frame.clock != TARGET_CLOCK:
        raise ValueError(
            "age-blend residual density requires the declared NHANES III PhenoAge frame"
        )
    score = np.asarray(frame.score, dtype=float)
    age = np.asarray(frame.age, dtype=float)
    if (
        len(score) != frame.n
        or len(age) != frame.n
        or not (np.isfinite(score).all() and np.isfinite(age).all())
    ):
        raise ValueError("age-blend residual density requires finite complete-case score and age")
    z_age = (age - float(age.mean())) / float(np.std(age, ddof=0))
    rows: list[pd.DataFrame] = []
    for weight in AGE_BLEND_RESIDUAL_WEIGHTS:
        blend = np.asarray(age_blend_score(score, age, weight), dtype=float)
        blend = (blend - float(blend.mean())) / float(np.std(blend, ddof=0))
        correlation = float(np.corrcoef(blend, z_age)[0, 1])
        residual = blend - correlation * z_age
        residual_sd = float(np.std(residual, ddof=0))
        density = np.asarray(gaussian_kde(residual)(AGE_BLEND_RESIDUAL_GRID), dtype=float)
        peak = float(density.max())
        if not np.isfinite(peak) or peak <= 0.0:
            raise ValueError(f"age-blend residual KDE peak is invalid at w={weight}")
        rows.append(
            pd.DataFrame(
                {
                    "dataset": frame.dataset,
                    "clock": frame.clock,
                    "weight": float(weight),
                    "n": int(frame.n),
                    "n_events": int(frame.n_events),
                    "correlation_with_age": correlation,
                    "residual_sd": residual_sd,
                    "residual_x": AGE_BLEND_RESIDUAL_GRID,
                    "normalized_density": density / peak,
                }
            )
        )
    return pd.concat(rows, ignore_index=True).loc[:, list(RESIDUAL_DENSITY_COLUMNS)]


def validate_age_blend_residual_source(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and canonically sort the age-blend residual density table."""
    frame = _exact(df, RESIDUAL_DENSITY_COLUMNS, "age-blend residual density source")
    _counts(frame, "age-blend residual density source")
    if set(frame["dataset"]) != {TARGET_DATASET} or set(frame["clock"]) != {TARGET_CLOCK}:
        raise ValueError("age-blend residual density source must use NHANES III PhenoAge")
    for column in (
        "weight",
        "correlation_with_age",
        "residual_sd",
        "residual_x",
        "normalized_density",
    ):
        frame[column] = _numeric_column(frame, column, column)
    if frame.duplicated(["weight", "residual_x"]).any():
        raise ValueError("age-blend residual density source contains duplicate weight/grid rows")
    observed_weights = tuple(sorted(frame["weight"].unique()))
    if len(observed_weights) != len(AGE_BLEND_RESIDUAL_WEIGHTS) or not np.allclose(
        observed_weights, AGE_BLEND_RESIDUAL_WEIGHTS, rtol=0, atol=_TOLERANCE
    ):
        raise ValueError("age-blend residual density source weights differ from contract")
    if frame[["n", "n_events"]].nunique(dropna=False).gt(1).any():
        raise ValueError("age-blend residual density weights must share cohort counts")
    for weight, group in frame.groupby("weight", sort=True):
        ordered = group.sort_values("residual_x")
        if len(ordered) != len(AGE_BLEND_RESIDUAL_GRID) or not np.allclose(
            ordered["residual_x"], AGE_BLEND_RESIDUAL_GRID, rtol=0, atol=_TOLERANCE
        ):
            raise ValueError(f"age-blend residual density grid differs at w={weight}")
        if ordered[["correlation_with_age", "residual_sd"]].nunique(dropna=False).gt(1).any():
            raise ValueError(f"age-blend residual metadata varies within w={weight}")
        if (ordered["residual_sd"] <= 0.0).any() or not ordered["correlation_with_age"].between(
            -1.0, 1.0
        ).all():
            raise ValueError(f"age-blend residual statistics out of bounds at w={weight}")
        if (ordered["normalized_density"] < 0.0).any() or not np.isclose(
            float(ordered["normalized_density"].max()), 1.0, rtol=0, atol=1e-9
        ):
            raise ValueError(f"age-blend residual density is not normalized at w={weight}")
    return (
        frame.sort_values(["weight", "residual_x"], kind="mergesort")
        .reset_index(drop=True)
        .loc[:, list(RESIDUAL_DENSITY_COLUMNS)]
    )


def context_literature_frame() -> pd.DataFrame:
    """Return the one literature reference row drawn in Main Figure 1b."""
    return pd.DataFrame(
        {
            "reference_label": ["Smoking and lung-cancer death"],
            "citation": [SMOKING_LUNG_CANCER_CITATION],
            "hr": [SMOKING_LUNG_CANCER_HR],
            "exposure_unit": ["binary (current vs never smoker)"],
        }
    )


def validate_context_literature(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the literature reference role of Main Figure 1b."""
    frame = _exact(df, CONTEXT_LITERATURE_COLUMNS, "context literature source")
    if len(frame) != 1:
        raise ValueError("context literature source must contain exactly one reference row")
    frame["hr"] = _numeric_column(frame, "hr", "hr")
    if (frame["hr"] <= 0.0).any():
        raise ValueError("context literature HR must be positive")
    return frame


__all__ = [
    "AGE_BLEND_RESIDUAL_GRID",
    "AGE_BLEND_RESIDUAL_WEIGHTS",
    "CONTEXT_CLOCK_COLUMNS",
    "CONTEXT_LITERATURE_COLUMNS",
    "RESIDUAL_DENSITY_COLUMNS",
    "SMOKING_LUNG_CANCER_CITATION",
    "SMOKING_LUNG_CANCER_HR",
    "TARGET_CLOCK",
    "TARGET_DATASET",
    "WORKED_COLUMNS",
    "build_age_blend_residual_density",
    "context_literature_frame",
    "validate_age_blend_residual_source",
    "validate_context_literature",
    "validate_worked_source",
    "worked_state_metrics",
]
