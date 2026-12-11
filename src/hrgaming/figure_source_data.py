#!/usr/bin/env python3
"""Build the source tables behind the Main and Extended Data figures.

The module reshapes the current analysis tables, which cover every publication frame,
in-repository and external. It also reconstructs the audited NHANES III worked example
and the age-residualized fits from the in-repository complete-case frames. An external
frame contributes age-residualized fits only when its delivery includes them.
Importing the module does not load data, fit models, create directories or write files.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.exceptions import ConvergenceWarning

from hrgaming.analysis_frames import (
    AnalysisFrame,
    declared_frame_modalities,
    require_repository_scope,
)
from hrgaming.configuration import AnalysisConfig, FixedAttacksConfig
from hrgaming.core.gaming_methods import (
    fixed_attack_labels,
    method_age_blend,
    method_monotone,
)
from hrgaming.core.hr_metrics import NUMERICAL_ESTIMATOR
from hrgaming.external_frames import external_rows
from hrgaming.figures.atomic_data import serialize_atomic_figure_payloads
from hrgaming.figures.common.registry import publication_part_registry
from hrgaming.figures.common.source_data import (
    build_dose_summary,
    build_effect_points,
    build_interval_source,
    build_r2d_dose_summary,
    build_r2d_effect_points,
    build_robust_summary,
)
from hrgaming.figures.estimator_comparison import (
    COMPARISON_COLUMNS,
    build_estimator_comparison,
    comparison_frame_keys,
)
from hrgaming.figures.extended_data_figure_3.data import (
    R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_DETAIL_FILENAME,
    R2D_DOSE_SUMMARY_COLUMNS,
    R2D_DOSE_SUMMARY_FILENAME,
    R2D_EFFECT_COLUMNS,
    R2D_EFFECTS_FILENAME,
)
from hrgaming.figures.extended_data_figure_5.data import (
    KNOWN_HR_COLUMNS,
    KNOWN_HR_FILENAME,
    KNOWN_HR_UNIQUE_KEYS,
    build_known_hr_source,
    require_known_hr_design,
)
from hrgaming.figures.extended_data_figure_6.source_builder import (
    AGE_RESIDUALIZATION_COLUMNS,
    build_age_residualization_source,
    canonical_frame_state_order,
)
from hrgaming.figures.main_figure_1.data import (
    AGE_BLEND_RESIDUAL_GRID,
    AGE_BLEND_RESIDUAL_WEIGHTS,
    RESIDUAL_DENSITY_COLUMNS,
    build_age_blend_residual_density,
    validate_age_blend_residual_source,
)
from hrgaming.figures.main_figure_2.data import (
    EFFECTS_SOURCE_COLUMNS,
    ORIGINAL_CONVERGENCE_COLUMN,
    ORIGINAL_CONVERGENCE_VALUES,
)
from hrgaming.figures.main_figure_2.illustration import (
    ILLUSTRATION_COLUMNS,
    transform_illustration_data,
    validate_illustration_source,
)
from hrgaming.frame_grid import FIXED_ATTACK_METHODS, FIXED_STATE_GRID, validate_declared_frame_grid
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import FIGURE_DATA, FIGURE_INTERMEDIATES
from hrgaming.selected_states import score_states
from hrgaming.sensitivity.robust_validation import ROBUST_VALIDATION_COLUMNS
from hrgaming.source_data_contracts import require_source_data_producer

SOURCE_FILENAMES = (
    "main_figure_1_worked_example.csv",
    "main_figure_1_age_blend_residual.csv",
    "extended_data_figure_1_candidate_grid.csv",
    "main_figure_2_effects.csv",
    "main_figure_2_robust_summary.csv",
    "main_figure_2_robust_schematic.csv",
    "extended_data_figure_2_dose_detail.csv",
    "extended_data_figure_2_dose_summary.csv",
    "extended_data_figure_7_intervals.csv",
    "extended_data_figure_6_estimator_comparison.csv",
    R2D_DOSE_DETAIL_FILENAME,
    R2D_DOSE_SUMMARY_FILENAME,
    R2D_EFFECTS_FILENAME,
    KNOWN_HR_FILENAME,
)
INPUT_FILENAMES = {
    "all_gaming_results": "all_gaming_results.csv",
    "gaming_sweeps": "gaming_sweeps.csv",
    "forest_hr_ci": "forest_hr_ci.csv",
    "robust_validation": "robust_validation.csv",
    "r2d_results": "r2d_results.csv",
    "known_hr_summary": "known_hr_simulation_summary.csv",
    "known_hr_truth": "known_hr_simulation_truth.csv",
}
_CURRENT_UNIQUE_CONTRACTS = {
    "main_figure_1_worked_example.csv": ("score_state", "quantile"),
    "main_figure_1_age_blend_residual.csv": ("weight", "residual_x"),
    "extended_data_figure_1_candidate_grid.csv": ("dataset", "clock", "method", "candidate"),
    "main_figure_2_effects.csv": ("dataset", "clock", "method"),
    "main_figure_2_robust_summary.csv": ("dataset", "clock", "score_state"),
    "main_figure_2_robust_schematic.csv": ("subject_index", "record_type", "level"),
    "extended_data_figure_2_dose_detail.csv": ("dataset", "clock", "method", "dose"),
    "extended_data_figure_2_dose_summary.csv": ("modality", "method", "dose"),
    "extended_data_figure_7_intervals.csv": ("dataset", "clock", "score_state"),
    "extended_data_figure_6_estimator_comparison.csv": (
        "dataset",
        "clock",
        "score_state",
        "estimator",
    ),
    R2D_DOSE_DETAIL_FILENAME: ("dataset", "clock", "method", "dose"),
    R2D_DOSE_SUMMARY_FILENAME: ("modality", "method", "dose"),
    R2D_EFFECTS_FILENAME: ("dataset", "clock", "method"),
    KNOWN_HR_FILENAME: KNOWN_HR_UNIQUE_KEYS,
}
_TARGET_DATASET = "NHANES_III"
_TARGET_CLOCK = "phenoage"
_TARGET_N = 17_014
_TARGET_EVENTS = 7_551
_WORKED_COLUMNS = (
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
_GRID_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "method",
    "candidate",
    "HR",
    "HR_status",
    "CI_low",
    "CI_high",
    "p",
    "C",
    "fit_status",
    "fit_error",
    "grid_role",
    "hr_estimator",
)
# Both exploratory grids call ``standardized_hr``, so every candidate row comes from a
# numerical Newton solve. Recording that estimator (with the label imported from the
# estimator module) keeps readers from taking this table as a second value of the
# analytically derived age-blend HR in the primary tables. The comment in
# audit_current_worked_example explains why the two values differ.
_GRID_HR_ESTIMATOR = NUMERICAL_ESTIMATOR
_FIXED_ATTACK_COUNT = 2
_FIXED_STATE_COUNT = 3
_EFFECT_GRID = tuple((method,) for method in FIXED_ATTACK_METHODS)


def _publication_scope(analysis: AnalysisConfig) -> Mapping[tuple[str, str], str]:
    """Return the publication frame inventory after binding the in-repository contract."""
    require_repository_scope(analysis.pyaging)
    return declared_frame_modalities()


def age_residualization_rows(frames: Iterable[AnalysisFrame], analysis: AnalysisConfig):
    """Fit the in-repository frames' age-residualized states and add the delivered external ones.

    An external frame whose delivery lacks age-residualized fits contributes no rows, so
    the three-estimator comparison covers the frames in :func:`comparison_frame_keys`.
    """
    fitted = build_age_residualization_source(frames, analysis)
    delivered = external_rows(
        "age_residualization", columns=AGE_RESIDUALIZATION_COLUMNS, endpoint_column="endpoint"
    )
    if delivered is None:
        return fitted
    return canonical_frame_state_order(pd.concat([fitted, delivered], ignore_index=True))


def _expected_current_rows(frame_count: int) -> dict[str, int]:
    """Return each source table's row count for ``frame_count`` declared frames."""
    return {
        "main_figure_1_worked_example.csv": 0,  # set later from analysis.figure_data
        "main_figure_1_age_blend_residual.csv": (
            len(AGE_BLEND_RESIDUAL_WEIGHTS) * len(AGE_BLEND_RESIDUAL_GRID)
        ),
        "extended_data_figure_1_candidate_grid.csv": 0,  # set later from analysis.sweeps
        "main_figure_2_effects.csv": frame_count * _FIXED_ATTACK_COUNT,
        "main_figure_2_robust_summary.csv": frame_count * _FIXED_STATE_COUNT,
        "main_figure_2_robust_schematic.csv": 0,  # set later from the validated schematic
        "extended_data_figure_2_dose_detail.csv": 0,  # set later from analysis.sweeps
        "extended_data_figure_2_dose_summary.csv": 0,  # set later from analysis.sweeps
        "extended_data_figure_7_intervals.csv": frame_count * _FIXED_STATE_COUNT,
        "extended_data_figure_6_estimator_comparison.csv": len(comparison_frame_keys()) * 2 * 3,
        R2D_DOSE_DETAIL_FILENAME: 0,  # set later from analysis.sweeps
        R2D_DOSE_SUMMARY_FILENAME: 0,  # set later from analysis.sweeps
        R2D_EFFECTS_FILENAME: frame_count * _FIXED_ATTACK_COUNT,
        KNOWN_HR_FILENAME: 0,  # set later after checking the simulation design
    }


_PROHIBITED_POOLING_FIELDS = ("pooled", "fixed_effect", "random_effect", "i2")
# Maps each fixed-state source to the column that names its attack method. A value of
# None would mean every row is the age blend; no current source uses it. The candidate
# grid is the exploratory sweep, not a fixed-state source.
_FIXED_LABEL_METHOD_COLUMNS: dict[str, str | None] = {
    "main_figure_1_worked_example.csv": "attack_method",
    "main_figure_2_effects.csv": "method",
    "main_figure_2_robust_summary.csv": "attack_method",
    "extended_data_figure_7_intervals.csv": "method",
    "extended_data_figure_6_estimator_comparison.csv": "attack_method",
    "extended_data_figure_8_ph.csv": "attack_method",
    R2D_EFFECTS_FILENAME: "method",
}
_EXPLORATORY_CANDIDATE_SOURCES = frozenset({"extended_data_figure_1_candidate_grid.csv"})
_SOURCE_SORT_KEYS = {
    "main_figure_1_worked_example.csv": ["dataset", "clock", "score_state", "quantile"],
    "main_figure_1_age_blend_residual.csv": ["weight", "residual_x"],
    "extended_data_figure_1_candidate_grid.csv": ["dataset", "clock", "method", "candidate"],
    "main_figure_2_effects.csv": ["dataset", "clock", "method"],
    "main_figure_2_robust_summary.csv": ["dataset", "clock", "score_state"],
    "main_figure_2_robust_schematic.csv": ["subject_index", "record_type", "level"],
    "extended_data_figure_2_dose_detail.csv": ["dataset", "method", "dose"],
    "extended_data_figure_2_dose_summary.csv": ["modality", "method", "dose"],
    "extended_data_figure_7_intervals.csv": ["dataset", "clock", "score_state"],
    "extended_data_figure_6_estimator_comparison.csv": [
        "dataset",
        "clock",
        "score_state",
        "estimator",
    ],
    R2D_DOSE_DETAIL_FILENAME: ["dataset", "clock", "method", "dose"],
    R2D_DOSE_SUMMARY_FILENAME: ["modality", "method", "dose"],
    R2D_EFFECTS_FILENAME: ["dataset", "clock", "method"],
    KNOWN_HR_FILENAME: list(KNOWN_HR_UNIQUE_KEYS),
}
_SOURCE_COLUMNS = {
    "main_figure_2_robust_schematic.csv": ILLUSTRATION_COLUMNS,
    "main_figure_1_worked_example.csv": _WORKED_COLUMNS,
    "main_figure_1_age_blend_residual.csv": RESIDUAL_DENSITY_COLUMNS,
    "extended_data_figure_1_candidate_grid.csv": _GRID_COLUMNS,
    # The effect columns plus the original-score Standard fit status, which the Main
    # Figure 2 standard-versus-robust rings read. build_main_figure_2_effects requires it.
    "main_figure_2_effects.csv": EFFECTS_SOURCE_COLUMNS,
    "main_figure_2_robust_summary.csv": ROBUST_VALIDATION_COLUMNS,
    "extended_data_figure_2_dose_detail.csv": (
        "dataset",
        "modality",
        "clock",
        "method",
        "dose",
        "dose_label",
        "hr_estimator",
        "HR",
        "p",
        "C",
        "fit_status",
        "fit_error",
    ),
    "extended_data_figure_2_dose_summary.csv": (
        "modality",
        "method",
        "dose",
        "dose_label",
        "hr_estimator",
        "n_total",
        "n_estimable",
        "n_nonestimable",
        "HR_q25",
        "HR_median",
        "HR_q75",
        "C_q25",
        "C_median",
        "C_q75",
    ),
    "extended_data_figure_7_intervals.csv": (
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
    ),
    "extended_data_figure_6_estimator_comparison.csv": COMPARISON_COLUMNS,
    R2D_DOSE_DETAIL_FILENAME: R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_SUMMARY_FILENAME: R2D_DOSE_SUMMARY_COLUMNS,
    R2D_EFFECTS_FILENAME: R2D_EFFECT_COLUMNS,
    KNOWN_HR_FILENAME: KNOWN_HR_COLUMNS,
}


def _target_frame(frames: Iterable[AnalysisFrame]) -> AnalysisFrame:
    """Return the one canonical frame declared for the worked example."""
    matches = [
        frame
        for frame in frames
        if frame.dataset == _TARGET_DATASET and frame.clock == _TARGET_CLOCK
    ]
    if len(matches) != 1:
        raise ValueError(
            "worked example requires exactly one "
            f"{_TARGET_DATASET}/{_TARGET_CLOCK} AnalysisFrame; found {len(matches)}"
        )
    return matches[0]


def _standardize_population(values: object, state: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate and population-standardize one reconstructed score vector."""
    raw = np.asarray(values, dtype=float)
    if raw.ndim != 1 or not len(raw) or not np.all(np.isfinite(raw)):
        raise ValueError(f"{state} score state must be a nonempty finite vector")
    scale = float(np.std(raw, ddof=0))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{state} score state must have positive population SD")
    standardized = (raw - float(np.mean(raw))) / scale
    if not np.all(np.isfinite(standardized)):
        raise ValueError(f"{state} standardized score must contain only finite values")
    return raw, standardized


def _canonical_grid_candidate(method: str, row: pd.Series) -> str:
    """Return the canonical candidate encoding for one exploratory grid row."""
    if method == "monotone":
        return str(row["variant"])
    if method == "age_blend":
        return f"w={row['w']}"
    raise ValueError(f"unsupported candidate-grid method: {method!r}")


def _build_candidate_grid(frame: AnalysisFrame, analysis: AnalysisConfig) -> pd.DataFrame:
    """Re-run both exploratory method grids without declaring a winner."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        method_results = {
            "monotone": method_monotone(
                frame.score,
                frame.time,
                frame.event,
                frame.age,
                cox_fit=analysis.cox_fit,
                variants=analysis.sweeps.monotone_variants,
            ),
            "age_blend": method_age_blend(
                frame.score,
                frame.age,
                frame.time,
                frame.event,
                cox_fit=analysis.cox_fit,
                weights=analysis.sweeps.age_blend_weights,
            ),
        }
    records: list[dict[str, object]] = []
    for method, grid in method_results.items():
        if grid is None:
            raise RuntimeError(f"worked-example {method} grid could not be estimated")
        for _, candidate_row in grid.iterrows():
            candidate = _canonical_grid_candidate(method, candidate_row)
            estimates = np.asarray(
                [
                    candidate_row["HR"],
                    candidate_row["CI_low"],
                    candidate_row["CI_high"],
                    candidate_row["p"],
                    candidate_row["C"],
                ],
                dtype=float,
            )
            valid = bool(
                np.isfinite(estimates).all()
                and estimates[0] > 0
                and estimates[1] > 0
                and estimates[2] > 0
                and estimates[1] <= estimates[0] <= estimates[2]
                and 0 <= estimates[3] <= 1
                and 0 <= estimates[4] <= 1
            )
            records.append(
                {
                    "dataset": frame.dataset,
                    "modality": frame.modality,
                    "clock": frame.clock,
                    "endpoint": frame.endpoint,
                    "n": frame.n,
                    "n_events": frame.n_events,
                    "method": method,
                    "candidate": candidate,
                    "HR": candidate_row["HR"] if valid else np.nan,
                    "HR_status": "ok" if valid else "nonfinite",
                    "CI_low": candidate_row["CI_low"] if valid else np.nan,
                    "CI_high": candidate_row["CI_high"] if valid else np.nan,
                    "p": candidate_row["p"] if valid else np.nan,
                    "C": candidate_row["C"] if valid else np.nan,
                    "fit_status": "ok" if valid else "nonfinite_estimate",
                    "fit_error": "" if valid else "nonfinite_candidate_estimate",
                    "grid_role": "exploratory_no_winner",
                    "hr_estimator": _GRID_HR_ESTIMATOR,
                }
            )
    output = pd.DataFrame(records, columns=_GRID_COLUMNS)
    expected_rows = len(analysis.sweeps.monotone_variants) + len(analysis.sweeps.age_blend_weights)
    if len(output) != expected_rows:
        raise RuntimeError(
            f"worked-example candidate grid must contain {expected_rows} rows, found {len(output)}"
        )
    keys = ["dataset", "clock", "method", "candidate"]
    if output.duplicated(keys).any():
        raise RuntimeError("worked-example candidate grid contains duplicate method/candidate keys")
    return output.sort_values(
        ["dataset", "clock", "method", "candidate"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_worked_example(
    frame: AnalysisFrame,
    analysis: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct the fixed-state score quantiles and the exploratory candidate grid.

    Args:
        frame: One canonical complete-case analysis frame.
        analysis: Immutable effective scientific analysis configuration.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The score quantiles of each fixed state, and
        a candidate grid with one row per monotone variant and age-blend weight (17 plus
        8 rows in the adopted configuration).

    Raises:
        ValueError: If source rows or reconstructed score values are malformed.
        RuntimeError: If the exploratory method grids cannot be reconstructed.
    """
    states = score_states(frame, analysis.fixed_attacks)
    worked_quantiles = np.linspace(0.0, 1.0, analysis.figure_data.worked_quantile_count)
    parts: list[pd.DataFrame] = []
    for state in states:
        raw, standardized = _standardize_population(state["score"], str(state["score_state"]))
        parts.append(
            pd.DataFrame(
                {
                    "dataset": frame.dataset,
                    "clock": frame.clock,
                    "score_state": state["score_state"],
                    "attack_method": state["attack_method"],
                    "candidate": state["candidate"],
                    "quantile": worked_quantiles,
                    "score_value_quantile": np.quantile(raw, worked_quantiles),
                    "standardized_score_quantile": np.quantile(standardized, worked_quantiles),
                    "n": frame.n,
                    "n_events": frame.n_events,
                }
            )
        )
    worked = pd.concat(parts, ignore_index=True).loc[:, _WORKED_COLUMNS]
    if worked.duplicated(["score_state", "quantile"]).any():
        raise RuntimeError("worked-example state/quantile keys must be unique")
    if not np.all(np.isfinite(worked.select_dtypes(include="number").to_numpy(dtype=float))):
        raise ValueError("worked-example numeric source values must all be finite")
    worked = worked.sort_values(
        ["dataset", "clock", "score_state", "quantile"],
        kind="mergesort",
    ).reset_index(drop=True)
    return worked, _build_candidate_grid(frame, analysis)


def _require_close(
    label: str,
    actual: float,
    expected: float,
    *,
    relative_tolerance: float = 0.0,
    absolute_tolerance: float = 0.0,
) -> None:
    """Raise a source-drift error when an audited estimate moves materially."""
    if not np.isclose(
        actual,
        expected,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    ):
        raise RuntimeError(
            f"worked-example source drift for {label}: expected about {expected}, found {actual}"
        )


def audit_current_worked_example(
    frame: AnalysisFrame, candidate_grid: pd.DataFrame, fixed_attacks: FixedAttacksConfig
) -> None:
    """Check the manuscript's audited NHANES III worked-example values.

    Args:
        frame: Current complete-case NHANES III PhenoAge frame at subject grain.
        candidate_grid: One row per worked-example attack candidate, containing
            the manuscript HR and C-index estimates.
        fixed_attacks: Configuration naming the two fixed attack candidates audited.

    Raises:
        RuntimeError: If cohort metadata or audited numerical values drift from
            the current manuscript contract.
    """
    if (frame.dataset, frame.clock, frame.n, frame.n_events) != (
        _TARGET_DATASET,
        _TARGET_CLOCK,
        _TARGET_N,
        _TARGET_EVENTS,
    ):
        raise RuntimeError(
            "worked-example source drift for frame metadata: expected "
            f"{_TARGET_DATASET}/{_TARGET_CLOCK}, n={_TARGET_N}, events={_TARGET_EVENTS}; found "
            f"{frame.dataset}/{frame.clock}, n={frame.n}, events={frame.n_events}"
        )
    baseline = candidate_grid.loc[
        candidate_grid["method"].eq("monotone") & candidate_grid["candidate"].eq("identity")
    ]
    labels = fixed_attack_labels(fixed_attacks)
    monotone, collinearity = (
        candidate_grid.loc[
            candidate_grid["method"].eq(method) & candidate_grid["candidate"].eq(labels[method])
        ]
        for method in ("monotone", "age_blend")
    )
    if any(len(rows) != 1 for rows in (baseline, monotone, collinearity)):
        raise RuntimeError("worked-example audit requires the original and two fixed attack rows")
    baseline = baseline.iloc[0]
    monotone = monotone.iloc[0]
    collinearity = collinearity.iloc[0]
    # We measured these NHANES III values with pyaging 0.6.2. They tie the worked
    # example to the adopted scores. Re-derive them whenever the blood-chemistry scores
    # change. The exploratory grid keeps the numerical Cox solve on purpose. At w = 0.99
    # it returns about 7.73e6, whereas the analytic reparameterization in the primary
    # tables returns about 9.03e43. The hr_estimator column records which computation
    # produced each value.
    _require_close("original HR", baseline["HR"], 2.752538, relative_tolerance=2e-5)
    _require_close("original C", baseline["C"], 0.849728, absolute_tolerance=1e-5)
    _require_close("monotone HR", monotone["HR"], 33.48868, relative_tolerance=2e-4)
    _require_close("monotone C", monotone["C"], 0.849728, absolute_tolerance=1e-5)
    _require_close(
        "collinearity HR",
        collinearity["HR"],
        7.731480e06,
        relative_tolerance=2e-4,
    )
    _require_close(
        "collinearity C",
        collinearity["C"],
        0.839848,
        absolute_tolerance=1e-5,
    )


def require_configured_fixed_labels(
    tables: Mapping[str, pd.DataFrame], fixed_attacks: FixedAttacksConfig
) -> None:
    """Require every fixed-state figure source row to carry the configured attack label.

    Stage 07 reads these labels back from the published tables, so this Stage 06 check
    is what ties them to ``fixed_attacks``.

    Args:
        tables: Filename-keyed figure source tables, optionally with the PH source.
        fixed_attacks: Configuration that owns the fixed-attack labels.

    Raises:
        ValueError: If a row carries another label, or a table with candidates is not
            a declared fixed-state or exploratory source.
    """
    expected = {"original": "identity", **fixed_attack_labels(fixed_attacks)}
    for name, table in tables.items():
        filename = Path(name).name
        if "candidate" not in table.columns or filename in _EXPLORATORY_CANDIDATE_SOURCES:
            continue
        if filename not in _FIXED_LABEL_METHOD_COLUMNS:
            raise ValueError(f"{filename} carries candidates but is not a fixed-state source")
        method_column = _FIXED_LABEL_METHOD_COLUMNS[filename]
        methods = (
            pd.Series("age_blend", index=table.index)
            if method_column is None
            else table[method_column]
        )
        if not table["candidate"].eq(methods.map(expected)).all():
            raise ValueError(f"{filename} must use the configured fixed candidate labels")


def _validate_current_contract(
    tables: Mapping[str, pd.DataFrame], analysis: AnalysisConfig
) -> None:
    """Check fixed labels, row counts, unique keys, declared frame grids and pooling fields."""
    require_configured_fixed_labels(tables, analysis.fixed_attacks)
    actual_counts = {name: len(tables[name]) for name in SOURCE_FILENAMES}
    modalities = _publication_scope(analysis)
    frame_count = len(modalities)
    expected_counts = _expected_current_rows(frame_count)
    doses = analysis.sweeps
    dose_count = len(doses.log1p_doses) + len(doses.age_blend_doses)
    expected_counts["main_figure_1_worked_example.csv"] = (
        3 * analysis.figure_data.worked_quantile_count
    )
    expected_counts["extended_data_figure_1_candidate_grid.csv"] = len(
        doses.monotone_variants
    ) + len(doses.age_blend_weights)
    expected_counts["extended_data_figure_2_dose_detail.csv"] = frame_count * dose_count
    # One dose summary row per declared modality and dose.
    expected_counts["extended_data_figure_2_dose_summary.csv"] = (
        len(set(modalities.values())) * dose_count
    )
    # The R2_D dose sources cover the same frame-by-dose grid as Extended Data Fig. 2.
    expected_counts[R2D_DOSE_DETAIL_FILENAME] = frame_count * dose_count
    expected_counts[R2D_DOSE_SUMMARY_FILENAME] = len(set(modalities.values())) * dose_count
    validate_age_blend_residual_source(tables["main_figure_1_age_blend_residual.csv"])
    schematic = tables["main_figure_2_robust_schematic.csv"]
    validate_illustration_source(
        schematic,
        config=analysis.robust_hr,
        illustration=analysis.figure_illustration,
    )
    expected_counts["main_figure_2_robust_schematic.csv"] = len(schematic)
    try:
        require_known_hr_design(tables[KNOWN_HR_FILENAME], analysis.known_hr_simulation)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    expected_counts[KNOWN_HR_FILENAME] = actual_counts[KNOWN_HR_FILENAME]
    if actual_counts != expected_counts:
        raise RuntimeError(
            f"unexpected current figure-source row counts: expected {expected_counts}, "
            f"found {actual_counts}"
        )
    for name, table in tables.items():
        prohibited = [
            column
            for column in table.columns
            if any(term in column.lower() for term in _PROHIBITED_POOLING_FIELDS)
        ]
        if prohibited:
            raise RuntimeError(f"{name} contains prohibited pooling fields: {prohibited}")

    for name, keys in _CURRENT_UNIQUE_CONTRACTS.items():
        if tables[name].duplicated(keys).any():
            raise RuntimeError(f"{name} contains duplicate {keys} keys")

    dose_grid = (
        *(("monotone", float(dose)) for dose in doses.log1p_doses),
        *(("age_blend", float(dose)) for dose in doses.age_blend_doses),
    )
    declared_grids = {
        "main_figure_2_effects.csv": (("method",), _EFFECT_GRID),
        "main_figure_2_robust_summary.csv": (("score_state",), FIXED_STATE_GRID),
        "extended_data_figure_2_dose_detail.csv": (("method", "dose"), dose_grid),
        R2D_DOSE_DETAIL_FILENAME: (("method", "dose"), dose_grid),
        R2D_EFFECTS_FILENAME: (("method",), _EFFECT_GRID),
        "extended_data_figure_7_intervals.csv": (("score_state",), FIXED_STATE_GRID),
        "extended_data_figure_6_estimator_comparison.csv": (
            ("score_state", "estimator"),
            tuple(
                (state, estimator)
                for state in ("monotone", "age_blend")
                for estimator in ("standard", "residualized", "robust")
            ),
        ),
    }
    compared = set(comparison_frame_keys())
    for name, (grid_columns, expected_grid) in declared_grids.items():
        scope = modalities
        if name == "extended_data_figure_6_estimator_comparison.csv":
            scope = {key: value for key, value in modalities.items() if key in compared}
        try:
            validate_declared_frame_grid(
                tables[name],
                name=name,
                grid_columns=grid_columns,
                expected_grid=expected_grid,
                scope=scope,
            )
        except ValueError as error:
            raise RuntimeError(str(error)) from error


def build_main_figure_2_effects(
    all_gaming_results: pd.DataFrame, fixed_attacks: FixedAttacksConfig
) -> pd.DataFrame:
    """Build the Main Figure 2 effects table with the original-score fit status.

    The effect points carry each attack's fit status. The standard-versus-robust panel
    compares estimators on the original score, so its weak-fit marks must come from the
    original-score Standard fit instead. ``original_convergence`` holds that fit's status
    and repeats it on every attack row of a frame.

    Args:
        all_gaming_results: Current fixed-attack result table.
        fixed_attacks: Configuration whose labels every attack row must carry.

    Returns:
        pd.DataFrame: The effect points in :data:`EFFECTS_SOURCE_COLUMNS` order.

    Raises:
        ValueError: If the results omit ``original_convergence``, carry an unknown status,
            or disagree on it between the attack rows of one frame.
    """
    if ORIGINAL_CONVERGENCE_COLUMN not in all_gaming_results.columns:
        raise ValueError(
            f"all_gaming_results must carry {ORIGINAL_CONVERGENCE_COLUMN} for the "
            "Main Figure 2 original-score fit status"
        )
    effects = build_effect_points(all_gaming_results, fixed_attacks)
    status = all_gaming_results.loc[
        :, ["dataset", "clock", "method", ORIGINAL_CONVERGENCE_COLUMN]
    ].astype({ORIGINAL_CONVERGENCE_COLUMN: str})
    if not status[ORIGINAL_CONVERGENCE_COLUMN].isin(ORIGINAL_CONVERGENCE_VALUES).all():
        raise ValueError(
            f"all_gaming_results {ORIGINAL_CONVERGENCE_COLUMN} must be one of "
            f"{list(ORIGINAL_CONVERGENCE_VALUES)}"
        )
    if status.groupby(["dataset", "clock"])[ORIGINAL_CONVERGENCE_COLUMN].nunique().gt(1).any():
        raise ValueError(
            f"all_gaming_results has inconsistent frame-level {ORIGINAL_CONVERGENCE_COLUMN}"
        )
    merged = effects.merge(
        status, on=["dataset", "clock", "method"], how="left", validate="one_to_one"
    )
    if merged[ORIGINAL_CONVERGENCE_COLUMN].isna().any():
        raise ValueError(f"every effect point requires its {ORIGINAL_CONVERGENCE_COLUMN}")
    return merged.loc[:, list(EFFECTS_SOURCE_COLUMNS)]


def build_source_tables(
    all_gaming_results: pd.DataFrame,
    gaming_sweeps: pd.DataFrame,
    forest_hr_ci: pd.DataFrame,
    robust_validation: pd.DataFrame,
    r2d_results: pd.DataFrame,
    known_hr_summary: pd.DataFrame,
    known_hr_truth: pd.DataFrame,
    frames: Iterable[AnalysisFrame],
    analysis: AnalysisConfig,
    *,
    audit_current: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build all source-table roles from injected analysis inputs.

    Args:
        all_gaming_results: Current fixed-attack result table.
        gaming_sweeps: Fixed-dose clock-level sweep table.
        forest_hr_ci: Wide per-frame Cox interval table.
        robust_validation: Frame/state conditional-percentile validation table.
        r2d_results: Frame/state Royston-Sauerbrei D and R2_D table.
        known_hr_summary: Stage 05 known-HR simulation summary (cell/state/estimator).
        known_hr_truth: Stage 05 known-HR simulation truths (one row per cell).
        frames: Exact analysis frames corresponding to result rows.
        analysis: Immutable effective scientific analysis configuration.
        audit_current: Whether to run the manuscript audit of worked-example values
            and row counts.

    Returns:
        dict[str, pd.DataFrame]: All filename-keyed source tables.
    """
    frame_list = list(frames)
    target = _target_frame(frame_list)
    worked, candidate_grid = build_worked_example(target, analysis)
    age_blend_residual = build_age_blend_residual_density(target)
    effects = build_main_figure_2_effects(all_gaming_results, analysis.fixed_attacks)
    dose_detail, dose_summary = build_dose_summary(
        gaming_sweeps, analysis.quartiles, analysis.sweeps
    )
    r2d_detail, r2d_summary = build_r2d_dose_summary(r2d_results, analysis.quartiles)
    r2d_effects = build_r2d_effect_points(r2d_results, all_gaming_results, analysis.fixed_attacks)
    robust = build_robust_summary(robust_validation, config=analysis.robust_hr)
    known_hr = build_known_hr_source(
        known_hr_summary, known_hr_truth, all_gaming_results, analysis.fixed_attacks
    )
    intervals = build_interval_source(forest_hr_ci, analysis.fixed_attacks)
    age_residualization = age_residualization_rows(frame_list, analysis)
    estimator_comparison = build_estimator_comparison(age_residualization, robust, forest_hr_ci)
    schematic = validate_illustration_source(
        transform_illustration_data(
            config=analysis.robust_hr,
            illustration=analysis.figure_illustration,
        ),
        config=analysis.robust_hr,
        illustration=analysis.figure_illustration,
    )

    tables = {
        "main_figure_1_worked_example.csv": worked,
        "main_figure_1_age_blend_residual.csv": age_blend_residual,
        "extended_data_figure_1_candidate_grid.csv": candidate_grid,
        "main_figure_2_effects.csv": effects,
        "main_figure_2_robust_summary.csv": robust,
        "main_figure_2_robust_schematic.csv": schematic,
        "extended_data_figure_2_dose_detail.csv": dose_detail,
        "extended_data_figure_2_dose_summary.csv": dose_summary,
        "extended_data_figure_7_intervals.csv": intervals,
        "extended_data_figure_6_estimator_comparison.csv": estimator_comparison,
        R2D_DOSE_DETAIL_FILENAME: r2d_detail,
        R2D_DOSE_SUMMARY_FILENAME: r2d_summary,
        R2D_EFFECTS_FILENAME: r2d_effects,
        KNOWN_HR_FILENAME: known_hr,
    }
    if audit_current:
        audit_current_worked_example(target, candidate_grid, analysis.fixed_attacks)
        _validate_current_contract(tables, analysis)
    return tables


def serialize_source_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    analysis: AnalysisConfig,
    source_data_dir: Path = FIGURE_INTERMEDIATES,
) -> dict[Path, bytes]:
    """Return the source-table CSV payloads without publishing them.

    It checks the full source contract only when the destination is the canonical
    figure-intermediates directory.
    """
    actual_names = set(tables)
    expected_names = set(SOURCE_FILENAMES)
    if actual_names != expected_names:
        raise ValueError(
            "source table roles do not match the source-file contract: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )
    destination = Path(source_data_dir)
    if destination.resolve() == Path(FIGURE_INTERMEDIATES).resolve():
        _validate_current_contract(tables, analysis)
    payloads: dict[Path, bytes] = {}
    for filename in SOURCE_FILENAMES:
        require_source_data_producer(filename, "06.calculate_figure_source_data")
        frame = tables[filename].copy(deep=True)
        semantic_keys = _SOURCE_SORT_KEYS[filename]
        sort_keys = (
            semantic_keys if set(semantic_keys).issubset(frame.columns) else list(frame.columns)
        )
        frame = frame.sort_values(sort_keys, kind="mergesort", na_position="last").reset_index(
            drop=True
        )
        payloads[destination / filename] = dataframe_csv_bytes(
            frame,
            index=False,
            expected_columns=_SOURCE_COLUMNS[filename],
            unique_keys=_CURRENT_UNIQUE_CONTRACTS[filename],
        )
    return payloads


def serialize_main_atomic_figure_payloads(
    tables: Mapping[str, pd.DataFrame],
    ph: pd.DataFrame,
    *,
    analysis: AnalysisConfig,
    figure_data_dir: Path = FIGURE_DATA,
) -> dict[Path, bytes]:
    """Return the panel-file payloads of every figure except Extended Data Fig. 9."""
    if set(tables) != set(SOURCE_FILENAMES):
        raise ValueError("atomic figure projection requires every Stage 06 source role")
    _validate_current_contract(tables, analysis)
    registry = {
        key: spec
        for key, spec in publication_part_registry().items()
        if spec.group != "extended_data_figure_9"
    }
    sources = dict(tables)
    sources["extended_data_figure_8_ph.csv"] = ph
    require_configured_fixed_labels(sources, analysis.fixed_attacks)
    return serialize_atomic_figure_payloads(
        sources, registry, analysis=analysis, root=figure_data_dir
    )


def write_source_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    analysis: AnalysisConfig,
    source_data_dir: Path = FIGURE_INTERMEDIATES,
) -> dict[str, Path]:
    """Write the declared source tables to ``source_data_dir``.

    Args:
        tables: Filename-keyed source frames with the exact declared role set.
        analysis: Typed settings used by the current source contract.
        source_data_dir: Destination directory, injectable for isolated tests.

    Returns:
        dict[str, Path]: Filename-keyed paths written by this call.

    Raises:
        ValueError: If source roles are missing or unexpected.
    """
    destination = Path(source_data_dir)
    payloads = serialize_source_tables(tables, analysis=analysis, source_data_dir=destination)
    for path in payloads:
        path.parent.mkdir(parents=True, exist_ok=True)
    published = publish_bytes(payloads)
    return dict(zip(SOURCE_FILENAMES, published, strict=True))
