"""Producers for the Stage 04 and 05 analyses and the outputs each one publishes.

Each producer receives its scientific settings as an immutable, stage-specific record. The caller
loads the declared frames and supplies an authenticated provenance context. No producer reads the
analysis configuration itself or picks a different input population.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from hrgaming.analysis import gaming
from hrgaming.analysis_frames import AnalysisFrame
from hrgaming.configuration import (
    AnalysisConfig,
    CoxFitConfig,
    FixedAttacksConfig,
    KnownHrSimulationConfig,
    PyagingConfig,
    QuartilesConfig,
    RobustHrConfig,
    TcgaAnalysisConfig,
    TcgaNormalAnalysisConfig,
)
from hrgaming.io import dataframe_csv_bytes
from hrgaming.processed_checkpoint import FillInputs
from hrgaming.producer_provenance import output_payloads
from hrgaming.producers import derived, forest, frame_diagnostics, ph, r2d, sweeps
from hrgaming.sensitivity import known_hr_simulation
from hrgaming.sensitivity import robust_validation as validation
from hrgaming.stage_provenance import StageContext, publish_stage

Log = Callable[[str], None]


@dataclass(frozen=True)
class FixedAnalysisParams:
    """Settings for the fixed-attack table (frame selection, fixed attacks and Cox fitting)."""

    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    fixed_attacks: FixedAttacksConfig
    cox_fit: CoxFitConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class SweepDosesParams:
    """Settings for the two dose grids that Stage 04 fits, without the Stage 06 candidates."""

    log1p_doses: tuple[int, ...]
    age_blend_doses: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject an empty, unsorted, duplicated or out-of-range dose grid."""
        if (
            not self.log1p_doses
            or tuple(sorted(set(self.log1p_doses))) != self.log1p_doses
            or any(type(value) is not int or value < 0 for value in self.log1p_doses)
        ):
            raise ValueError("sweeps.log1p_doses must be nonempty ordered nonnegative integers")
        if (
            not self.age_blend_doses
            or tuple(sorted(set(self.age_blend_doses))) != self.age_blend_doses
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value < 1
                for value in self.age_blend_doses
            )
        ):
            raise ValueError("sweeps.age_blend_doses must be nonempty ordered weights in [0, 1)")


@dataclass(frozen=True)
class SweepAnalysisParams:
    """Settings for the Stage 04 sweeps (the declared dose grids and the Cox fit ladder)."""

    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    sweeps: SweepDosesParams
    cox_fit: CoxFitConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class R2dAnalysisParams:
    """Settings for R2_D (frame scope, fixed states, Stage 04 dose grids and Cox fitting)."""

    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    fixed_attacks: FixedAttacksConfig
    sweeps: SweepDosesParams
    cox_fit: CoxFitConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class PhAnalysisParams:
    """Settings for the PH diagnostic, which fits fixed score states with its own fixed method."""

    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    fixed_attacks: FixedAttacksConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class ValidationAnalysisParams:
    """Settings for the conditional-percentile validation (estimator, states and Cox fitting)."""

    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    fixed_attacks: FixedAttacksConfig
    robust_hr: RobustHrConfig
    cox_fit: CoxFitConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class DerivedAnalysisParams:
    """Settings for the derived tables (quartiles, fixed-attack candidates and frame scope)."""

    quartiles: QuartilesConfig
    fixed_attacks: FixedAttacksConfig
    pyaging: PyagingConfig


@dataclass(frozen=True)
class KnownHrSimulationParams:
    """Settings for the known-HR simulation, which uses no study data.

    They are the simulation design, the robust estimator, the fixed attacks and Cox fitting.
    """

    known_hr_simulation: KnownHrSimulationConfig
    robust_hr: RobustHrConfig
    fixed_attacks: FixedAttacksConfig
    cox_fit: CoxFitConfig


KNOWN_HR_TABLES = {
    "truth": "known_hr_simulation_truth.csv",
    "replicates": "known_hr_simulation_replicates.csv",
    "summary": "known_hr_simulation_summary.csv",
}
_KNOWN_HR_CONTRACTS = {
    "truth": (known_hr_simulation.TRUTH_COLUMNS, ("cell_id",)),
    "replicates": (
        known_hr_simulation.REPLICATE_COLUMNS,
        ("cell_id", "replicate", "score_state", "estimator"),
    ),
    "summary": (known_hr_simulation.SUMMARY_COLUMNS, ("cell_id", "score_state", "estimator")),
}


def _publish(
    payloads: Mapping[Path, bytes],
    *,
    expected: Iterable[Path],
    report_path: Path,
    context: StageContext,
) -> tuple[Path, ...]:
    """Require exactly the declared output group before publishing it as one transaction."""
    expected_paths = frozenset(Path(path) for path in expected)
    if set(payloads) != expected_paths:
        raise ValueError("analysis producer output group differs from declared destinations")
    if not all(path.is_absolute() for path in (*expected_paths, report_path)):
        raise ValueError("analysis producer destinations must be absolute paths")
    for path in (*expected_paths, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    return publish_stage(output_payloads(payloads), report_path, context)


def produce_gaming(
    frames: Iterable[AnalysisFrame],
    params: FixedAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Fit and atomically publish the declared-frame fixed-attack table."""
    results = gaming.calculate_gaming_results(frames, cast(AnalysisConfig, params))
    payloads = gaming.serialize_gaming_results(
        results, pyaging=params.pyaging, tables_dir=table_path.parent
    )
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"gaming: published {len(results)} rows")
    return published


def produce_sweeps(
    frames: Iterable[AnalysisFrame],
    params: SweepAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Fit and atomically publish every declared exploratory dose."""
    analysis = cast(AnalysisConfig, params)
    results = sweeps.calculate_gaming_sweeps(frames, analysis)
    payloads = sweeps.serialize_gaming_sweeps(
        results, analysis=analysis, tables_dir=table_path.parent
    )
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"gaming sweeps: published {len(results)} rows")
    return published


def produce_r2d_results(
    frames: Iterable[AnalysisFrame],
    params: R2dAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Estimate and atomically publish D and R2_D for every frame and attack state."""
    analysis = cast(AnalysisConfig, params)
    results = r2d.calculate_r2d_results(frames, analysis)
    payloads = r2d.serialize_r2d_results(results, analysis=analysis, tables_dir=table_path.parent)
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"r2d results: published {len(results)} rows")
    return published


def produce_forest(
    frames: Iterable[AnalysisFrame],
    params: FixedAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Fit and atomically publish all fixed-state HR/CI estimates."""
    results = forest.calculate_forest_results(frames, cast(AnalysisConfig, params))
    payloads = forest.serialize_forest_results(
        results, pyaging=params.pyaging, tables_dir=table_path.parent
    )
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"forest HR/CI: published {len(results)} rows")
    return published


def produce_ph(
    frames: Iterable[AnalysisFrame],
    params: PhAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    source_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Publish the PH table, the Extended Data PH source and the stage report in one transaction."""
    table, source = ph.calculate_ph_outputs(frames, cast(AnalysisConfig, params))
    payloads = ph._serialize_output_pair(
        table, source, table_path=table_path, source_path=source_path
    )
    published = _publish(
        payloads,
        expected=(table_path, source_path),
        report_path=report_path,
        context=context,
    )
    log(f"PH tests: published {len(table)} rows")
    return published


def produce_validation(
    frames: Iterable[AnalysisFrame],
    params: ValidationAnalysisParams,
    context: StageContext,
    *,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Publish the declared-frame-by-state conditional-percentile validation table."""
    results = validation.calculate_robust_validation(
        frames,
        cast(AnalysisConfig, params),
        progress=lambda index, total, frame: log(
            f"validated {index:02d}/{total}: {frame.dataset} / {frame.clock}"
        ),
    )
    payloads = validation.serialize_validation_output(
        results, pyaging=params.pyaging, config=params.robust_hr, tables_dir=table_path.parent
    )
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"conditional-percentile validation: published {len(results)} rows")
    return published


def produce_known_hr_simulation(
    params: KnownHrSimulationParams,
    context: StageContext,
    *,
    table_paths: Mapping[str, Path],
    report_path: Path,
    workers: int,
    log: Log,
) -> tuple[Path, ...]:
    """Run every simulation cell and publish the three tables as one seeded transaction.

    ``workers`` is an execution setting. The run logs it but does not record it, and the published
    bytes are the same for any worker count.
    """
    if set(table_paths) != set(KNOWN_HR_TABLES) or any(
        Path(path).name != KNOWN_HR_TABLES[role] for role, path in table_paths.items()
    ):
        raise ValueError("known-HR simulation table roles or destinations differ from the contract")
    seed = params.known_hr_simulation.seed
    if context.seed != seed or context.randomness_scope != "seeded":
        raise ValueError(f"known-HR simulation context must be seeded with seed {seed}")
    log(
        f"known-HR simulation: {params.known_hr_simulation.replicates} replicates per cell "
        f"on {workers} workers"
    )
    tables = known_hr_simulation.run_simulation(params, workers=workers)
    payloads = {
        Path(table_paths[role]): dataframe_csv_bytes(
            getattr(tables, role), index=False, expected_columns=columns, unique_keys=keys
        )
        for role, (columns, keys) in _KNOWN_HR_CONTRACTS.items()
    }
    published = _publish(
        payloads, expected=table_paths.values(), report_path=report_path, context=context
    )
    log(
        f"known-HR simulation: published {len(tables.truth)} truth, "
        f"{len(tables.replicates)} replicate and {len(tables.summary)} summary rows"
    )
    return published


def produce_derived(
    params: DerivedAnalysisParams,
    context: StageContext,
    *,
    input_path: Path,
    table_paths: Mapping[str, Path],
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Validate fixed attacks and publish all four descriptive tables together."""
    if set(table_paths) != set(derived._DERIVED_TABLE_COLUMNS):
        raise ValueError("derived table roles must match the exact four-table contract")
    if any(path.name != name for name, path in table_paths.items()):
        raise ValueError("derived table role and destination filename differ")
    directories = {path.parent for path in table_paths.values()}
    if len(directories) != 1:
        raise ValueError("derived tables must share one declared output directory")
    tables = derived.build_derived_tables(
        pd.read_csv(input_path), params.quartiles, params.fixed_attacks, params.pyaging
    )
    payloads = derived.serialize_derived_tables(tables, tables_dir=directories.pop())
    published = _publish(
        payloads,
        expected=table_paths.values(),
        report_path=report_path,
        context=context,
    )
    log("derived tables: published four roles")
    return published


def produce_frame_diagnostics(
    frames: Iterable[AnalysisFrame],
    params: FixedAnalysisParams,
    context: StageContext,
    *,
    fill_inputs: FillInputs,
    table_path: Path,
    report_path: Path,
    log: Log,
) -> tuple[Path, ...]:
    """Publish one attack-leverage and fill diagnostics row per declared frame."""
    table = frame_diagnostics.build(
        frames,
        fill_inputs.fill_reports,
        params.fixed_attacks,
        params.cox_fit,
        time_origins=fill_inputs.time_origins,
    )
    payloads = frame_diagnostics.serialize_frame_diagnostics(
        table, pyaging=params.pyaging, tables_dir=table_path.parent
    )
    published = _publish(payloads, expected=(table_path,), report_path=report_path, context=context)
    log(f"frame diagnostics: published {len(table)} rows")
    return published
