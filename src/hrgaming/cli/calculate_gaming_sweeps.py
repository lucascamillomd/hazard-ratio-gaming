#!/usr/bin/env python3
"""Compute the exploratory gaming dose sweeps declared in the configuration."""

from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, PROCESSED, REPOSITORY_TABLES, ROOT, ensure_dirs
from hrgaming.producer_provenance import adopted_analysis_input_identities, build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.producers.sweeps import (  # re-exported in __all__
    CURRENT_SWEEP_METHODS,
    SWEEP_RESULT_COLUMNS,
    _sweep_result_row,
    _sweep_rows,
    _validate_declared_scope,
    run_analysis_frame,
    serialize_gaming_sweeps,
    write_gaming_sweeps,
)
from hrgaming.stage_logging import run_stage

__all__ = [
    "CURRENT_SWEEP_METHODS",
    "SWEEP_RESULT_COLUMNS",
    "_sweep_result_row",
    "_sweep_rows",
    "_validate_declared_scope",
    "main",
    "run_analysis_frame",
    "serialize_gaming_sweeps",
    "write_gaming_sweeps",
]


def main() -> None:
    """Load the versioned sweep grid and publish its complete table group."""
    ensure_dirs()
    analysis = load_analysis()
    context = build_producer_context(
        "04.calculate_gaming_sweeps",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(run_analysis_frame.__code__.co_filename)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines"),
    )
    producer.produce_sweeps(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.SweepAnalysisParams(
            analysis.tcga_skcm,
            analysis.tcga_normal,
            producer.SweepDosesParams(analysis.sweeps.log1p_doses, analysis.sweeps.age_blend_doses),
            analysis.cox_fit,
            analysis.pyaging,
        ),
        context,
        table_path=REPOSITORY_TABLES / "gaming_sweeps.csv",
        report_path=ROOT / "results/reports/stage_04_calculate_gaming_sweeps.json",
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "04-calculate-gaming-sweeps",
        main,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES / "gaming_sweeps.csv",),
    )
