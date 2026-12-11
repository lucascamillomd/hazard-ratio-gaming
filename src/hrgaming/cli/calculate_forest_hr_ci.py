#!/usr/bin/env python3
"""Compute the fixed-state forest hazard ratios and confidence intervals."""

from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, PROCESSED, REPOSITORY_TABLES, ROOT, ensure_dirs
from hrgaming.producer_provenance import adopted_analysis_input_identities, build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.producers.forest import (  # re-exported in __all__
    FOREST_COLUMNS,
    _coherent_fit,
    _expected_forest_rows,
    _fit_diagnostics,
    _state_estimate,
    _validate_forest_results,
    forest_rows,
    serialize_forest_results,
    write_forest_results,
)
from hrgaming.stage_logging import run_stage

__all__ = [
    "FOREST_COLUMNS",
    "_coherent_fit",
    "_expected_forest_rows",
    "_fit_diagnostics",
    "_state_estimate",
    "_validate_forest_results",
    "forest_rows",
    "main",
    "serialize_forest_results",
    "write_forest_results",
]


def main() -> None:
    """Load the versioned configuration and publish one complete forest group."""
    ensure_dirs()
    analysis = load_analysis()
    context = build_producer_context(
        "04.calculate_forest_hr_ci",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(forest_rows.__code__.co_filename)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines"),
    )
    producer.produce_forest(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.FixedAnalysisParams(
            analysis.tcga_skcm,
            analysis.tcga_normal,
            analysis.fixed_attacks,
            analysis.cox_fit,
            analysis.pyaging,
        ),
        context,
        table_path=REPOSITORY_TABLES / "forest_hr_ci.csv",
        report_path=ROOT / "results/reports/stage_04_calculate_forest_hr_ci.json",
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "04-calculate-forest-hr-ci",
        main,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES / "forest_hr_ci.csv",),
    )
