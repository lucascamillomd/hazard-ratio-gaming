#!/usr/bin/env python3
"""Publish the conditional-percentile fixed-state validation table."""

from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, PROCESSED, REPOSITORY_TABLES, ROOT
from hrgaming.producer_provenance import (
    adopted_analysis_input_identities,
    build_producer_context,
)
from hrgaming.producers import analysis as producer
from hrgaming.sensitivity import robust_validation as validation
from hrgaming.stage_logging import run_stage


def _run() -> None:
    analysis = load_analysis()
    context = build_producer_context(
        "05.calculate_robust_validation",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(validation.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "scipy"),
    )
    producer.produce_validation(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.ValidationAnalysisParams(
            analysis.tcga_skcm,
            analysis.tcga_normal,
            analysis.fixed_attacks,
            analysis.robust_hr,
            analysis.cox_fit,
            analysis.pyaging,
        ),
        context,
        table_path=REPOSITORY_TABLES / "robust_validation.csv",
        report_path=ROOT / "results/reports/stage_05_calculate_robust_validation.json",
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "05-calculate-robust-validation",
        _run,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES,),
    )
