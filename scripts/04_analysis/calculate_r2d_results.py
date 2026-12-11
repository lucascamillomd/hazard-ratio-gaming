#!/usr/bin/env python3
"""Compute the exploratory Royston-Sauerbrei D and R2_D table."""

from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, PROCESSED, REPOSITORY_TABLES, ROOT, ensure_dirs
from hrgaming.producer_provenance import adopted_analysis_input_identities, build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.producers.r2d import (  # re-exported in __all__
    R2D_RESULT_COLUMNS,
    _validate_declared_scope,
    r2d_frame_rows,
    serialize_r2d_results,
    write_r2d_results,
)
from hrgaming.stage_logging import run_stage

__all__ = [
    "R2D_RESULT_COLUMNS",
    "_validate_declared_scope",
    "main",
    "r2d_frame_rows",
    "serialize_r2d_results",
    "write_r2d_results",
]


def main() -> None:
    """Load the fixed states and sweep grids, then publish the complete R2_D table."""
    ensure_dirs()
    analysis = load_analysis()
    context = build_producer_context(
        "04.calculate_r2d_results",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(r2d_frame_rows.__code__.co_filename)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "scipy"),
    )
    producer.produce_r2d_results(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.R2dAnalysisParams(
            analysis.tcga_skcm,
            analysis.tcga_normal,
            analysis.fixed_attacks,
            producer.SweepDosesParams(analysis.sweeps.log1p_doses, analysis.sweeps.age_blend_doses),
            analysis.cox_fit,
            analysis.pyaging,
        ),
        context,
        table_path=REPOSITORY_TABLES / "r2d_results.csv",
        report_path=ROOT / "results/reports/stage_04_calculate_r2d_results.json",
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "04-calculate-r2d-results",
        main,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES / "r2d_results.csv",),
    )
