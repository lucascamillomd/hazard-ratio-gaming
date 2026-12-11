"""Run the fixed, prespecified hazard-ratio gaming analysis."""

from pathlib import Path

import hrgaming.analysis.gaming as gaming
from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, PROCESSED, REPOSITORY_TABLES, ROOT, ensure_dirs
from hrgaming.producer_provenance import (
    adopted_analysis_input_identities,
    build_producer_context,
)
from hrgaming.producers import analysis as producer
from hrgaming.stage_logging import run_stage


def _run() -> None:
    """Load one effective config and publish the declared gaming table."""
    ensure_dirs()
    analysis = load_analysis()
    context = build_producer_context(
        "04.calculate_gaming",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(gaming.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines"),
    )
    producer.produce_gaming(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.FixedAnalysisParams(
            analysis.tcga_skcm,
            analysis.tcga_normal,
            analysis.fixed_attacks,
            analysis.cox_fit,
            analysis.pyaging,
        ),
        context,
        table_path=REPOSITORY_TABLES / "all_gaming_results.csv",
        report_path=ROOT / "results/reports/stage_04_calculate_gaming.json",
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "04-calculate-gaming",
        _run,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES / "all_gaming_results.csv",),
    )
