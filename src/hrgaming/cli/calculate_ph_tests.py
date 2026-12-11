#!/usr/bin/env python3
"""Run the fixed-state proportional-hazards tests."""

from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.figures.extended_data_figure_8.data import ed8_planned_family_n
from hrgaming.paths import (
    LOGS,
    PROCESSED,
    REPOSITORY_FIGURE_INTERMEDIATES,
    REPOSITORY_TABLES,
    ROOT,
    ensure_dirs,
)
from hrgaming.producer_provenance import adopted_analysis_input_identities, build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.producers.ph import (  # re-exported in __all__
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
    PH_COLUMNS,
    PH_OUTPUT_COLUMNS,
    CoxPHFitter,
    _coherent_ph_result,
    _expected_ph_rows,
    _serialize_output_pair,
    _validate_ph_result_coherence,
    _write_output_pair,
    ph_p,
    ph_rows,
    ph_test_result,
    validate_ph_source,
)
from hrgaming.stage_logging import run_stage

__all__ = [
    "ED8_ADJUSTMENT_POLICY",
    "ED8_PH_COLUMNS",
    "PH_COLUMNS",
    "PH_OUTPUT_COLUMNS",
    "CoxPHFitter",
    "_coherent_ph_result",
    "_expected_ph_rows",
    "_serialize_output_pair",
    "_validate_ph_result_coherence",
    "_write_output_pair",
    "ed8_planned_family_n",
    "main",
    "ph_p",
    "ph_rows",
    "ph_test_result",
    "validate_ph_source",
]

_STANDARD_REPORT = ROOT / "results/reports/stage_04_calculate_ph_tests.json"
_INTERIM_SOURCE = REPOSITORY_FIGURE_INTERMEDIATES / "extended_data_figure_8_ph.csv"


def main() -> None:
    """Load the versioned settings, then publish the PH table and its figure source."""
    ensure_dirs()
    analysis = load_analysis()
    context = build_producer_context(
        "04.calculate_ph_tests",
        analysis,
        inputs=(
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        input_identities=adopted_analysis_input_identities(),
        implementation_sources=(Path(__file__), Path(ph_rows.__code__.co_filename)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "statsmodels"),
    )
    producer.produce_ph(
        iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
        producer.PhAnalysisParams(
            analysis.tcga_skcm, analysis.tcga_normal, analysis.fixed_attacks, analysis.pyaging
        ),
        context,
        table_path=REPOSITORY_TABLES / "ph_assumption_tests.csv",
        source_path=_INTERIM_SOURCE,
        report_path=_STANDARD_REPORT,
        log=print,
    )


if __name__ == "__main__":
    run_stage(
        "04-calculate-ph-tests",
        main,
        log_dir=LOGS,
        config_paths=(*analysis_config_paths(ROOT), ROOT / "config/datasets.yaml"),
        inputs=(PROCESSED,),
        outputs=(REPOSITORY_TABLES / "ph_assumption_tests.csv", _INTERIM_SOURCE),
    )
