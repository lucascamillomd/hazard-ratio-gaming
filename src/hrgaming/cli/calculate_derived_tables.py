#!/usr/bin/env python3
"""Compute the four validated descriptive tables."""

from pathlib import Path

import pandas as pd

from hrgaming.configuration import load_analysis
from hrgaming.paths import ROOT, TABLES, ensure_dirs
from hrgaming.producer_provenance import build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.producers.derived import (  # re-exported in __all__
    _DERIVED_TABLE_COLUMNS,
    _DERIVED_TABLE_KEYS,
    SCORE_ONLY,
    build_derived_tables,
    serialize_derived_tables,
    write_derived_tables,
)

__all__ = [
    "SCORE_ONLY",
    "_DERIVED_TABLE_COLUMNS",
    "_DERIVED_TABLE_KEYS",
    "build_derived_tables",
    "main",
    "pd",
    "serialize_derived_tables",
    "write_derived_tables",
]


def main() -> None:
    """Load the configured quartiles and fixed attacks, then publish all four tables at once."""
    ensure_dirs()
    analysis = load_analysis()
    input_path = TABLES / "all_gaming_results.csv"
    context = build_producer_context(
        "05.calculate_derived_tables",
        analysis,
        inputs=(
            input_path,
            ROOT / "results/reports/analysis_population_golden.json",
            ROOT / "results/reports/processed_checkpoint_adoption.json",
        ),
        implementation_sources=(Path(__file__), Path(build_derived_tables.__code__.co_filename)),
        package_names=("hrgaming", "numpy", "pandas"),
    )
    producer.produce_derived(
        producer.DerivedAnalysisParams(
            analysis.quartiles, analysis.fixed_attacks, analysis.pyaging
        ),
        context,
        input_path=input_path,
        table_paths={name: TABLES / name for name in _DERIVED_TABLE_COLUMNS},
        report_path=ROOT / "results/reports/stage_05_calculate_derived_tables.json",
        log=print,
    )


if __name__ == "__main__":
    main()
