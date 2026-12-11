#!/usr/bin/env python3
"""Write the Main Figure 1 and 2 atomic CSVs and their mapping READMEs from frozen tables.

The worked quantiles and the age-blend residual density curves come from the adopted
NHANES III blood-chemistry frame. The other inputs are the frozen Stage 04/05 tables and
the registered Synapse author-entry snapshot. No other cohort is refitted.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hrgaming import figure_source_data
from hrgaming.analysis_frames import iter_bloodchem_analysis_frames
from hrgaming.configuration import load_analysis
from hrgaming.figures import atomic_data
from hrgaming.figures.common.registry import publication_part_registry
from hrgaming.figures.common.source_data import (
    build_dose_summary,
    build_interval_source,
    build_robust_summary,
)
from hrgaming.figures.main_figure_1.data import build_age_blend_residual_density
from hrgaming.figures.main_figure_1.leaderboard import AUTHOR_ENTRIES_PATH
from hrgaming.figures.main_figure_2.illustration import (
    transform_illustration_data,
    validate_illustration_source,
)
from hrgaming.paths import FIGURE_DATA, ROOT, TABLES
from hrgaming.producer_provenance import build_producer_context, output_payloads
from hrgaming.source_data_contracts import render_atomic_readme_payloads
from hrgaming.stage_provenance import publish_stage


def main() -> None:
    """Publish all Main Figure 1 and Main Figure 2 atomic CSVs and all mapping READMEs."""
    analysis = load_analysis()
    nhanes_frames = [
        frame
        for frame in iter_bloodchem_analysis_frames("NHANES_III", analysis.pyaging)
        if frame.clock == "phenoage"
    ]
    if len(nhanes_frames) != 1:
        raise RuntimeError(f"expected one NHANES_III/phenoage frame, found {len(nhanes_frames)}")
    target = nhanes_frames[0]

    gaming_path = TABLES / "all_gaming_results.csv"
    sweeps_path = TABLES / "gaming_sweeps.csv"
    forest_path = TABLES / "forest_hr_ci.csv"
    robust_path = TABLES / "robust_validation.csv"
    nhanes_path = ROOT / "data/processed/bloodchem/NHANES_III.csv"

    worked, _ = figure_source_data.build_worked_example(target, analysis)
    residual_density = build_age_blend_residual_density(target)
    effects = figure_source_data.build_main_figure_2_effects(
        pd.read_csv(gaming_path), analysis.fixed_attacks
    )
    dose_detail, dose_summary = build_dose_summary(
        pd.read_csv(sweeps_path), analysis.quartiles, analysis.sweeps
    )
    intervals = build_interval_source(pd.read_csv(forest_path), analysis.fixed_attacks)
    robust = build_robust_summary(pd.read_csv(robust_path), config=analysis.robust_hr)
    schematic = validate_illustration_source(
        transform_illustration_data(
            config=analysis.robust_hr,
            illustration=analysis.figure_illustration,
        ),
        config=analysis.robust_hr,
        illustration=analysis.figure_illustration,
    )

    sources = {
        "main_figure_1_worked_example.csv": worked,
        "main_figure_1_age_blend_residual.csv": residual_density,
        "main_figure_2_effects.csv": effects,
        "main_figure_2_robust_summary.csv": robust,
        "main_figure_2_robust_schematic.csv": schematic,
        "extended_data_figure_2_dose_detail.csv": dose_detail,
        "extended_data_figure_2_dose_summary.csv": dose_summary,
        "extended_data_figure_7_intervals.csv": intervals,
    }
    registry = {
        key: spec
        for key, spec in publication_part_registry().items()
        if spec.group in ("main_figure_1", "main_figure_2")
    }
    payloads = {
        **atomic_data.serialize_atomic_figure_payloads(
            sources, registry, analysis=analysis, root=FIGURE_DATA
        ),
        **render_atomic_readme_payloads(root=FIGURE_DATA),
    }
    inputs = (gaming_path, sweeps_path, forest_path, robust_path, nhanes_path, AUTHOR_ENTRIES_PATH)
    context = build_producer_context(
        "06.calculate_figure_source_data",
        analysis,
        inputs=inputs,
        implementation_sources=(Path(__file__), Path(atomic_data.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "scipy", "statsmodels"),
    )
    publish_stage(
        output_payloads(payloads),
        ROOT / "results/reports/stage_06_project_mf1_analytic_source_data.json",
        context,
    )
    print(f"wrote {len(payloads)} MF1/MF2 atomic CSVs and mapping READMEs")


if __name__ == "__main__":
    main()
