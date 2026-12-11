#!/usr/bin/env python3
"""Write the Extended Data Fig. 8 PH panel sources from the validated PH source only."""

from pathlib import Path

import pandas as pd

from hrgaming.configuration import load_analysis
from hrgaming.figures import atomic_data
from hrgaming.figures.common.registry import publication_part_registry
from hrgaming.paths import FIGURE_DATA, FIGURE_INTERMEDIATES, ROOT
from hrgaming.producer_provenance import build_producer_context, output_payloads
from hrgaming.stage_provenance import publish_stage


def main() -> None:
    """Validate and publish only the four PH panel sources and their provenance."""
    analysis = load_analysis()
    source_path = FIGURE_INTERMEDIATES / "extended_data_figure_8_ph.csv"
    source = pd.read_csv(source_path)
    registry = {
        key: spec
        for key, spec in publication_part_registry().items()
        if spec.group == "extended_data_figure_8"
    }
    payloads = atomic_data.serialize_atomic_figure_payloads(
        {source_path.name: source}, registry, analysis=analysis, root=FIGURE_DATA
    )
    context = build_producer_context(
        "06.calculate_figure_source_data",
        analysis,
        inputs=(source_path,),
        implementation_sources=(Path(__file__), Path(atomic_data.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "statsmodels"),
    )
    publish_stage(
        output_payloads(payloads),
        ROOT / "results/reports/stage_06_project_ph_source_data.json",
        context,
    )
    print(f"wrote {len(payloads)} ED8 panel sources; other sources unchanged")


if __name__ == "__main__":
    main()
