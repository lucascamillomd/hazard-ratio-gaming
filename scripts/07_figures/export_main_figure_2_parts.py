"""Render Main Figure 2 from its atomic inputs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from hrgaming import paths
from hrgaming.configuration import EffectiveAnalysisConfig, load_analysis
from hrgaming.figures.common.export_runner import preflight_managed_inventory
from hrgaming.figures.common.icons import ICON_ROOT
from hrgaming.figures.production import export_groups_for_family, render_atomic_figure_payloads
from hrgaming.producer_provenance import (
    build_producer_context,
    output_payloads,
    scoped_manifest_path,
)
from hrgaming.stage_provenance import publish_stage

_FAMILY = "main_figure_2"
_STANDARD_REPORT_NAME = "stage_07_export_main_figure_2_parts.json"


def main(
    *,
    source_data_dir: Path = paths.FIGURE_DATA,
    output_root: Path = paths.FIGURES,
    stage_publisher: Callable[[Any, Path, Any], object] = publish_stage,
    defer_publication: bool = False,
    analysis: EffectiveAnalysisConfig | None = None,
) -> dict[str, dict[str, Path]]:
    """Render the atomic inputs and publish the whole figure family in one transaction."""
    configured = load_analysis() if analysis is None else analysis
    source_data_dir, output_root = Path(source_data_dir), Path(output_root)
    groups = export_groups_for_family(configured, _FAMILY)
    preflight_managed_inventory(groups, output_root)
    source_paths = tuple(
        source_data_dir / spec.sources[0]
        for group in groups
        for spec in group.specs.values()
        if spec.sources
    )
    report = scoped_manifest_path(
        paths.REPORTS / _STANDARD_REPORT_NAME,
        output_root=output_root,
        canonical_output_root=paths.FIGURES,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    context = build_producer_context(
        "07.export_main_figure_2_parts",
        configured,
        inputs=source_paths,
        implementation_sources=(
            ICON_ROOT,
            Path(__file__),
            Path(render_atomic_figure_payloads.__code__.co_filename),
        ),
        package_names=("hrgaming", "matplotlib", "numpy", "pandas", "Pillow"),
    )
    payloads = render_atomic_figure_payloads(
        configured,
        family=_FAMILY,
        figure_data_dir=source_data_dir,
        output_root=output_root,
    )
    stage_publisher(output_payloads(payloads), report, context)
    if not defer_publication:
        preflight_managed_inventory(groups, output_root)
    return {
        spec.key: {
            fmt: output_root / spec.group / fmt / f"{spec.key}.{fmt}"
            for fmt in ("svg", "pdf", "tiff", "png")
        }
        for group in groups
        for spec in group.specs.values()
    }


if __name__ == "__main__":
    main()
