"""Build the complete declared figure package and publish it in one transaction."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, cast

from hrgaming import paths
from hrgaming.configuration import EffectiveAnalysisConfig, load_analysis
from hrgaming.figures.common.icons import ICON_ROOT
from hrgaming.figures.common.registry import expected_publication_formats
from hrgaming.producer_provenance import (
    build_producer_context,
    output_payloads,
    scoped_manifest_path,
)
from hrgaming.stage_provenance import (
    OutputPayload,
    publish_stage,
    render_stage_manifest,
)

_EXPORTERS = (
    ("_hrgaming_export_mf1", "export_main_figure_1_parts.py"),
    ("_hrgaming_export_mf2", "export_main_figure_2_parts.py"),
    ("_hrgaming_export_ed", "export_extended_data_parts.py"),
)
_STANDARD_REPORTS = {
    "stage_07_export_main_figure_1_parts.json",
    "stage_07_export_main_figure_2_parts.json",
    "stage_07_export_extended_data_parts.json",
}
_AGGREGATE_REPORT = "stage_07_export_all_figure_parts.json"


def _as_output_payloads(payloads: object) -> tuple[OutputPayload, ...]:
    if isinstance(payloads, Mapping):
        if any(not isinstance(path, Path) for path in payloads) or any(
            not isinstance(value, bytes) for value in payloads.values()
        ):
            raise TypeError("figure package mapping requires Path-to-bytes payloads")
        return output_payloads(cast("Mapping[Path, bytes]", payloads))
    records = tuple(payloads) if isinstance(payloads, Iterable) else ()
    if not records or any(not isinstance(item, OutputPayload) for item in records):
        raise TypeError("figure package capture requires exact output payload records")
    return cast("tuple[OutputPayload, ...]", records)


def coordinate_builders(
    builders: Iterable[Callable[[Callable[[object, Path, object], None]], object]],
    *,
    publisher: Callable[[dict[Path, bytes]], object],
    manifest_renderer: Callable[[object, object], bytes] | None = None,
) -> dict[Path, bytes]:
    """Collect the payloads of every stage, then pass them to one whole-package publisher."""
    collected: dict[Path, bytes] = {}
    render_manifest = manifest_renderer or (
        lambda records, context: render_stage_manifest(
            cast("Iterable[OutputPayload]", records), context
        )
    )

    def capture(payloads: object, manifest_path: Path, context: object) -> None:
        records = _as_output_payloads(payloads)
        additions = {record.destination: record.payload for record in records}
        additions[Path(manifest_path)] = render_manifest(records, context)
        overlap = set(collected).intersection(additions)
        if overlap:
            raise ValueError(f"duplicate whole-package figure destination: {sorted(overlap)!r}")
        collected.update(additions)

    for builder in builders:
        builder(capture)
    publisher(collected)
    return collected


def _load_exporter(name: str, filename: str) -> Any:
    source = Path(__file__).with_name(filename)
    spec = spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load figure exporter: {source}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(
    *,
    source_data_dir: Path = paths.FIGURE_DATA,
    output_root: Path = paths.FIGURES,
    analysis: EffectiveAnalysisConfig | None = None,
) -> None:
    """Render Main Figures 1 and 2 and the Extended Data figures, then publish them together."""
    source_data_dir = Path(source_data_dir)
    output_root = Path(output_root)
    configured = load_analysis() if analysis is None else analysis
    exporters = tuple(_load_exporter(name, filename) for name, filename in _EXPORTERS)
    builders = tuple(
        lambda capture, exporter=exporter: exporter.main(
            source_data_dir=source_data_dir,
            output_root=output_root,
            stage_publisher=capture,
            defer_publication=True,
            analysis=configured,
        )
        for exporter in exporters
    )
    context = build_producer_context(
        "07.export_all_figure_parts",
        configured,
        inputs=(source_data_dir,),
        implementation_sources=(
            ICON_ROOT,
            Path(__file__),
            *(Path(__file__).with_name(filename) for _, filename in _EXPORTERS),
        ),
        package_names=("hrgaming", "matplotlib", "numpy", "pandas", "Pillow"),
    )
    aggregate_report = scoped_manifest_path(
        paths.REPORTS / _AGGREGATE_REPORT,
        output_root=output_root,
        canonical_output_root=paths.FIGURES,
    )
    aggregate_report.parent.mkdir(parents=True, exist_ok=True)

    def publish_complete(payloads: dict[Path, bytes]) -> None:
        figure_paths = {
            path for path in payloads if path.suffix in {".svg", ".pdf", ".png", ".tiff"}
        }
        report_names = {path.name for path in payloads if path.suffix == ".json"}
        if (
            len(figure_paths) != expected_publication_formats()
            or report_names != _STANDARD_REPORTS
            or len(payloads) != expected_publication_formats() + len(_STANDARD_REPORTS)
        ):
            raise RuntimeError("whole-package figure publication inventory drift")
        missing: list[Path] = []
        for parent in sorted(
            {path.parent for path in (*payloads, aggregate_report)},
            key=lambda path: len(path.parts),
        ):
            cursor = parent
            chain: list[Path] = []
            while not cursor.exists():
                chain.append(cursor)
                cursor = cursor.parent
            for directory in reversed(chain):
                directory.mkdir()
                missing.append(directory)
        try:
            publish_stage(output_payloads(payloads), aggregate_report, context)
        except BaseException:
            for directory in sorted(missing, key=lambda path: len(path.parts), reverse=True):
                if directory.exists() and not any(directory.iterdir()):
                    directory.rmdir()
            raise

    coordinate_builders(builders, publisher=publish_complete)


if __name__ == "__main__":
    main()
