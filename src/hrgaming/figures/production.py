"""Render Stage 07 figures from atomic panel CSVs into bytes without writing files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from hrgaming.configuration import AnalysisConfig
from hrgaming.figures.common.export import FigureExportTransaction
from hrgaming.figures.common.export_runner import ExportGroup, export_atomic_package
from hrgaming.figures.common.part_contract import close_part_figure, export_part
from hrgaming.figures.extended_data_figure_1.panels import (
    EXTENDED_DATA_1_PART_SPECS,
    build_extended_data_1_part,
)
from hrgaming.figures.extended_data_figure_2.panels import (
    EXTENDED_DATA_2_PART_SPECS,
    build_extended_data_2_part,
)
from hrgaming.figures.extended_data_figure_3.panels import (
    EXTENDED_DATA_3_PART_SPECS,
    build_extended_data_3_part,
)
from hrgaming.figures.extended_data_figure_4.panels import (
    EXTENDED_DATA_4_PART_SPECS,
    build_extended_data_4_part,
)
from hrgaming.figures.extended_data_figure_5.panels import (
    EXTENDED_DATA_5_PART_SPECS,
    build_extended_data_5_part,
)
from hrgaming.figures.extended_data_figure_6.panels import (
    EXTENDED_DATA_6_PART_SPECS,
    build_extended_data_6_part,
)
from hrgaming.figures.extended_data_figure_7.panels import (
    EXTENDED_DATA_7_PART_SPECS,
    build_extended_data_7_part,
)
from hrgaming.figures.extended_data_figure_8.panels import (
    EXTENDED_DATA_8_PART_SPECS,
    build_extended_data_8_part,
)
from hrgaming.figures.extended_data_figure_9.panels import (
    build_extended_data_9_part,
    extended_data_9_part_specs,
)
from hrgaming.figures.main_figure_1.panels import (
    MAIN_FIGURE_1_PART_SPECS,
    build_main_figure_1_part,
)
from hrgaming.figures.main_figure_2.panels import (
    MAIN_FIGURE_2_PART_SPECS,
    build_main_figure_2_part,
)

FIGURE_FAMILIES = ("main_figure_1", "main_figure_2", "extended_data")
_FORMATS = ("svg", "pdf", "tiff", "png")


def export_groups_for_family(analysis: AnalysisConfig, family: str) -> tuple[ExportGroup, ...]:
    """Return the export groups of one figure family, bound to the given analysis configuration."""
    if family == "main_figure_1":
        return (
            ExportGroup(
                MAIN_FIGURE_1_PART_SPECS,
                lambda key, **inputs: build_main_figure_1_part(
                    key,
                    quartiles=analysis.quartiles,
                    sweeps=analysis.sweeps,
                    fixed_attacks=analysis.fixed_attacks,
                    **inputs,
                ),
            ),
        )
    if family == "main_figure_2":
        return (
            ExportGroup(
                MAIN_FIGURE_2_PART_SPECS,
                lambda key, **inputs: build_main_figure_2_part(
                    key,
                    robust_config=analysis.robust_hr,
                    illustration_config=analysis.figure_illustration,
                    quartiles=analysis.quartiles,
                    **inputs,
                ),
            ),
        )
    if family == "extended_data":
        return (
            ExportGroup(
                EXTENDED_DATA_1_PART_SPECS,
                lambda key, **inputs: build_extended_data_1_part(
                    key, quartiles=analysis.quartiles, sweeps=analysis.sweeps, **inputs
                ),
            ),
            ExportGroup(
                EXTENDED_DATA_2_PART_SPECS,
                lambda key, **inputs: build_extended_data_2_part(
                    key, quartiles=analysis.quartiles, sweeps=analysis.sweeps, **inputs
                ),
            ),
            ExportGroup(
                EXTENDED_DATA_3_PART_SPECS,
                lambda key, **inputs: build_extended_data_3_part(
                    key, quartiles=analysis.quartiles, sweeps=analysis.sweeps, **inputs
                ),
            ),
            ExportGroup(EXTENDED_DATA_4_PART_SPECS, build_extended_data_4_part),
            ExportGroup(EXTENDED_DATA_5_PART_SPECS, build_extended_data_5_part),
            ExportGroup(EXTENDED_DATA_6_PART_SPECS, build_extended_data_6_part),
            ExportGroup(EXTENDED_DATA_7_PART_SPECS, build_extended_data_7_part),
            ExportGroup(EXTENDED_DATA_8_PART_SPECS, build_extended_data_8_part),
            ExportGroup(
                extended_data_9_part_specs(),
                lambda key, **inputs: build_extended_data_9_part(
                    key, config=analysis.martingale, **inputs
                ),
            ),
        )
    raise ValueError(f"unknown figure export family: {family}")


def expected_figure_paths(groups: tuple[ExportGroup, ...], root: Path) -> set[Path]:
    """Return the output path of every registered part in every delivery format."""
    return {
        Path(root) / spec.group / fmt / f"{spec.key}.{fmt}"
        for group in groups
        for spec in group.specs.values()
        for fmt in _FORMATS
    }


def render_atomic_figure_payloads(
    analysis: AnalysisConfig,
    *,
    family: str,
    figure_data_dir: Path,
    output_root: Path,
) -> dict[Path, bytes]:
    """Render one family's atomic CSVs and return the bytes of every format, unpublished."""
    groups = export_groups_for_family(analysis, family)
    expected = expected_figure_paths(groups, output_root)
    captured: dict[Path, bytes] = {}

    def capture(payloads: Mapping[Path, bytes]) -> None:
        if captured:
            raise RuntimeError("atomic figure family was captured more than once")
        captured.update(payloads)

    export_atomic_package(
        groups,
        analysis=analysis,
        figure_data_dir=figure_data_dir,
        root=output_root,
        expected_paths=expected,
        package_name=family,
        transaction_factory=FigureExportTransaction,
        exporter=export_part,
        closer=close_part_figure,
        publisher=capture,
        verify_published=False,
    )
    if set(captured) != expected:
        raise RuntimeError("atomic figure family rendered an incomplete inventory")
    return captured
