"""Smoke tests for Stage 07: every registered figure part builds and one exports.

Each part is built from its committed atomic CSV under ``results/figure_data``,
exactly as the Stage 07 runner builds it. The tests assert only that the build
runs and yields a drawable figure; they pin no dimension, label or colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import requires_committed_results
from figure_fixtures import intervals

from hrgaming.configuration import load_analysis
from hrgaming.figures.atomic_data import load_atomic_part_inputs, serialize_atomic_figure_payloads
from hrgaming.figures.common.export_runner import ExportGroup
from hrgaming.figures.common.part_contract import close_part_figure
from hrgaming.figures.common.registry import publication_part_registry
from hrgaming.figures.extended_data_figure_7.panels import build_extended_data_7_part
from hrgaming.figures.production import (
    FIGURE_FAMILIES,
    export_groups_for_family,
    render_atomic_figure_payloads,
)
from hrgaming.paths import FIGURE_DATA

_FIGURES = (
    "main_figure_1",
    "main_figure_2",
    *(f"extended_data_figure_{number}" for number in range(1, 10)),
)


def _build(key: str, spec, group, analysis):
    """Build one part from its committed atomic CSV as the Stage 07 runner does."""
    inputs: dict[str, Any] = {}
    for source in spec.sources:
        inputs = load_atomic_part_inputs(key, FIGURE_DATA / source, analysis=analysis)
    if "illustration" in inputs:
        inputs["illustration_source"] = inputs.pop("illustration")
    return group.builder(key, **inputs, atomic=True)


@pytest.mark.parametrize("figure", _FIGURES)
@requires_committed_results
def test_every_part_of_the_figure_builds_from_committed_data(figure: str) -> None:
    """Every registered part of one figure builds and draws without error."""
    analysis = load_analysis()
    built = 0
    for family in FIGURE_FAMILIES:
        for group in export_groups_for_family(analysis, family):
            for key, spec in group.specs.items():
                if spec.group != figure:
                    continue
                fig = _build(key, spec, group, analysis)
                try:
                    fig.canvas.draw()
                    width, height = fig.get_size_inches()
                    assert width > 0 and height > 0, key
                    assert fig.get_children(), key
                finally:
                    close_part_figure(fig)
                built += 1
    assert built > 0


def test_one_part_exports_all_four_formats_as_bytes(tmp_path: Path, monkeypatch) -> None:
    """A single atomic part renders to non-empty svg, pdf, tiff and png payloads."""
    analysis = load_analysis()
    key = "edf7_nhanes_iii_clock_intervals"
    spec = publication_part_registry()[key]
    monkeypatch.setattr(
        "hrgaming.figures.production.export_groups_for_family",
        lambda _analysis, _family: (
            ExportGroup(
                {key: spec},
                lambda asset_key, **inputs: build_extended_data_7_part(asset_key, **inputs),
            ),
        ),
    )
    payloads = serialize_atomic_figure_payloads(
        {"extended_data_figure_7_intervals.csv": intervals()},
        {key: spec},
        analysis=analysis,
        root=tmp_path / "figure_data",
    )
    path, payload = next(iter(payloads.items()))
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    rendered = render_atomic_figure_payloads(
        analysis,
        family="extended_data",
        figure_data_dir=tmp_path / "figure_data",
        output_root=tmp_path / "figures",
    )
    assert {path.suffix for path in rendered} == {".svg", ".pdf", ".tiff", ".png"}
    assert all(rendered.values())


@pytest.mark.parametrize(
    ("figure", "key"),
    [
        ("extended_data_figure_2", "edf2_monotone_proteomic_dose_hr"),
        ("extended_data_figure_3", "edf3_monotone_hr_ratio_vs_delta_r2d"),
    ],
)
@requires_committed_results
def test_frame_scope_counts_registry_biological_cohorts(figure: str, key: str) -> None:
    """Dataset labels are not cohorts, so frames from one registry cohort count once."""
    from hrgaming.analysis_frames import declared_biological_cohorts
    from hrgaming.figures.atomic_data import load_atomic_part_inputs

    analysis = load_analysis()
    for family in FIGURE_FAMILIES:
        for group in export_groups_for_family(analysis, family):
            spec = group.specs.get(key)
            if spec is None:
                continue
            fig = _build(key, spec, group, analysis)
            try:
                datasets = set()
                for source in spec.sources:
                    inputs = load_atomic_part_inputs(key, FIGURE_DATA / source, analysis=analysis)
                    for value in inputs.values():
                        if hasattr(value, "columns") and "dataset" in value.columns:
                            datasets |= set(value["dataset"])
                cohorts = {declared_biological_cohorts()[dataset] for dataset in datasets}
                assert len(cohorts) < len(datasets)
                assert fig._hrgaming_biological_cohort_count == len(cohorts)
            finally:
                close_part_figure(fig)
            return
    pytest.fail(f"{figure} part {key} is not registered")


def test_biological_cohort_count_accepts_any_iterable() -> None:
    """A one-pass iterator counts the same as a list (it is consumed once)."""
    from hrgaming.figures.common.encodings import biological_cohort_count

    datasets = ["NHANES_IV", "NHANES_DNAM", "MESA_PROTEOME_T2D", "MESA_RNA_T2D", "GSE224218"]
    assert biological_cohort_count(datasets) == 3
    assert biological_cohort_count(iter(datasets)) == 3
    assert biological_cohort_count(dataset for dataset in datasets) == 3
