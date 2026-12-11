"""Check that exported SVG text keeps its spaces and that the two rasters set text alike."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from conftest import requires_committed_results
from PIL import Image

from hrgaming.figures.common.export import _normalize_svg, export_figure
from hrgaming.figures.common.qa_report import audit_raster_pair
from hrgaming.paths import ROOT

FIGURES = ROOT / "results/figures"
TEXT_LEAF = re.compile(r"(<(text|tspan)\b[^>]*>)([^<]*)</\2>")


def _collapsible_text(svg: str) -> list[str]:
    """Return text whose leading, trailing or doubled spaces an SVG viewer would collapse."""
    return [
        content
        for opening, _tag, content in TEXT_LEAF.findall(svg)
        if (content != content.strip(" ") or "  " in content)
        and 'xml:space="preserve"' not in opening
    ]


def test_normalized_svg_preserves_significant_text_spaces(tmp_path: Path) -> None:
    """Spaced code tokens survive normalization; plain text is left untouched."""
    path = tmp_path / "code.svg"
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<text x="0" style="font: 6px \'DejaVu Sans\'">for</text>'
        '<text x="9" style="font: 6px \'DejaVu Sans\'"> t  in</text>'
        '<text x="30" style="font: 6px \'DejaVu Sans\'">taus]</text>'
        "</svg>\n"
    )
    _normalize_svg(path)
    svg = path.read_text()
    assert _collapsible_text(svg) == []
    assert 'xml:space="preserve"> t  in</text>' in svg
    assert svg.count("xml:space=") == 1


def test_every_exported_svg_keeps_its_significant_text_spaces() -> None:
    """No delivered SVG loses layout spaces (otherwise ``for t in taus`` reads ``fort  intaus``)."""
    offenders = {
        path.relative_to(ROOT).as_posix(): collapsible
        for path in sorted(FIGURES.glob("*/svg/*.svg"))
        if (collapsible := _collapsible_text(path.read_text()))
    }
    assert offenders == {}


@requires_committed_results
def test_robust_hr_comparison_rasters_agree() -> None:
    """The 300-dpi PNG and 600-dpi TIFF of the long-titled panel pass the pair audit."""
    stem = "mf2_robust_hr_comparison"
    audit = audit_raster_pair(
        (FIGURES / f"main_figure_2/png/{stem}.png").read_bytes(),
        (FIGURES / f"main_figure_2/tiff/{stem}.tiff").read_bytes(),
    )
    assert audit["status"] == "pass", audit


def _ink_right_edge_mm(path: Path) -> float:
    with Image.open(path) as image:
        ink = np.asarray(image.convert("L")) < 128
        dpi = image.info["dpi"][0]
    return float(np.flatnonzero(ink.any(axis=0))[-1] + 1) / dpi * 25.4


def test_raster_text_width_does_not_depend_on_the_export_resolution(tmp_path: Path) -> None:
    """A long bold line ends at the same place in both rasters (hinting is off)."""
    fig = plt.figure(figsize=(70 / 25.4, 8 / 25.4))
    fig.text(0.02, 0.3, "Robust HR before and after hacking", fontsize=7, fontweight="bold")
    try:
        outputs = export_figure(fig, "long_title", root=tmp_path)
    finally:
        plt.close(fig)
    drift = abs(_ink_right_edge_mm(outputs["png"]) - _ink_right_edge_mm(outputs["tiff"]))
    assert drift < 0.15
