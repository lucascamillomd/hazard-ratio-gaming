"""Build the figure review contact sheets and record them in the visual evidence."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from hrgaming.configuration import load_analysis
from hrgaming.figures.common.part_contract import load_figure_identifier_mapping
from hrgaming.paths import ROOT
from hrgaming.producer_provenance import (
    build_producer_context,
    output_payloads,
    scoped_manifest_path,
)
from hrgaming.stage_provenance import publish_stage

_COLUMNS = 3
_ROWS = 3
_TILE = (800, 620)
_MARGIN = 24
_LABEL_HEIGHT = 42
_STANDARD_REPORT_NAME = "stage_08_build_figure_visual_evidence.json"


def _sheet_bytes(paths: list[Path], stems: list[str]) -> bytes:
    tile_width, tile_height = _TILE
    sheet = Image.new("RGB", (_COLUMNS * tile_width, _ROWS * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (path, stem) in enumerate(zip(paths, stems, strict=True)):
        row, column = divmod(index, _COLUMNS)
        left, top = column * tile_width, row * tile_height
        with Image.open(path) as source:
            panel = ImageOps.contain(
                source.convert("RGB"),
                (tile_width - 2 * _MARGIN, tile_height - _LABEL_HEIGHT - 2 * _MARGIN),
            )
        x = left + (tile_width - panel.width) // 2
        y = top + _MARGIN
        sheet.paste(panel, (x, y))
        draw.text((left + _MARGIN, top + tile_height - _LABEL_HEIGHT), stem, fill="black")
        draw.rectangle((left, top, left + tile_width - 1, top + tile_height - 1), outline="#888888")
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", compress_level=9, optimize=False)
    return buffer.getvalue()


def main() -> int:
    """Generate the contact sheets and update their byte identities in one transaction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--visual-observations", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir or root / "results/reports/figure_qa_contact_sheets"
    evidence = json.loads(args.visual_observations.read_text(encoding="utf-8"))
    mapping = load_figure_identifier_mapping()
    output_dir.mkdir(parents=True, exist_ok=True)
    sheets: list[dict[str, object]] = []
    batch = _COLUMNS * _ROWS
    expected_names = {
        f"sheet_{index + 1:02d}.png" for index in range((len(mapping.assets) + batch - 1) // batch)
    }
    unexpected = {path.name for path in output_dir.iterdir() if path.name not in expected_names}
    if unexpected:
        raise ValueError(
            f"contact-sheet directory contains undeclared entries: {sorted(unexpected)}"
        )
    payloads: dict[Path, bytes] = {}
    png_inputs: list[Path] = []
    for offset in range(0, len(mapping.assets), batch):
        assets = mapping.assets[offset : offset + batch]
        stems = [asset.key for asset in assets]
        paths = [root / asset.format_paths["png"] for asset in assets]
        png_inputs.extend(paths)
        data = _sheet_bytes(paths, stems)
        path = output_dir / f"sheet_{offset // batch + 1:02d}.png"
        payloads[path] = data
        sheets.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "asset_stems": stems,
            }
        )
    evidence["contact_sheets"] = sheets
    payloads[args.visual_observations] = (
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    manifest = scoped_manifest_path(
        root / "results/reports" / _STANDARD_REPORT_NAME,
        output_root=output_dir,
        canonical_output_root=root / "results/reports/figure_qa_contact_sheets",
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    context = build_producer_context(
        "08.build_figure_visual_evidence",
        load_analysis(),
        inputs=(args.visual_observations, *png_inputs),
        implementation_sources=(Path(__file__),),
        package_names=("hrgaming", "Pillow"),
    )
    publish_stage(output_payloads(payloads), manifest, context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
