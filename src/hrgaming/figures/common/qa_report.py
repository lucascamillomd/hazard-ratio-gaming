"""Deterministic QA report over every publication figure asset."""

from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import cast

from PIL import Image, ImageChops, ImageFilter, ImageStat

from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.figures.common.part_contract import load_figure_identifier_mapping
from hrgaming.figures.common.registry import (
    expected_publication_assets,
    expected_publication_formats,
    publication_part_registry,
)
from hrgaming.figures.common.rendered_qa import audit_pdf_bytes, audit_svg_bytes

_MEDIA_BOX = re.compile(rb"/MediaBox\s*\[\s*0(?:\.0*)?\s+0(?:\.0*)?\s+([0-9.]+)\s+([0-9.]+)\s*\]")


def _identity(path: Path, root: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _vector_audit(path: Path, width_mm: float, height_mm: float) -> dict[str, object]:
    if path.suffix == ".svg":
        root = ET.fromstring(path.read_bytes())
        width = float(root.attrib["width"].removesuffix("pt")) * 25.4 / 72.0
        height = float(root.attrib["height"].removesuffix("pt")) * 25.4 / 72.0
        text_nodes = sum(node.tag.rsplit("}", 1)[-1] == "text" for node in root.iter())
        audit = audit_svg_bytes(path.read_bytes())
        return {
            "text_auditable": audit.auditable,
            "editable_text": text_nodes > 0,
            "text_nodes": text_nodes,
            "minimum_text_pt": audit.minimum_found_pt,
            "below_5_pt": audit.below_minimum_count,
            "warnings": list(audit.warnings),
            "width_mm": width,
            "height_mm": height,
            "dimensions_pass": abs(width - width_mm) < 0.02 and abs(height - height_mm) < 0.02,
        }
    data = path.read_bytes()
    media = _MEDIA_BOX.search(data)
    audit = audit_pdf_bytes(data)
    if media is None:
        raise ValueError(f"PDF lacks MediaBox: {path}")
    width = float(media.group(1)) * 25.4 / 72.0
    height = float(media.group(2)) * 25.4 / 72.0
    return {
        "text_auditable": audit.auditable,
        "editable_text": audit.auditable and audit.text_run_count > 0,
        "text_runs": audit.text_run_count,
        "minimum_text_pt": audit.minimum_found_pt,
        "below_5_pt": audit.below_minimum_count,
        "warnings": list(audit.warnings),
        "width_mm": width,
        "height_mm": height,
        "dimensions_pass": abs(width - width_mm) < 0.02 and abs(height - height_mm) < 0.02,
    }


def _raster_audit(path: Path, width_mm: float, height_mm: float) -> dict[str, object]:
    with Image.open(path) as image:
        image.load()
        dpi = tuple(float(value) for value in image.info.get("dpi", (0.0, 0.0)))
        expected = 600.0 if path.suffix == ".tiff" else 300.0
        width = image.width / dpi[0] * 25.4 if dpi[0] else 0.0
        height = image.height / dpi[1] * 25.4 if dpi[1] else 0.0
        return {
            "format": image.format,
            "mode": image.mode,
            "pixels": [image.width, image.height],
            "dpi": list(dpi),
            "dpi_pass": all(abs(value - expected) < 0.2 for value in dpi),
            "width_mm": width,
            "height_mm": height,
            "dimensions_pass": abs(width - width_mm) < 0.1 and abs(height - height_mm) < 0.1,
        }


def audit_raster_pair(png_bytes: bytes, tiff_bytes: bytes) -> dict[str, object]:
    """Compare the PNG and TIFF deliveries after resampling the TIFF to the PNG pixel grid."""
    with (
        Image.open(io.BytesIO(png_bytes)) as png_source,
        Image.open(io.BytesIO(tiff_bytes)) as tiff_source,
    ):
        png = png_source.convert("RGB")
        tiff = tiff_source.convert("RGB")
        png_dpi = tuple(float(value) for value in png_source.info.get("dpi", (0.0, 0.0)))
        tiff_dpi = tuple(float(value) for value in tiff_source.info.get("dpi", (0.0, 0.0)))
        png_mm = (
            png.width / png_dpi[0] * 25.4 if png_dpi[0] else 0.0,
            png.height / png_dpi[1] * 25.4 if png_dpi[1] else 0.0,
        )
        tiff_mm = (
            tiff.width / tiff_dpi[0] * 25.4 if tiff_dpi[0] else 0.0,
            tiff.height / tiff_dpi[1] * 25.4 if tiff_dpi[1] else 0.0,
        )
        dimensions_match = all(
            abs(left - right) < 0.1 for left, right in zip(png_mm, tiff_mm, strict=True)
        )
        normalized_tiff = tiff.resize(png.size, Image.Resampling.LANCZOS)
        difference = ImageChops.difference(png, normalized_tiff)
        normalized_difference = sum(ImageStat.Stat(difference).mean) / (3.0 * 255.0)
        png_gray = png.convert("L")
        tiff_gray = normalized_tiff.convert("L")
        localized_difference = ImageChops.difference(
            png_gray.filter(ImageFilter.GaussianBlur(2)),
            tiff_gray.filter(ImageFilter.GaussianBlur(2)),
        )
        tile_width = max(16, min(48, png.width // 12))
        tile_height = max(16, min(48, png.height // 12))
        localized_maximum = max(
            ImageStat.Stat(
                localized_difference.crop(
                    (x, y, min(x + tile_width, png.width), min(y + tile_height, png.height))
                )
            ).mean[0]
            / 255.0
            for y in range(0, png.height, tile_height)
            for x in range(0, png.width, tile_width)
        )
        axis_difference = ImageChops.difference(
            png_gray.filter(ImageFilter.GaussianBlur(1)),
            tiff_gray.filter(ImageFilter.GaussianBlur(1)),
        )
        row_extrema = cast(
            tuple[int, int],
            axis_difference.resize((1, png.height), Image.Resampling.BOX).getextrema(),
        )
        column_extrema = cast(
            tuple[int, int],
            axis_difference.resize((png.width, 1), Image.Resampling.BOX).getextrema(),
        )
        maximum_axis_mean = max(max(row_extrema), max(column_extrema)) / 255.0
        import numpy as np

        registration_scale = min(1.0, 512.0 / max(png.size))
        registration_size = (
            max(1, round(png.width * registration_scale)),
            max(1, round(png.height * registration_scale)),
        )
        left_registration = png_gray.resize(registration_size, Image.Resampling.LANCZOS)
        right_registration = tiff_gray.resize(registration_size, Image.Resampling.LANCZOS)
        left_array = np.asarray(
            left_registration.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32
        )
        right_array = np.asarray(
            right_registration.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32
        )
        translation_scores: list[tuple[float, int, int]] = []
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                height, width = left_array.shape
                top, bottom = max(0, dy), min(height, height + dy)
                left, right = max(0, dx), min(width, width + dx)
                score = float(
                    np.mean(
                        np.abs(
                            left_array[top:bottom, left:right]
                            - right_array[top - dy : bottom - dy, left - dx : right - dx]
                        )
                    )
                    / 255.0
                )
                translation_scores.append((score, dx, dy))
        best_score, best_dx, best_dy = min(translation_scores)
        aligned_score = next(score for score, dx, dy in translation_scores if dx == 0 and dy == 0)
        translation_improvement = aligned_score - best_score
        png_bbox = png.convert("L").point(lambda value: 255 if value < 245 else 0).getbbox()
        tiff_bbox = (
            normalized_tiff.convert("L").point(lambda value: 255 if value < 245 else 0).getbbox()
        )
    if png_bbox is None or tiff_bbox is None:
        ink_bbox_iou = 0.0
    else:
        left = max(png_bbox[0], tiff_bbox[0])
        top = max(png_bbox[1], tiff_bbox[1])
        right = min(png_bbox[2], tiff_bbox[2])
        bottom = min(png_bbox[3], tiff_bbox[3])
        intersection = max(0, right - left) * max(0, bottom - top)
        png_area = (png_bbox[2] - png_bbox[0]) * (png_bbox[3] - png_bbox[1])
        tiff_area = (tiff_bbox[2] - tiff_bbox[0]) * (tiff_bbox[3] - tiff_bbox[1])
        ink_bbox_iou = intersection / (png_area + tiff_area - intersection)
    structural_match = (
        localized_maximum <= 0.22
        and maximum_axis_mean <= 0.30
        and ((best_dx, best_dy) == (0, 0) or translation_improvement <= 0.003)
    )
    passed = (
        dimensions_match
        and ink_bbox_iou >= 0.95
        and normalized_difference <= 0.06
        and structural_match
    )
    return {
        "dimensions_match": dimensions_match,
        "ink_bbox_iou": ink_bbox_iou,
        "normalized_mean_absolute_difference": normalized_difference,
        "localized_maximum_mean_difference": localized_maximum,
        "maximum_axis_mean_difference": maximum_axis_mean,
        "best_translation_normalized_px": [best_dx, best_dy],
        "translation_improvement": translation_improvement,
        "structural_match": structural_match,
        "status": "pass" if passed else "fail",
    }


_STATISTICS = {
    "main_figure_1": (
        "algebraic/displayed estimate",
        "model interval where shown",
        "participant or analysis frame",
    ),
    "main_figure_2": (
        "median or displayed estimate",
        "IQR/model interval where shown",
        "analysis frame",
    ),
    "extended_data_figure_1": (
        "displayed estimate",
        "model intervals are not drawn",
        "NHANES III recoding candidate",
    ),
    "extended_data_figure_2": (
        "displayed estimate",
        "model interval where shown",
        "analysis frame and dose",
    ),
    "extended_data_figure_3": (
        "median signed R²_D or displayed estimate",
        "median/IQR; null-floor band on dose panels (descriptive P in the legend)",
        "analysis frame (and dose on dose panels)",
    ),
    "extended_data_figure_4": (
        "displayed estimate",
        "model confidence interval/P value state",
        "clock within cohort",
    ),
    "extended_data_figure_5": (
        "median HR, mean ln bias or median ln HR ratio",
        "2.5-97.5% replicate quantiles; mean bias +/-1.96 MCSE",
        "simulation cell of {replicates} replicates in one synthetic family",
    ),
    "extended_data_figure_6": (
        "HR ratio within one estimator",
        "paired frame estimates; no ratio confidence interval",
        "analysis frame; cohort arms may be dependent",
    ),
    "extended_data_figure_7": (
        "displayed estimate",
        "model confidence interval",
        "clock within cohort",
    ),
    "extended_data_figure_8": ("PH test state", "raw/BH multiplicity state", "declared model test"),
    "extended_data_figure_9": (
        "binned mean and smooth",
        "diagnostic band",
        "participant within analysis frame",
    ),
}


def qa_statistics(group: str) -> tuple[str, str, str]:
    """Return a group's centre, spread and replicate descriptions with the replicate count."""
    replicates = load_analysis().known_hr_simulation.replicates
    center, spread, replicate = _STATISTICS[group]
    return center, spread, replicate.format(replicates=replicates)


_VISUAL_DETAIL_FIELDS = (
    "claim_observed",
    "center_summary_observed",
    "spread_interval_observed",
    "replicate_unit_observed",
    "labels_units",
    "clipping_collisions",
    "visual_hierarchy",
    "accessible_encodings",
    "editability",
    "axes_scales_nonestimable",
    "final_size_status",
    "reviewer_notes",
    "warning_disposition",
)
_VISUAL_BOOLEAN_FIELDS = ("svg_opened", "pdf_opened", "png_final_size", "tiff_final_size")


def validate_visual_evidence(
    evidence: dict[str, object], *, expected_assets: tuple[str, ...], root: Path | None = None
) -> dict[str, dict[str, object]]:
    """Validate the recorded visual observation of each asset and the contact sheets it cites."""
    if evidence.get("schema_version") != "1.0.0":
        raise ValueError("visual evidence schema_version must be 1.0.0")
    if (
        not isinstance(evidence.get("inspection_method"), str)
        or not str(evidence["inspection_method"]).strip()
    ):
        raise ValueError("visual evidence inspection_method must be nonblank")
    observations = evidence.get("observations")
    if not isinstance(observations, list) or len(observations) != len(expected_assets):
        raise ValueError("visual evidence must contain exactly one observation per asset")
    observed_assets = tuple(item.get("asset") for item in observations if isinstance(item, dict))
    if observed_assets != expected_assets:
        raise ValueError("visual observations must have the exact mapped asset order")
    by_asset: dict[str, dict[str, object]] = {}
    canonical_paths = {
        migration.key: migration.format_paths
        for migration in load_figure_identifier_mapping().assets
    }
    for item in observations:
        if not isinstance(item, dict):
            raise ValueError("each visual observation must be an object")
        typed_item = cast(dict[str, object], item)
        asset = str(typed_item["asset"])
        if typed_item.get("status") != "pass":
            raise ValueError(f"{asset}: visual observation status is not pass")
        for field in _VISUAL_BOOLEAN_FIELDS:
            if typed_item.get(field) is not True:
                raise ValueError(f"{asset}: {field} must record an explicit true observation")
        for field in _VISUAL_DETAIL_FIELDS:
            value = typed_item.get(field)
            if not isinstance(value, str) or not value.strip() or asset not in value:
                raise ValueError(f"{asset}: {field} must be nonblank and asset-specific")
        normalized_details = {
            " ".join(str(typed_item[field]).replace(asset, "").lower().split())
            for field in _VISUAL_DETAIL_FIELDS
        }
        if len(normalized_details) < 10:
            raise ValueError(f"{asset}: visual checks must contain differentiated observations")

        format_inspections = typed_item.get("format_inspections")
        if not isinstance(format_inspections, dict) or set(format_inspections) != {
            "svg",
            "pdf",
            "png",
            "tiff",
        }:
            raise ValueError(f"{asset}: format_inspections must bind svg, pdf, png, and tiff")
        typed_inspections = cast(dict[str, object], format_inspections)
        for format_name in ("svg", "pdf", "png", "tiff"):
            inspected = typed_inspections[format_name]
            if not isinstance(inspected, dict):
                raise ValueError(f"{asset}: {format_name} format inspection must be an object")
            path_text = inspected.get("path")
            opened_with = inspected.get("opened_with")
            observation = inspected.get("observation")
            if (
                not isinstance(path_text, str)
                or not path_text
                or not isinstance(opened_with, str)
                or not opened_with.strip()
                or not isinstance(observation, str)
                or asset not in observation
                or format_name not in observation.lower()
            ):
                raise ValueError(f"{asset}: incomplete {format_name} format inspection")
            expected = canonical_paths.get(asset, {}).get(format_name)
            if expected is not None and path_text != expected:
                raise ValueError(f"{asset}: {format_name} inspection path is not canonical")
            if root is not None:
                identity = _identity(root / path_text, root)
                if any(inspected.get(key) != identity[key] for key in ("size_bytes", "sha256")):
                    raise ValueError(f"{asset}: format inspection identity is stale: {path_text}")
        by_asset[asset] = typed_item

    if len(by_asset) > 1:
        for field in _VISUAL_DETAIL_FIELDS:
            signatures = {
                " ".join(str(record[field]).replace(asset, "").lower().split())
                for asset, record in by_asset.items()
            }
            if len(signatures) != len(by_asset):
                raise ValueError(f"{field}: cross-asset boilerplate is not inspection evidence")

    sheets = evidence.get("contact_sheets")
    if not isinstance(sheets, list) or (root is not None and not sheets):
        raise ValueError("visual evidence contact_sheets must be a list")
    covered: list[str] = []
    for sheet in sheets:
        if not isinstance(sheet, dict):
            raise ValueError("each contact-sheet record must be an object")
        path_text = sheet.get("path")
        stems = sheet.get("asset_stems")
        if not isinstance(path_text, str) or not path_text or not isinstance(stems, list):
            raise ValueError("contact-sheet path and asset_stems are required")
        covered.extend(str(stem) for stem in stems)
        if root is not None:
            identity = _identity(root / path_text, root)
            if any(sheet.get(key) != identity[key] for key in ("size_bytes", "sha256")):
                raise ValueError(f"contact-sheet identity is stale: {path_text}")
    if sheets and tuple(covered) != expected_assets:
        raise ValueError("contact sheets must cover every asset exactly once in mapped order")
    return by_asset


def build_figure_qa(
    root: Path,
    *,
    source_audit: dict[str, object],
    visual_evidence: dict[str, object],
    visual_evidence_path: Path,
) -> dict[str, object]:
    """Build the deterministic QA report over every asset and format, with pass or fail statuses."""
    root = root.resolve()
    mapping = load_figure_identifier_mapping()
    registry = publication_part_registry()
    expected_assets = tuple(asset.key for asset in mapping.assets)
    visual_by_asset = validate_visual_evidence(
        visual_evidence, expected_assets=expected_assets, root=root
    )
    assets: list[dict[str, object]] = []
    automated_flags: list[bool] = []
    visual_flags: list[bool] = []
    format_count = 0
    for migration in mapping.assets:
        spec = registry[migration.key]
        formats: dict[str, object] = {}
        for format_name, relative in migration.format_paths.items():
            path = root / relative
            detail = (
                _vector_audit(path, spec.width_mm, spec.height_mm)
                if format_name in {"svg", "pdf"}
                else _raster_audit(path, spec.width_mm, spec.height_mm)
            )
            formats[format_name] = {**_identity(path, root), **detail}
            format_count += 1
            automated_flags.append(bool(detail.get("dimensions_pass")))
            if format_name in {"svg", "pdf"}:
                automated_flags.append(bool(detail.get("editable_text")))
            else:
                automated_flags.append(bool(detail.get("dpi_pass")))
            if format_name in {"svg", "pdf"}:
                automated_flags.append(bool(detail.get("text_auditable")))
                automated_flags.append(detail.get("below_5_pt") == 0)
        center, spread, replicate = qa_statistics(spec.group)
        raster_consistency = audit_raster_pair(
            (root / migration.format_paths["png"]).read_bytes(),
            (root / migration.format_paths["tiff"]).read_bytes(),
        )
        automated_flags.append(raster_consistency["status"] == "pass")
        observation = visual_by_asset[migration.key]
        visual_pass = observation.get("status") == "pass"
        visual_flags.append(visual_pass)
        assets.append(
            {
                "asset": migration.key,
                "group": spec.group,
                "claim": spec.title,
                "source_data": list(spec.sources),
                "dimensions_mm": [spec.width_mm, spec.height_mm],
                "center_summary": center,
                "spread_interval": spread,
                "replicate_unit": replicate,
                "raster_consistency": raster_consistency,
                "formats": formats,
                "visual_inspection": observation,
            }
        )
    config_paths = (
        root / "pyproject.toml",
        root / "config/figure_identifier_mapping.json",
        *analysis_config_paths(root),
        root / "docs/FIGURE_CONTRACT.md",
    )
    source_paths = sorted(
        path
        for path in (root / "results/figure_data").rglob("*")
        if path.is_file() and path.name != "README.md"
    )
    from hrgaming.figures.common.icons import icon_asset_paths

    code_paths = sorted(
        (
            *(root / "src/hrgaming/figures").rglob("*.py"),
            *icon_asset_paths(root),
            *(root / "scripts/07_figures").glob("*.py"),
            root / "src/hrgaming/cleanup.py",
            root / "src/hrgaming/io.py",
            root / "src/hrgaming/producer_provenance.py",
            root / "src/hrgaming/stage_provenance.py",
            root / "src/hrgaming/verification_cleanroom.py",
            root / "scripts/08_verification/audit_figure_sources.py",
            root / "scripts/08_verification/audit_pdf_glyphs.py",
            root / "scripts/08_verification/build_figure_contact_sheets.py",
            root / "scripts/08_verification/build_figure_qa.py",
            root / "scripts/08_verification/clean_generated.py",
            root / "scripts/08_verification/verify_ci_cleanroom.py",
            root / "scripts/08_verification/verify_outputs.py",
        )
    )
    automated_pass = (
        source_audit.get("status") == "pass"
        and len(assets) == expected_publication_assets()
        and format_count == expected_publication_formats()
        and all(automated_flags)
    )
    visual_pass = all(visual_flags)
    return {
        "schema_version": "1.0.0",
        "mapping_version": mapping.mapping_version,
        "backend": "python",
        "expected_asset_count": expected_publication_assets(),
        "expected_format_count": expected_publication_formats(),
        "configuration_identities": [_identity(path, root) for path in config_paths],
        "code_identities": [_identity(path, root) for path in code_paths],
        "source_data_identities": [_identity(path, root) for path in source_paths],
        "visual_evidence_identity": _identity(visual_evidence_path, root),
        "contact_sheets": visual_evidence["contact_sheets"],
        "visual_method": visual_evidence["inspection_method"],
        "source_audit": source_audit,
        "assets": assets,
        "automated_status": "pass" if automated_pass else "fail",
        "visual_status": "pass" if visual_pass else "fail",
        "overall_status": "pass" if automated_pass and visual_pass else "fail",
    }


def render_figure_qa(report: dict[str, object]) -> bytes:
    """Serialize a QA report as deterministic JSON bytes."""
    return (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
