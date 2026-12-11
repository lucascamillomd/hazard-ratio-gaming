"""Verify an isolated rebuild against the committed publication and its scientific contracts.

The script compares against HEAD, so staged changes count as differences, and it
checks the full Git status. SVG and PDF files must match byte for byte. The
cross-architecture option compares decoded 8-bit raster pixels within the fixed
channel and changed-pixel limits defined below. All other files must still match
exactly. Publication rebuilds require the Arial font.

Exit codes: 0 verified, 1 verification failure, 2 usage or internal error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, cast

from hrgaming.analysis_frames import (
    declared_biological_cohorts,
    declared_dataset_endpoints,
    declared_dataset_modalities,
    declared_frame_keys,
    declared_frame_modalities,
    declared_scope,
)
from hrgaming.configuration import ANALYSIS_CONCERNS, load_analysis
from hrgaming.figures.common.style import arial_font_substitution
from hrgaming.output_manifest import validate_output_manifest
from hrgaming.secure_files import read_regular_bytes, regular_file_inventory
from hrgaming.source_data_contracts import (
    canonical_source_readme_paths,
    parse_contract_block,
    source_data_readme_contracts,
)

# Formats whose container bytes are not portable but whose pixels must be.
_RASTER_SUFFIXES = frozenset({".png", ".tiff"})
_PUBLICATION_FIGURE_PREFIX = ("results", "figures")
_PUBLICATION_ROOTS = ("figures", "tables", "figure_data")
_FIGURE_FORMATS = ("png", "svg", "pdf", "tiff")
_EXPECTED_TABLES = frozenset(
    {
        "all_gaming_results.csv",
        "cross_dataset_gaming_summary.csv",
        "forest_hr_ci.csv",
        "gaming_per_dataset_method.csv",
        "gaming_per_dataset_method_avg.csv",
        "gaming_sweeps.csv",
        "method_summary.csv",
        "ph_assumption_tests.csv",
        "r2d_results.csv",
        "robust_validation.csv",
        "frame_diagnostics.csv",
        "known_hr_simulation_truth.csv",
        "known_hr_simulation_replicates.csv",
        "known_hr_simulation_summary.csv",
        "cpgpt_repeatability.csv",
        "cpgpt_repeatability.md",
        # Stage 04/05 tables for the in-repository frames. The merge step combines them
        # with the external frames to make the published tables above.
        *(
            f"in_repository/{name}"
            for name in (
                "all_gaming_results.csv",
                "forest_hr_ci.csv",
                "gaming_sweeps.csv",
                "ph_assumption_tests.csv",
                "r2d_results.csv",
                "robust_validation.csv",
            )
        ),
    }
)
_SOURCE_README_REQUIRED_TEXT = (
    "Producer stage",
    "Variables and units",
    "Row grain",
    "Population and exclusions",
    "Source ownership",
    "Scientific limitations",
    "atomic inventory",
)

# Cross-architecture raster tolerance, applied only under --pixel-compare-rasters.
#
# Agg composites in floating point, and matplotlib's Agg is compiled per wheel, so the
# macOS/arm64 and manylinux/x86_64 builds can round an antialiased channel differently.
# On a 108-asset comparison set run on CI, the largest channel difference was 2/255, at
# 78 of 1,014,942 pixels (0.0077%) in mf2_robust_schematic.png. The image with the most
# changed pixels was the matching TIFF, at 163 of 4,060,996 pixels (0.0040%) with a
# largest channel difference of 1. No element rendered differently.
#
# The fraction cap is about 6.5 times the largest observed fraction. A real regression
# would have to move every pixel it touches by at most 2/255 and touch under 0.05% of the
# image to pass. The main safeguard is that this is not the only check. SVG and PDF must
# still match byte for byte, and any change to the data, geometry, style or colour changes
# the vector output, which that check catches. Only the rasterizer can produce a
# difference that appears in the rasters alone.
#
# The tolerance applies to 8-bit rasters only. A delta of 2 is two quantization steps for
# uint8, but for a float raster it could span the whole value range, so float rasters
# must still match exactly.
_MAX_CHANNEL_DELTA = 2
_MAX_CHANGED_FRACTION = 0.0005  # 0.05%


class RasterVerdict(NamedTuple):
    """The outcome of comparing one raster against HEAD.

    Attributes:
        ok (bool): Whether the raster is acceptable.
        detail (str | None): None only when the pixels are identical. Otherwise it
            describes the difference, whether tolerated or fatal.
    """

    ok: bool
    detail: str | None


class GitError(RuntimeError):
    """Raised when a git command fails. The verifier never treats it as success."""


class PixelCompareError(RuntimeError):
    """Raised when a raster cannot be decoded. The verifier never treats it as success."""


@dataclass(frozen=True)
class OutputInventoryReport:
    """Counts confirmed by the repository-wide check of scientific outputs.

    Attributes:
        frames: Unique dataset-modality-clock-endpoint analysis frames.
        biological_cohorts: Independent biological cohort identifiers.
        cohort_modality_arms: Cohort-modality analysis arms in the declaration.
        figure_assets: Atomic assets declared in the figure registry.
        figure_files: Publication figure files across the four formats.
        table_files: Declared final CSV tables.
        source_data_files: Figure source-data CSV files.
        manifest_outputs: Outputs listed in the manifest, excluding reports.
        source_mapped_assets: Figure assets checked against the source tuple in the
            registry (an empty tuple for conceptual assets).
    """

    frames: int
    biological_cohorts: int
    cohort_modality_arms: int
    figure_assets: int
    figure_files: int
    table_files: int
    source_data_files: int
    manifest_outputs: int
    source_mapped_assets: int


class ScopeCounts(NamedTuple):
    """Publication scope counts derived from ``config/analysis/scope.yaml``.

    Attributes:
        frames: Declared dataset-clock analysis frames.
        fixed_attack_rows: Frame-by-method rows of ``all_gaming_results.csv``.
        biological_cohorts: Independent biological cohorts.
        arms: Cohort-modality analysis arms.
    """

    frames: int
    fixed_attack_rows: int
    biological_cohorts: int
    arms: int


_FIXED_ATTACK_METHODS = ("monotone", "age_blend")


def expected_scope_counts() -> ScopeCounts:
    """Return the scope counts the output inventory must contain."""
    scope = declared_scope()
    return ScopeCounts(
        frames=scope.expected_frames,
        fixed_attack_rows=scope.expected_frames * len(_FIXED_ATTACK_METHODS),
        biological_cohorts=scope.expected_biological_cohorts,
        arms=scope.expected_arms,
    )


def _publication_paths(manifest: Collection[str]) -> list[str]:
    """Return the manifest entries under the publication roots, in manifest order.

    ``manifest`` holds repository-relative paths with either separator. The result is
    the subset under ``results/{figures,tables,figure_data}/``, with POSIX separators.
    """
    paths: list[str] = []
    source_readmes: frozenset[str] | None = None
    for path in manifest:
        normalized = Path(path).as_posix()
        parts = Path(normalized).parts
        if (
            normalized != path
            or "\\" in path
            or Path(normalized).is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError("publication manifest paths must be exact repository-relative paths")
        if source_readmes is None:
            source_readmes = canonical_source_readme_paths()
        is_source_readme = normalized in source_readmes
        if (
            len(parts) >= 3
            and parts[0] == "results"
            and parts[1] in _PUBLICATION_ROOTS
            and not is_source_readme
        ):
            paths.append(normalized)
    return paths


def _read_csv_rows(root: Path, relative: str) -> list[dict[str, str]]:
    """Read a nonempty CSV as rows of strings for the contract checks."""
    try:
        text = read_regular_bytes(root, relative).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"required inventory table is unreadable: {relative}") from exc
    if not rows:
        raise ValueError(f"required inventory table is empty: {relative}")
    return rows


def _require_fields(rows: list[dict[str, str]], fields: Collection[str], label: str) -> None:
    """Check that the table has every named metadata field before reading its rows."""
    missing = sorted(set(fields).difference(rows[0]))
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")


def _parse_bool(value: str, *, field: str) -> bool:
    """Parse a CSV boolean, rejecting any value other than an explicit true or false."""
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{field} must contain explicit true/false values")


def verify_output_inventory(root: Path, manifest: Collection[str]) -> OutputInventoryReport:
    """Verify the scientific and publication outputs without changing any file.

    Args:
        root: Repository root containing the committed result tables and figure tree.
        manifest: Repository-relative paths being verified. It may include report files,
            but the publication manifest covers only figures, tables and source data.

    Returns:
        The output counts, once every scope, dependence, format and mapping check passes.

    Raises:
        ValueError: If any scope metadata or output differs from the declaration.
    """
    from hrgaming.figures.common.part_contract import (
        FigurePartSpec,
        load_figure_identifier_mapping,
    )
    from hrgaming.figures.common.registry import (
        expected_figure_data_files,
        expected_publication_assets,
        expected_publication_formats,
        publication_part_registry,
    )

    counts = expected_scope_counts()

    resolved = root.resolve()
    normalized = tuple(Path(path).as_posix() for path in manifest)
    if len(normalized) != len(set(normalized)):
        raise ValueError("output manifest contains duplicate paths")
    publication = set(_publication_paths(normalized))

    registry = publication_part_registry()
    if len(registry) != expected_publication_assets():
        raise ValueError(
            f"figure registry must declare exactly {expected_publication_assets()} semantic assets"
        )
    specs: dict[str, FigurePartSpec] = {}
    for key, candidate in registry.items():
        if not isinstance(candidate, FigurePartSpec):
            raise ValueError(f"figure registry entry {key!r} has an invalid contract type")
        specs[key] = candidate
    expected_figures = {
        f"results/figures/{spec.group}/{fmt}/{key}.{fmt}"
        for key, spec in specs.items()
        for fmt in _FIGURE_FORMATS
    }
    actual_figures = {path for path in publication if path.startswith("results/figures/")}
    if actual_figures != expected_figures:
        missing = len(expected_figures.difference(actual_figures))
        extra = len(actual_figures.difference(expected_figures))
        raise ValueError(
            f"figure inventory must contain exactly {expected_publication_assets()} registry "
            "assets in each of "
            f"png/svg/pdf/tiff (missing={missing}, extra={extra})"
        )

    mapping = load_figure_identifier_mapping()
    expected_sources = {source for group in mapping.groups for source in group.source_data_paths}
    if len(expected_sources) != expected_figure_data_files():
        raise ValueError(
            f"figure mapping must declare exactly {expected_figure_data_files()} unique atomic "
            "figure-data files"
        )
    figure_sources = {source for asset in mapping.assets for source in asset.source_data_paths}
    if not figure_sources.issubset(expected_sources):
        raise ValueError("every figure asset source must resolve to one canonical owner")
    for key, spec in specs.items():
        mapped = mapping.asset_by_key[key]
        expected_references = tuple(
            Path(path).relative_to("results/figure_data").as_posix()
            for path in mapped.source_data_paths
        )
        if spec.source_references != expected_references:
            raise ValueError("figure part source traceability does not match the mapping")
    actual_sources = {path for path in publication if path.startswith("results/figure_data/")}
    if actual_sources != expected_sources:
        raise ValueError("source-data inventory must contain the exact canonical owner layout")
    source_entries = set(regular_file_inventory(resolved, "results/figure_data"))
    if (resolved / "results/source_data").exists():
        raise ValueError("retired source-data layout must be absent")
    contracts = source_data_readme_contracts()
    readme_paths = canonical_source_readme_paths()
    observed_readmes = {path for path in source_entries if path.endswith("/README.md")}
    if observed_readmes != readme_paths:
        raise ValueError("source-data owner README inventory is not exact")
    for readme in sorted(readme_paths):
        try:
            text = read_regular_bytes(resolved, readme).decode("utf-8")
        except (ValueError, UnicodeError) as exc:
            raise ValueError(
                f"source-data owner README is missing or unreadable: {readme}"
            ) from exc
        if any(
            fragment not in text
            for fragment in (
                f"Mapping version: `{mapping.mapping_version}`",
                *_SOURCE_README_REQUIRED_TEXT,
            )
        ):
            raise ValueError(f"source-data owner README is incomplete: {readme}")
        group = Path(readme).parts[2]
        if parse_contract_block(text) != contracts[group]:
            raise ValueError(f"source-data owner README mapping contract is not exact: {readme}")
    payload_paths = source_entries.difference(readme_paths)
    if payload_paths != expected_sources:
        raise ValueError(
            "source-data filesystem contains missing, duplicate, or undeclared payloads"
        )

    expected_tables = {f"results/tables/{name}" for name in _EXPECTED_TABLES}
    actual_tables = {path for path in publication if path.startswith("results/tables/")}
    if actual_tables != expected_tables:
        raise ValueError("table inventory must contain the exact declared tables and sidecars")
    if publication != expected_figures | expected_sources | expected_tables:
        raise ValueError("deterministic output manifest must contain the exact declared outputs")

    gaming = _read_csv_rows(resolved, "results/tables/all_gaming_results.csv")
    frame_fields = ("dataset", "modality", "clock", "primary_endpoint", "method")
    _require_fields(gaming, frame_fields, "all_gaming_results.csv")
    observed_frame_order = tuple(
        dict.fromkeys(
            (row["dataset"], row["modality"], row["clock"], row["primary_endpoint"])
            for row in gaming
        )
    )
    frame_modalities = declared_frame_modalities()
    dataset_endpoints = declared_dataset_endpoints()
    expected_frame_order = tuple(
        (dataset, frame_modalities[(dataset, clock)], clock, dataset_endpoints[dataset])
        for dataset, clock in declared_frame_keys()
    )
    if observed_frame_order != expected_frame_order or len(observed_frame_order) != counts.frames:
        raise ValueError(
            f"output inventory must contain the exact {counts.frames} declared analysis frames"
        )
    expected_frame_methods = {
        (*frame, method) for frame in expected_frame_order for method in _FIXED_ATTACK_METHODS
    }
    observed_frame_methods = [
        (
            row["dataset"],
            row["modality"],
            row["clock"],
            row["primary_endpoint"],
            row["method"],
        )
        for row in gaming
    ]
    if (
        len(observed_frame_methods) != counts.fixed_attack_rows
        or len(set(observed_frame_methods)) != counts.fixed_attack_rows
        or set(observed_frame_methods) != expected_frame_methods
    ):
        raise ValueError(
            "output inventory must contain the exact unique canonical frame-by-method product"
        )
    methods_by_frame: dict[tuple[str, str, str, str], set[str]] = {}
    for row in gaming:
        key = (row["dataset"], row["modality"], row["clock"], row["primary_endpoint"])
        methods_by_frame.setdefault(key, set()).add(row["method"])
    if any(methods != {"monotone", "age_blend"} for methods in methods_by_frame.values()):
        raise ValueError("each declared analysis frame must contain both fixed attack methods")

    arms = _read_csv_rows(resolved, "results/tables/cross_dataset_gaming_summary.csv")
    arm_fields = (
        "dataset",
        "modality",
        "biological_cohort_id",
        "analysis_arm_id",
        "dependence_group",
        "independent_evidence_unit",
        "dependent_modality_arms",
        "analysis_unit",
        "independent_replications",
    )
    _require_fields(arms, arm_fields, "cross_dataset_gaming_summary.csv")
    arm_keys = {(row["dataset"], row["modality"]) for row in arms}
    cohorts = {row["biological_cohort_id"] for row in arms}
    dataset_modalities = declared_dataset_modalities()
    expected_arm_keys = {
        (dataset, modality)
        for dataset, modalities in dataset_modalities.items()
        for modality in modalities
    }
    # The registry's dependence field defines biological identity. A cohort drawn from
    # another registered cohort (NHANES_DNAM from NHANES_IV) counts as that cohort, and
    # arms that share a biological cohort are dependent.
    biological = declared_biological_cohorts()
    cohort_arms: dict[str, int] = {}
    for dataset, modalities in dataset_modalities.items():
        cohort_arms[biological[dataset]] = cohort_arms.get(biological[dataset], 0) + len(modalities)
    if (
        len(arms) != len(arm_keys)
        or arm_keys != expected_arm_keys
        or len(arm_keys) != counts.arms
        or len(cohorts) != counts.biological_cohorts
    ):
        raise ValueError(
            f"output inventory must contain the exact {counts.biological_cohorts} biological "
            f"cohorts and {counts.arms} declared arms"
        )
    for row in arms:
        dataset = row["dataset"]
        modality = row["modality"]
        dependent = _parse_bool(row["dependent_modality_arms"], field="dependent_modality_arms")
        independent = _parse_bool(row["independent_replications"], field="independent_replications")
        if (
            row["biological_cohort_id"] != biological[dataset]
            or row["analysis_arm_id"] != f"{dataset}::{modality}"
            or row["dependence_group"] != biological[dataset]
            or row["independent_evidence_unit"] != "biological_cohort"
            or row["analysis_unit"] != "modality_arm"
            or independent
            or dependent != (cohort_arms[biological[dataset]] > 1)
        ):
            raise ValueError("cohort-arm metadata must encode dependence and non-replication")
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        expected_tcga_arms = {(dataset, modality) for modality in dataset_modalities[dataset]}
        tcga_arms = {arm for arm in arm_keys if arm[0] == dataset}
        if tcga_arms != expected_tcga_arms:
            raise ValueError(f"{dataset} must expose exactly its declared modality arms")
    contains_dependence = any(count > 1 for count in cohort_arms.values())

    method_summary = _read_csv_rows(resolved, "results/tables/method_summary.csv")
    summary_fields = (
        "method",
        "n_frames",
        "n_biological_cohorts",
        "n_modality_arms",
        "analysis_unit",
        "contains_within_cohort_dependence",
        "independent_replications",
        "independent_evidence_unit",
    )
    _require_fields(method_summary, summary_fields, "method_summary.csv")
    summary_methods = [row["method"] for row in method_summary]
    if len(summary_methods) != 2 or set(summary_methods) != {
        "monotone",
        "age_blend",
    }:
        raise ValueError("output inventory must contain the exact unique two-row method summary")
    for row in method_summary:
        if (
            row["n_frames"] != str(counts.frames)
            or row["n_biological_cohorts"] != str(counts.biological_cohorts)
            or row["n_modality_arms"] != str(counts.arms)
            or row["analysis_unit"] != "dataset_clock_frame"
            or _parse_bool(
                row["contains_within_cohort_dependence"],
                field="contains_within_cohort_dependence",
            )
            != contains_dependence
            or _parse_bool(row["independent_replications"], field="independent_replications")
            or row["independent_evidence_unit"] != "biological_cohort"
        ):
            raise ValueError(
                "method summary must preserve exact scope and non-replication metadata"
            )

    return OutputInventoryReport(
        frames=counts.frames,
        biological_cohorts=counts.biological_cohorts,
        cohort_modality_arms=counts.arms,
        figure_assets=expected_publication_assets(),
        figure_files=expected_publication_formats(),
        table_files=len(expected_tables),
        source_data_files=expected_figure_data_files(),
        manifest_outputs=len(expected_figures | expected_sources | expected_tables),
        source_mapped_assets=len(specs),
    )


def verify_deterministic_output_manifest(
    root: Path, manifest: Collection[str], report_path: Path
) -> None:
    """Verify the publication manifest of paths and SHA-256 digests, excluding reports.

    Args:
        root: Repository root containing the current outputs.
        manifest: Tracked output paths. Report paths are filtered out so the manifest
            does not list itself.
        report_path: Existing Markdown manifest, which this function only reads.

    Raises:
        ValueError: If the paths, structure, order, counts or SHA-256 values differ.
    """
    validate_output_manifest(root.resolve(), _publication_paths(manifest), report_path)


_QA_MEDIA_BOX = re.compile(
    rb"/MediaBox\s*\[\s*0(?:\.0*)?\s+0(?:\.0*)?\s+([0-9.]+)\s+([0-9.]+)\s*\]"
)
_QA_VISUAL_DETAIL_FIELDS = (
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
_QA_STATISTICS = {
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
    "extended_data_figure_8": (
        "PH test state",
        "raw/BH multiplicity state",
        "declared model test",
    ),
    "extended_data_figure_9": (
        "binned mean and smooth",
        "diagnostic band",
        "participant within analysis frame",
    ),
}


def _qa_statistics(group: str) -> tuple[str, str, str]:
    """Return a group's QA descriptors with the configured replicate count filled in."""
    replicates = load_analysis().known_hr_simulation.replicates
    center, spread, replicate = _QA_STATISTICS[group]
    return center, spread, replicate.format(replicates=replicates)


def _qa_identity(root: Path, relative: str) -> dict[str, object]:
    data = read_regular_bytes(root, relative)
    return {"path": relative, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _qa_raster_pair(root: Path, png_path: str, tiff_path: str) -> dict[str, object]:
    """Compare one asset's PNG and TIFF after scaling both to the same physical size."""
    import numpy as np
    from PIL import Image, ImageChops, ImageFilter, ImageStat

    with (
        Image.open(io.BytesIO(read_regular_bytes(root, png_path))) as png_source,
        Image.open(io.BytesIO(read_regular_bytes(root, tiff_path))) as tiff_source,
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
        normalized = tiff.resize(png.size, Image.Resampling.LANCZOS)
        difference = ImageChops.difference(png, normalized)
        normalized_difference = sum(ImageStat.Stat(difference).mean) / (3.0 * 255.0)
        png_gray = png.convert("L")
        tiff_gray = normalized.convert("L")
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
        tiff_bbox = normalized.convert("L").point(lambda value: 255 if value < 245 else 0).getbbox()
    if png_bbox is None or tiff_bbox is None:
        iou = 0.0
    else:
        left, top = max(png_bbox[0], tiff_bbox[0]), max(png_bbox[1], tiff_bbox[1])
        right, bottom = min(png_bbox[2], tiff_bbox[2]), min(png_bbox[3], tiff_bbox[3])
        intersection = max(0, right - left) * max(0, bottom - top)
        png_area = (png_bbox[2] - png_bbox[0]) * (png_bbox[3] - png_bbox[1])
        tiff_area = (tiff_bbox[2] - tiff_bbox[0]) * (tiff_bbox[3] - tiff_bbox[1])
        iou = intersection / (png_area + tiff_area - intersection)
    structural_match = (
        localized_maximum <= 0.22
        and maximum_axis_mean <= 0.30
        and ((best_dx, best_dy) == (0, 0) or translation_improvement <= 0.003)
    )
    passed = dimensions_match and iou >= 0.95 and normalized_difference <= 0.06 and structural_match
    return {
        "dimensions_match": dimensions_match,
        "ink_bbox_iou": iou,
        "normalized_mean_absolute_difference": normalized_difference,
        "localized_maximum_mean_difference": localized_maximum,
        "maximum_axis_mean_difference": maximum_axis_mean,
        "best_translation_normalized_px": [best_dx, best_dy],
        "translation_improvement": translation_improvement,
        "structural_match": structural_match,
        "status": "pass" if passed else "fail",
    }


def _qa_require_identities(
    root: Path, reported: object, expected_paths: tuple[str, ...], label: str
) -> None:
    expected = [_qa_identity(root, path) for path in expected_paths]
    if reported != expected:
        raise ValueError(f"figure QA {label} identities are stale or incomplete")


def _qa_expected_disposition(rule: str, level: str) -> str:
    if level == "PASS":
        return "validator rule satisfied"
    if "FONT" in rule or "GLYPH" in rule:
        return (
            "closed by exact all-asset SVG and PDF rendered audits: "
            "zero text runs below 5.0 pt in both formats"
        )
    if "DPI" in rule or "RASTER" in rule:
        return "closed by per-asset PNG/TIFF metadata and final-size inspection"
    if "WIDTH" in rule or "SIZE" in rule:
        return "closed by per-asset vector and raster physical-dimension checks"
    if "ROTAT" in rule:
        return "closed by per-asset final-size label and collision inspection"
    if "LOG" in rule:
        return "closed by positive-domain render tests and final axis inspection"
    return "closed by the recorded per-asset automated and visual QA checks"


def _verify_source_audit(root: Path, audit: object) -> None:
    if not isinstance(audit, dict) or audit.get("status") != "pass":
        raise ValueError("figure QA source audit is absent or not passing")
    audit_path = root / "scripts/08_verification/audit_figure_sources.py"
    spec = importlib.util.spec_from_file_location("_hrgaming_verify_source_audit", audit_path)
    if spec is None or spec.loader is None:
        raise ValueError("figure QA source audit implementation cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    independently_rerun = module.audit_sources(root, module.DEFAULT_VALIDATOR)
    if audit != independently_rerun:
        raise ValueError("figure QA source audit differs from authenticated independent rerun")
    audited_sources = audit.get("audited_sources")
    if not isinstance(audited_sources, list):
        raise ValueError("figure QA transitive source inventory is absent")
    expected_sources = tuple(item.get("path") for item in audited_sources if isinstance(item, dict))
    records = audit.get("records")
    if (
        not isinstance(records, list)
        or tuple(record.get("path") for record in records if isinstance(record, dict))
        != expected_sources
    ):
        raise ValueError("figure QA source audit inventory is not exact")
    for record in records:
        if not isinstance(record, dict) or record.get("status") != "pass":
            raise ValueError("figure QA source audit record is not passing")
        typed_record = cast(dict[str, object], record)
        findings = typed_record.get("findings")
        if not isinstance(findings, list) or not findings:
            raise ValueError("figure QA source audit findings are malformed")
        effective_map: list[tuple[str, int]] = []
        record_path = typed_record.get("path")
        if not isinstance(record_path, str):
            raise ValueError("figure QA source audit record path is malformed")
        for effective_path in (
            record_path,
            "src/hrgaming/figures/common/style.py",
            "src/hrgaming/figures/common/export.py",
        ):
            source_lines = read_regular_bytes(root, effective_path).decode("utf-8").splitlines()
            effective_map.extend(
                (effective_path, number)
                for number, text in enumerate(source_lines, start=1)
                if not text.startswith("from __future__")
            )
        for finding in findings:
            if not isinstance(finding, dict):
                raise ValueError("figure QA source finding is malformed")
            path = finding.get("source_path")
            line = finding.get("source_line")
            rule = finding.get("rule")
            status = finding.get("status")
            disposition = finding.get("disposition")
            if (
                not isinstance(path, str)
                or not isinstance(line, int)
                or line < 1
                or not isinstance(rule, str)
                or not rule
                or status not in {"pass", "warning", "fail"}
                or not isinstance(disposition, str)
                or not disposition.strip()
            ):
                raise ValueError(
                    "figure QA source finding lacks exact line/rule/status/disposition"
                )
            lines = read_regular_bytes(root, path).decode("utf-8").splitlines()
            if line > max(1, len(lines)):
                raise ValueError("figure QA source finding line is outside the recorded source")
            level = str(finding.get("level", "UNKNOWN"))
            expected_status = {"PASS": "pass", "WARN": "warning", "FAIL": "fail"}.get(
                level, level.lower()
            )
            if rule != str(finding.get("check_id", "UNKNOWN")) or status != expected_status:
                raise ValueError(
                    "figure QA source finding rule/status does not match validator data"
                )
            if disposition != _qa_expected_disposition(rule, level):
                raise ValueError("figure QA source finding disposition is not rule-exact")
            evidence = finding.get("evidence", [])
            evidence_items = evidence if isinstance(evidence, list) else [evidence]
            evidence_line = next(
                (
                    int(match.group(1))
                    for item in evidence_items
                    if (match := re.search(r"\bline\s+(\d+)\s*:", str(item), re.IGNORECASE))
                ),
                1,
            )
            expected_path, expected_line = effective_map[
                min(max(evidence_line, 1), len(effective_map)) - 1
            ]
            if path != expected_path or line != expected_line:
                raise ValueError(
                    "figure QA source finding location is not independently reproducible"
                )
            if status == "warning" and ("FONT" in rule or "GLYPH" in rule):
                if "SVG" not in disposition or "PDF" not in disposition:
                    raise ValueError("font warning closure must cite both SVG and PDF audits")


def verify_figure_qa_report(root: Path) -> None:
    """Recompute every automated and retained-evidence section of the figure QA report."""
    from PIL import Image

    from hrgaming.figures.common.part_contract import load_figure_identifier_mapping
    from hrgaming.figures.common.registry import (
        expected_publication_assets,
        expected_publication_formats,
        publication_part_registry,
    )
    from hrgaming.figures.common.rendered_qa import audit_pdf_bytes, audit_svg_bytes

    try:
        payload = json.loads(read_regular_bytes(root, "results/reports/figure_qa.json"))
    except (json.JSONDecodeError, UnicodeError, ValueError) as exc:
        raise ValueError("figure QA report is missing or invalid") from exc
    mapping = load_figure_identifier_mapping()
    if (
        payload.get("schema_version") != "1.0.0"
        or payload.get("mapping_version") != mapping.mapping_version
        or payload.get("backend") != "python"
        or payload.get("expected_asset_count") != expected_publication_assets()
        or payload.get("expected_format_count") != expected_publication_formats()
        or payload.get("automated_status") != "pass"
        or payload.get("visual_status") != "pass"
        or payload.get("overall_status") != "pass"
    ):
        raise ValueError("figure QA report does not declare the exact all-pass contract")

    config_paths = (
        "pyproject.toml",
        "config/figure_identifier_mapping.json",
        *(f"config/analysis/{name}.yaml" for name in ANALYSIS_CONCERNS),
        "docs/FIGURE_CONTRACT.md",
    )
    from hrgaming.figures.common.icons import icon_asset_paths

    code_paths = tuple(
        path.relative_to(root).as_posix()
        for path in sorted(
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
    )
    source_paths = tuple(
        path.relative_to(root).as_posix()
        for path in sorted(
            path
            for path in (root / "results/figure_data").rglob("*")
            if path.is_file() and path.name != "README.md"
        )
    )
    _qa_require_identities(root, payload.get("configuration_identities"), config_paths, "config")
    _qa_require_identities(root, payload.get("code_identities"), code_paths, "code")
    _qa_require_identities(root, payload.get("source_data_identities"), source_paths, "source-data")

    _verify_source_audit(root, payload.get("source_audit"))

    evidence_identity = payload.get("visual_evidence_identity")
    if not isinstance(evidence_identity, dict) or not isinstance(
        evidence_identity.get("path"), str
    ):
        raise ValueError("figure QA visual evidence identity is missing")
    if evidence_identity != _qa_identity(root, evidence_identity["path"]):
        raise ValueError("figure QA visual evidence identity is stale")
    evidence = json.loads(read_regular_bytes(root, evidence_identity["path"]))
    if (
        evidence.get("schema_version") != "1.0.0"
        or not isinstance(evidence.get("inspection_method"), str)
        or not evidence["inspection_method"].strip()
    ):
        raise ValueError("figure QA visual evidence schema is invalid")
    if payload.get("visual_method") != evidence["inspection_method"]:
        raise ValueError("figure QA visual inspection method differs from retained evidence")
    observations = evidence.get("observations")
    expected_assets = tuple(asset.key for asset in mapping.assets)
    if (
        not isinstance(observations, list)
        or tuple(item.get("asset") for item in observations if isinstance(item, dict))
        != expected_assets
    ):
        raise ValueError("figure QA retained visual observations are not mapping-exact")
    observed_by_asset: dict[str, dict[str, object]] = {}
    canonical_paths = {mapped.key: mapped.format_paths for mapped in mapping.assets}
    for item in observations:
        if not isinstance(item, dict):
            raise ValueError("figure QA visual observation is malformed")
        asset = str(item["asset"])
        for field in ("svg_opened", "pdf_opened", "png_final_size", "tiff_final_size"):
            if item.get(field) is not True:
                raise ValueError("figure QA visual format observation is incomplete")
        for field in _QA_VISUAL_DETAIL_FIELDS:
            value = item.get(field)
            if not isinstance(value, str) or not value.strip() or asset not in value:
                raise ValueError("figure QA visual evidence is blank or not asset-specific")
        normalized = {
            " ".join(str(item[field]).replace(asset, "").lower().split())
            for field in _QA_VISUAL_DETAIL_FIELDS
        }
        if len(normalized) < 10:
            raise ValueError("figure QA visual evidence is not differentiated by visual check")
        inspections = item.get("format_inspections")
        if not isinstance(inspections, dict) or set(inspections) != set(_FIGURE_FORMATS):
            raise ValueError("figure QA retained four-format inspection records are incomplete")
        for format_name in _FIGURE_FORMATS:
            inspected = inspections.get(format_name)
            expected_path = canonical_paths[asset][format_name]
            if (
                not isinstance(inspected, dict)
                or inspected.get("path") != expected_path
                or not isinstance(inspected.get("opened_with"), str)
                or not inspected["opened_with"].strip()
                or not isinstance(inspected.get("observation"), str)
                or asset not in inspected["observation"]
                or format_name not in inspected["observation"].lower()
                or inspected != {**inspected, **_qa_identity(root, expected_path)}
            ):
                raise ValueError("figure QA retained format inspection is stale or fabricated")
        if item.get("status") != "pass":
            raise ValueError("figure QA visual observation is not passing")
        observed_by_asset[asset] = item
    for field in _QA_VISUAL_DETAIL_FIELDS:
        signatures = {
            " ".join(str(item[field]).replace(asset, "").lower().split())
            for asset, item in observed_by_asset.items()
        }
        if len(signatures) != len(observed_by_asset):
            raise ValueError("figure QA visual evidence contains cross-asset boilerplate")
    sheets = evidence.get("contact_sheets")
    if payload.get("contact_sheets") != sheets or not isinstance(sheets, list) or not sheets:
        raise ValueError("figure QA contact-sheet evidence is missing or differs from its source")
    covered: list[str] = []
    for sheet in sheets:
        if not isinstance(sheet, dict) or not isinstance(sheet.get("path"), str):
            raise ValueError("figure QA contact-sheet record is malformed")
        covered.extend(sheet.get("asset_stems", []))
        if sheet != {**sheet, **_qa_identity(root, sheet["path"])}:
            raise ValueError("figure QA contact-sheet identity is stale")
    if tuple(covered) != expected_assets:
        raise ValueError("figure QA contact-sheet coverage is not exact")

    assets = payload.get("assets")
    if not isinstance(assets, list) or len(assets) != expected_publication_assets():
        raise ValueError(
            f"figure QA report must contain exactly {expected_publication_assets()} assets"
        )
    reported_assets = tuple(record.get("asset") for record in assets if isinstance(record, dict))
    if reported_assets != expected_assets:
        raise ValueError("figure QA asset order or identity is not mapping-exact")
    registry = publication_part_registry()
    for mapped, record in zip(mapping.assets, assets, strict=True):
        spec = registry[mapped.key]
        center, spread, replicate = _qa_statistics(spec.group)
        if (
            not isinstance(record, dict)
            or record.get("group") != mapped.group
            or record.get("claim") != spec.title
            or record.get("source_data") != list(spec.sources)
            or record.get("dimensions_mm") != [spec.width_mm, spec.height_mm]
            or record.get("center_summary") != center
            or record.get("spread_interval") != spread
            or record.get("replicate_unit") != replicate
            or record.get("visual_inspection") != observed_by_asset[mapped.key]
        ):
            raise ValueError("figure QA asset metadata or visual evidence is stale")
        raster_consistency = _qa_raster_pair(
            root,
            mapped.format_paths["png"],
            mapped.format_paths["tiff"],
        )
        if (
            record.get("raster_consistency") != raster_consistency
            or raster_consistency.get("status") != "pass"
        ):
            raise ValueError("figure QA PNG/TIFF consistency result is stale or failing")
        formats = record.get("formats")
        if not isinstance(formats, dict) or set(formats) != set(_FIGURE_FORMATS):
            raise ValueError("figure QA four-format inventory is incomplete")
        for format_name, relative in mapped.format_paths.items():
            detail = formats.get(format_name)
            if not isinstance(detail, dict) or detail.get("path") != relative:
                raise ValueError("figure QA format path is not mapping-exact")
            data = read_regular_bytes(root, relative)
            if (
                detail.get("size_bytes") != len(data)
                or detail.get("sha256") != hashlib.sha256(data).hexdigest()
            ):
                raise ValueError("figure QA byte identity is stale (artifact hash or size)")
            if format_name == "svg":
                svg_root = ET.fromstring(data)
                width = float(svg_root.attrib["width"].removesuffix("pt")) * 25.4 / 72.0
                height = float(svg_root.attrib["height"].removesuffix("pt")) * 25.4 / 72.0
                audit = audit_svg_bytes(data)
                text_nodes = sum(node.tag.rsplit("}", 1)[-1] == "text" for node in svg_root.iter())
                editable = text_nodes > 0
                if detail.get("text_nodes") != text_nodes:
                    raise ValueError("figure QA SVG text-node count is stale")
                tolerance = 0.02
            elif format_name == "pdf":
                media = _QA_MEDIA_BOX.search(data)
                if media is None:
                    raise ValueError("figure QA PDF lacks a MediaBox")
                width = float(media.group(1)) * 25.4 / 72.0
                height = float(media.group(2)) * 25.4 / 72.0
                audit = audit_pdf_bytes(data)
                editable = audit.auditable and audit.text_run_count > 0
                if detail.get("text_runs") != audit.text_run_count:
                    raise ValueError("figure QA PDF text-run count is stale")
                tolerance = 0.02
            else:
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    dpi = tuple(float(value) for value in image.info.get("dpi", (0.0, 0.0)))
                    expected_dpi = 600.0 if format_name == "tiff" else 300.0
                    width = image.width / dpi[0] * 25.4 if dpi[0] else 0.0
                    height = image.height / dpi[1] * 25.4 if dpi[1] else 0.0
                    raster_detail = {
                        "format": image.format,
                        "mode": image.mode,
                        "pixels": [image.width, image.height],
                        "dpi": list(dpi),
                    }
                if any(detail.get(key) != value for key, value in raster_detail.items()):
                    raise ValueError("figure QA raster metadata is stale")
                dpi_pass = all(abs(value - expected_dpi) < 0.2 for value in dpi)
                if not dpi_pass or detail.get("dpi_pass") is not dpi_pass:
                    raise ValueError("figure QA raster DPI result is stale")
                tolerance = 0.1
                audit = None
                editable = None
            dimensions_pass = (
                abs(width - spec.width_mm) < tolerance and abs(height - spec.height_mm) < tolerance
            )
            if not dimensions_pass or detail.get("dimensions_pass") is not dimensions_pass:
                raise ValueError("figure QA physical-dimension result is stale")
            if detail.get("width_mm") != width or detail.get("height_mm") != height:
                raise ValueError("figure QA recorded physical dimensions are stale")
            if editable is not None and (
                not editable or detail.get("editable_text") is not editable
            ):
                raise ValueError("figure QA editability result is stale or failing")
            if audit is not None and (
                not audit.auditable
                or audit.below_minimum_count != 0
                or detail.get("text_auditable") is not audit.auditable
                or detail.get("below_5_pt") != audit.below_minimum_count
                or detail.get("minimum_text_pt") != audit.minimum_found_pt
                or detail.get("warnings") != list(audit.warnings)
            ):
                raise ValueError("figure QA SVG/PDF text-floor result is stale")


def _git(root: Path, *args: str) -> str:
    """Run git and raise GitError on any nonzero return code."""
    proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _git_bytes(root: Path, *args: str) -> bytes:
    """Run git, return raw bytes (blob contents), and raise GitError on failure."""
    proc = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise GitError(f"git {' '.join(args)} failed ({proc.returncode}): {detail}")
    return proc.stdout


def _manifest(root: Path, results: str) -> list[str]:
    """Return the expected outputs, read from HEAD rather than the index."""
    listing = _git(root, "ls-tree", "-r", "--name-only", "HEAD", "--", results)
    return sorted(line for line in listing.splitlines() if line)


def _contains_publication_figures(manifest: list[str]) -> bool:
    """Return whether the manifest contains repository publication figures.

    The Arial check protects the committed assets under ``results/figures``. It does
    not apply to table-only manifests or to the synthetic CSV and raster repositories
    that test the verifier's Git and pixel-comparison logic.
    """
    return any(Path(rel).parts[:2] == _PUBLICATION_FIGURE_PREFIX for rel in manifest)


def _is_repository_wide_results(root: Path, results: str) -> bool:
    """Return whether this is the real repository's complete results gate.

    The tests use synthetic Git repositories to exercise the generic byte and pixel
    checks, and those repositories do not contain this study's scientific outputs. The
    figure-only CI baseline also checks only ``results/figures``.
    """
    requested = Path(results)
    target = requested if requested.is_absolute() else root / requested
    return (
        target.resolve() == (root / "results").resolve()
        and (root / "src/hrgaming/figures/common/registry.py").is_file()
        and (root / "config/analysis").is_dir()
    )


def _check_present(root: Path, manifest: list[str]) -> list[str]:
    problems: list[str] = []
    for relative in manifest:
        try:
            read_regular_bytes(root, relative)
        except ValueError:
            problems.append(f"{relative}: missing, linked, or non-regular after run")
    return problems


def _diff_names(root: Path, results: str) -> list[str]:
    """Return tracked paths whose worktree bytes differ from HEAD (not from the index)."""
    proc = subprocess.run(
        ["git", "diff", "--exit-code", "--name-only", "HEAD", "--", results],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return []
    if proc.returncode != 1:
        raise GitError(f"git diff failed ({proc.returncode}): {proc.stderr.strip()}")
    return [name for name in proc.stdout.splitlines() if name]


def _compare_raster(root: Path, rel: str) -> RasterVerdict:
    """Compare a worktree raster's decoded pixels against the ones committed at HEAD.

    Identical pixels pass with no note. A difference within _MAX_CHANNEL_DELTA and
    _MAX_CHANGED_FRACTION passes with a note (the comment on those constants explains
    the limits and why they are safe). Anything else fails, and the message gives the
    size of the difference. "Pixels differ" alone cannot separate last-bit rounding from
    a figure that renders wrong, and the two need opposite responses.

    Args:
        root (pathlib.Path): Repository root.
        rel (str): Repository-relative path of the raster.

    Returns:
        RasterVerdict: Whether the raster is acceptable, and how it differs.

    Raises:
        PixelCompareError: If either side cannot be decoded.
    """
    import numpy as np
    from PIL import Image

    committed = _git_bytes(root, "show", f"HEAD:{rel}")
    try:
        current_bytes = read_regular_bytes(root, rel)
        with (
            Image.open(io.BytesIO(committed)) as reference,
            Image.open(io.BytesIO(current_bytes)) as current,
        ):
            reference.load()
            current.load()
            if reference.mode != current.mode:
                return RasterVerdict(False, f"mode {current.mode} != committed {reference.mode}")
            if reference.size != current.size:
                return RasterVerdict(False, f"size {current.size} != committed {reference.size}")
            before = np.asarray(reference)
            after = np.asarray(current)
    except (OSError, ValueError) as exc:
        raise PixelCompareError(f"{rel}: cannot decode raster ({exc})") from exc

    # Test equality on the arrays as decoded. Casting first could let a difference
    # through. Mode "F" (float32) pixels 0.25 and 0.75 both truncate to int 0, so two
    # different rasters would compare equal and pass.
    if np.array_equal(before, after):
        return RasterVerdict(True, None)
    # Widen to float64 for the bound check and the report. Float64 represents every
    # dtype Pillow decodes to (uint8, uint16, int32, float32) exactly. Subtracting in the
    # native dtype would wrap on uint8 and overflow on int32, which would understate the
    # delta being bounded.
    delta = np.abs(before.astype(np.float64) - after.astype(np.float64))
    # Collapse the channel axis so a "pixel" is one location, not one subpixel value.
    per_pixel = delta.max(axis=2) if delta.ndim == 3 else delta
    changed = int(np.count_nonzero(per_pixel))
    total = int(per_pixel.size)
    fraction = changed / total
    worst = float(delta.max())
    # Integer modes are the common case and print without decimals. Mode "F" deltas are
    # fractional and must not be rounded to a misleading 0.
    worst_text = f"{int(worst)}" if worst.is_integer() else f"{worst:g}"
    summary = f"{changed} of {total}, {fraction * 100.0:.4f}%; max channel delta {worst_text}"

    eight_bit = before.dtype == np.uint8
    within = eight_bit and worst <= _MAX_CHANNEL_DELTA and fraction < _MAX_CHANGED_FRACTION
    if within:
        return RasterVerdict(True, f"within raster tolerance ({summary})")
    return RasterVerdict(False, f"pixels differ from committed output ({summary})")


def _check_content(
    root: Path, results: str, *, pixel_compare: bool
) -> tuple[list[str], set[str], list[str]]:
    """Compare the worktree against HEAD, so staged changes also count as differences.

    Args:
        root (pathlib.Path): Repository root.
        results (str): Results tree being verified.
        pixel_compare (bool): Compare png/tiff by decoded pixels instead of bytes.

    Returns:
        tuple[list[str], set[str], list[str]]: The problems, the raster paths accepted
        against HEAD (their container bytes may still differ), and one note for each
        raster accepted within tolerance rather than as identical.
    """
    problems: list[str] = []
    pixel_verified: set[str] = set()
    tolerated: list[str] = []
    for name in _diff_names(root, results):
        raster = Path(name).suffix.lower() in _RASTER_SUFFIXES
        if pixel_compare and raster:
            try:
                read_regular_bytes(root, name)
            except ValueError:
                # The presence check over the whole manifest reports this file once,
                # with the filesystem diagnostic. There are no pixels to compare.
                continue
            verdict = _compare_raster(root, name)
            if verdict.ok:
                pixel_verified.add(name)
                if verdict.detail is not None:
                    tolerated.append(f"{name}: {verdict.detail}")
            else:
                problems.append(f"{name}: {verdict.detail}")
            continue
        problems.append(f"{name}: differs from committed output")
    return problems, pixel_verified, tolerated


def _check_status(root: Path, results: str, pixel_verified: set[str]) -> list[str]:
    """Require an empty porcelain status, except for rasters with identical pixels.

    A raster whose pixels match HEAD but whose container bytes differ leaves the tree
    dirty, so its modification line is expected. The exemption is narrow. The path must
    already have passed the pixel comparison against HEAD, and the status code must be a
    modification. Untracked ('??'), deleted, renamed and unmerged entries still fail, as
    does every path that is not a pixel-verified raster. With an empty
    ``pixel_verified``, the porcelain status must be empty.

    Args:
        root (pathlib.Path): Repository root.
        results (str): Results tree being verified.
        pixel_verified (set[str]): Raster paths that passed the pixel comparison.

    Returns:
        list[str]: One problem per offending porcelain line.
    """
    status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", results)
    problems: list[str] = []
    for line in status.splitlines():
        if not line.strip():
            continue
        code, path = line[:2], line[3:]
        if path in pixel_verified and set(code) <= {"M", " "}:
            continue
        problems.append(f"{line}: tree not clean")
    return problems


def main() -> int:
    """Run every check and return the process exit code (0 clean, 1 failure, 2 error)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results", help="Results tree to verify.")
    parser.add_argument("--root", default=".", type=Path, help="Repository root.")
    parser.add_argument(
        "--preflight-font-only",
        action="store_true",
        help="Check only that Arial resolves as the figure font, then exit. Run this "
        "BEFORE a clean-room target deletes and re-exports outputs: otherwise a font "
        "substitution is not detected until after the committed tree has been "
        "overwritten with fallback-font renders.",
    )
    parser.add_argument(
        "--pixel-compare-rasters",
        action="store_true",
        help="Compare png/tiff by decoded pixels rather than container bytes; "
        "svg/pdf stay byte-exact. For cross-platform CI.",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    if args.preflight_font_only:
        missing_font = arial_font_substitution()
        if missing_font is not None:
            print(f"error: {missing_font}", file=sys.stderr)
            return 2
        print("OK: Arial resolves as the figure font; safe to rebuild outputs.")
        return 0

    inventory_report: OutputInventoryReport | None = None
    inventory_problem: str | None = None
    try:
        manifest = _manifest(root, args.results)
        if not manifest:
            print(f"error: no outputs tracked at HEAD under {args.results}", file=sys.stderr)
            return 2
        if _is_repository_wide_results(root, args.results):
            try:
                inventory_report = verify_output_inventory(root, manifest)
                verify_deterministic_output_manifest(
                    root, manifest, root / "results/reports/output_manifest.md"
                )
                verify_figure_qa_report(root)
            except ValueError as exc:
                inventory_problem = f"scientific output inventory: {exc}"
        if _contains_publication_figures(manifest):
            missing_font = arial_font_substitution()
            if missing_font is not None:
                # Stop with an error instead of comparing the figures. The committed
                # vector goldens use the font family that resolved when they were
                # written, and a fallback font changes glyph advances, text
                # coordinates and raster pixels.
                print(f"error: {missing_font}", file=sys.stderr)
                return 2
        content_problems, pixel_verified, tolerated = _check_content(
            root, args.results, pixel_compare=args.pixel_compare_rasters
        )
        problems = [
            *_check_present(root, manifest),
            *content_problems,
            *_check_status(root, args.results, pixel_verified),
            *([inventory_problem] if inventory_problem is not None else []),
        ]
    except (GitError, PixelCompareError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Print the notes on success too. A tolerated difference is still a difference, and
    # printing it shows when a raster comes close to the limits.
    for note in tolerated:
        print(f"  note: {note}")

    if problems:
        print(f"FAIL: {len(problems)} verification problem(s):")
        for problem in problems:
            print(f"  {problem}")
        return 1

    if inventory_report is not None:
        print(
            "OK: scientific inventory has "
            f"{inventory_report.frames} frames, "
            f"{inventory_report.biological_cohorts} biological cohorts, "
            f"{inventory_report.cohort_modality_arms} cohort-modality arms, and "
            f"{inventory_report.manifest_outputs} manifest outputs."
        )

    if pixel_verified:
        exact = len(pixel_verified) - len(tolerated)
        print(
            f"OK: {len(manifest)} committed outputs reproduced "
            f"({exact} raster(s) pixel-identical, {len(tolerated)} within tolerance; "
            f"container bytes differ)."
        )
    else:
        print(f"OK: {len(manifest)} committed outputs reproduced exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
