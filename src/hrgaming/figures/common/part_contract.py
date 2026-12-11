"""Declarations, canvas checks and audits for standalone publication figure parts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from numbers import Real
from pathlib import Path, PurePosixPath
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast, get_args

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from hrgaming import paths
from hrgaming.figures.common.export import FigureExportTransaction, export_figure
from hrgaming.figures.common.power_ticks import PowerTickText, install_power_ticks
from hrgaming.figures.common.style import (
    MATH_SCRIPT_PARENT_PT,
    SCRIPT_GLYPH_PT,
    SCRIPTED_MATHTEXT,
    TICK_LABEL_PT,
    apply_publication_style,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


_PART_STYLE_SESSION_LOCK = Lock()
_ACTIVE_PART_STYLE_TOKEN: object | None = None

FigureGroup = Literal[
    "main_figure_1",
    "main_figure_2",
    "extended_data_figure_1",
    "extended_data_figure_2",
    "extended_data_figure_3",
    "extended_data_figure_4",
    "extended_data_figure_5",
    "extended_data_figure_6",
    "extended_data_figure_7",
    "extended_data_figure_8",
    "extended_data_figure_9",
]

_CANONICAL_FIGURE_GROUPS: tuple[str, ...] = get_args(FigureGroup)

ValueGridAxis = Literal["x", "y", "both", "none"]
"""Axis of a part's value grid: ``x``, ``y``, ``both`` or ``none`` (no grid)."""
_VALUE_GRID_AXES: tuple[str, ...] = get_args(ValueGridAxis)
_MAPPING_VERSION = "5.4.0"
_SELECTION_STATUS = "atomic_inventory_not_final"
_FORMATS = ("svg", "pdf", "tiff", "png")


@dataclass(frozen=True)
class FigureAsset:
    """One current atomic asset and its derived publication destinations."""

    key: str
    group: str
    kind: str
    format_paths: Mapping[str, str]
    source_data_paths: tuple[str, ...]


@dataclass(frozen=True)
class FigureGroupRecord:
    """One manuscript group and its owned atomic figure data."""

    key: str
    figure_root: str
    source_data_paths: tuple[str, ...]


@dataclass(frozen=True)
class FigureIdentifierMapping:
    """Immutable publication inventory, checked against the figure registry."""

    mapping_version: str
    selection_status: str
    groups: tuple[FigureGroupRecord, ...]
    assets: tuple[FigureAsset, ...]
    group_by_id: Mapping[str, FigureGroupRecord]
    asset_by_key: Mapping[str, FigureAsset]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON keys instead of silently keeping the final value."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _object(value: object, *, field: str, keys: frozenset[str]) -> dict[str, object]:
    """Require the exact fields of a closed inventory record."""
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{field} must contain exactly {sorted(keys)}")
    return cast(dict[str, object], value)


def _parse_figure_identifier_mapping(
    path: Path | None = None, *, registry: Mapping[str, object]
) -> FigureIdentifierMapping:
    """Validate identities, source ownership and exact ordered registry coverage."""
    mapping_path = paths.ROOT / "config/figure_identifier_mapping.json" if path is None else path
    try:
        parsed = json.loads(
            mapping_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"figure identifier mapping cannot be read: {mapping_path}") from exc
    root = _object(
        parsed, field="mapping", keys=frozenset({"mapping_version", "selection_status", "assets"})
    )
    if root["mapping_version"] != _MAPPING_VERSION:
        raise ValueError(f"mapping_version must equal {_MAPPING_VERSION!r}")
    if root["selection_status"] != _SELECTION_STATUS:
        raise ValueError(f"selection_status must equal {_SELECTION_STATUS!r}")
    if not isinstance(root["assets"], list):
        raise ValueError("assets must be an ordered array")
    assets: list[FigureAsset] = []
    for index, raw in enumerate(root["assets"]):
        record = _object(raw, field=f"assets[{index}]", keys=frozenset({"key", "group", "kind"}))
        key, group, kind = record["key"], record["group"], record["kind"]
        if not isinstance(key, str) or re.fullmatch(r"(?:mf[12]|edf[1-9])_[a-z0-9_]+", key) is None:
            raise ValueError("asset key must be a safe semantic publication stem")
        if not isinstance(group, str) or group not in _CANONICAL_FIGURE_GROUPS:
            raise ValueError("asset group must identify an approved manuscript group")
        prefix = f"mf{group[-1]}_" if group.startswith("main_") else f"edf{group[-1]}_"
        if not key.startswith(prefix):
            raise ValueError("asset stem must identify its manuscript group")
        if not isinstance(kind, str) or kind not in {"quantitative", "nonquantitative"}:
            raise ValueError("asset kind must be quantitative or nonquantitative")
        sources = (f"results/figure_data/{group}/{key}.csv",) if kind == "quantitative" else ()
        assets.append(
            FigureAsset(
                key,
                group,
                cast(str, kind),
                MappingProxyType(
                    {fmt: f"results/figures/{group}/{fmt}/{key}.{fmt}" for fmt in _FORMATS}
                ),
                sources,
            )
        )
    keys = [asset.key for asset in assets]
    if len(keys) != len({key.casefold() for key in keys}):
        raise ValueError("asset keys contain a portable-filesystem collision")
    if tuple(keys) != tuple(registry):
        raise ValueError("mapping assets do not exactly match the live registry order")
    for asset in assets:
        spec = registry[asset.key]
        expected_sources = tuple(
            f"results/figure_data/{source}" for source in getattr(spec, "sources", ())
        )
        if (getattr(spec, "key", None), getattr(spec, "group", None)) != (asset.key, asset.group):
            raise ValueError("mapping identity differs from the live registry")
        if asset.source_data_paths != expected_sources:
            raise ValueError("mapping source data must match the live same-stem registry")
    groups = tuple(
        FigureGroupRecord(
            group,
            f"results/figures/{group}",
            tuple(
                source
                for asset in assets
                if asset.group == group
                for source in asset.source_data_paths
            ),
        )
        for group in _CANONICAL_FIGURE_GROUPS
    )
    if {asset.group for asset in assets} != set(_CANONICAL_FIGURE_GROUPS):
        raise ValueError("mapping must cover every approved manuscript group")
    return FigureIdentifierMapping(
        _MAPPING_VERSION,
        _SELECTION_STATUS,
        groups,
        tuple(assets),
        MappingProxyType({group.key: group for group in groups}),
        MappingProxyType({asset.key: asset for asset in assets}),
    )


@cache
def _load_default_figure_identifier_mapping() -> FigureIdentifierMapping:
    """Cache the validated current inventory for this process."""
    from hrgaming.figures.common.registry import publication_part_registry

    return _parse_figure_identifier_mapping(registry=publication_part_registry())


def load_figure_identifier_mapping(path: Path | None = None) -> FigureIdentifierMapping:
    """Load the closed publication inventory and bind the exact live registry."""
    if path is None:
        return _load_default_figure_identifier_mapping()
    from hrgaming.figures.common.registry import publication_part_registry

    return _parse_figure_identifier_mapping(path, registry=publication_part_registry())


def _positive_finite_dimension(value: object) -> bool:
    """Return whether a value is a positive finite real number usable as a dimension."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError):
        return False
    return math.isfinite(normalized) and normalized > 0.0


@dataclass(frozen=True)
class FigurePartSpec:
    """Immutable declaration of one standalone figure asset.

    ``value_grid`` declares the axis that carries the faint value grid drawn by
    :func:`~hrgaming.figures.common.encodings.value_grid`; ``none`` means no grid.
    """

    key: str
    group: FigureGroup
    width_mm: float
    height_mm: float
    title: str
    sources: tuple[str, ...]
    value_grid: ValueGridAxis = "none"

    def __post_init__(self) -> None:
        """Validate registry data at declaration time."""
        if not isinstance(self.key, str) or re.fullmatch(r"[a-z0-9_]+", self.key) is None:
            raise ValueError("key must be a safe lowercase asset key")
        if not isinstance(self.group, str) or self.group not in _CANONICAL_FIGURE_GROUPS:
            raise ValueError("group must identify an approved atomic figure group")
        dimensions = (self.width_mm, self.height_mm)
        if any(not _positive_finite_dimension(value) for value in dimensions):
            raise ValueError("width and height must be positive finite dimensions")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a nonempty string")
        if (
            not isinstance(self.sources, tuple)
            or any(not isinstance(source, str) or not source.strip() for source in self.sources)
            or len(set(self.sources)) != len(self.sources)
        ):
            raise ValueError("sources must be a tuple of unique nonblank strings")
        if self.sources and self.sources != (f"{self.group}/{self.key}.csv",):
            raise ValueError("quantitative assets require exactly one same-stem figure-data CSV")
        for source in self.sources:
            path = PurePosixPath(source)
            if (
                path.is_absolute()
                or len(path.parts) != 2
                or path.as_posix() != source
                or path.parts[0] not in _CANONICAL_FIGURE_GROUPS
                or path.name in {"", ".", ".."}
            ):
                raise ValueError("sources must be exact owner-relative canonical references")
        if not isinstance(self.value_grid, str) or self.value_grid not in _VALUE_GRID_AXES:
            raise ValueError("value_grid must be 'x', 'y', 'both' or 'none'")

    @property
    def dimensions_mm(self) -> tuple[float, float]:
        """Return the declared physical dimensions as floats."""
        return float(self.width_mm), float(self.height_mm)

    @property
    def source_references(self) -> tuple[str, ...]:
        """Return the primary owner-relative source contract unchanged."""
        return self.sources


@dataclass(frozen=True)
class _FinalizedPartMetadata:
    """Immutable record of a finalized part, checked again before export."""

    spec: FigurePartSpec
    source_counts: tuple[tuple[str, int], ...]
    source_fields: tuple[tuple[str, tuple[str, ...]], ...]
    finite_values_clipped: bool
    explicit_continuation_count: int
    silent_clip_count: int


def _clipping_metadata(fig: Figure, finite_values_clipped: bool) -> tuple[int, int]:
    """Validate the clipping and continuation counts that a part records on its figure."""
    continuation = getattr(fig, "_hrgaming_explicit_continuation_count", None)
    silent = getattr(fig, "_hrgaming_silent_clip_count", None)
    if finite_values_clipped:
        if (
            type(continuation) is not int
            or continuation <= 0
            or type(silent) is not int
            or silent != 0
        ):
            raise ValueError(
                "finite plotted values must not be clipped without complete explicit "
                "continuation metadata and zero silent clips"
            )
        return continuation, silent
    if (continuation is not None and (type(continuation) is not int or continuation != 0)) or (
        silent is not None and (type(silent) is not int or silent != 0)
    ):
        raise ValueError(
            "unclipped figures must report zero explicit continuations and silent clips"
        )
    return 0, 0


def _acquire_part_style_session() -> object:
    """Claim the one process-wide publication-style session."""
    global _ACTIVE_PART_STYLE_TOKEN

    token = object()
    with _PART_STYLE_SESSION_LOCK:
        if _ACTIVE_PART_STYLE_TOKEN is not None:
            raise RuntimeError("another figure-part style session is active")
        _ACTIVE_PART_STYLE_TOKEN = token
    return token


def _release_part_style_session(token: object) -> None:
    """Release a matching publication-style session token."""
    global _ACTIVE_PART_STYLE_TOKEN

    with _PART_STYLE_SESSION_LOCK:
        if _ACTIVE_PART_STYLE_TOKEN is token:
            _ACTIVE_PART_STYLE_TOKEN = None
        elif _ACTIVE_PART_STYLE_TOKEN is not None:
            raise RuntimeError("figure-part style session token mismatch")


def new_part_figure(spec: FigurePartSpec) -> tuple[Figure, Axes]:
    """Create a white figure and axes at a part's exact physical size.

    The figure gets its own Agg canvas, outside pyplot, so text measured during
    layout does not depend on the interactive backend or the display's pixel ratio.

    Args:
        spec: Standalone asset declaration.

    Returns:
        The newly created figure and its single axes.
    """
    session_token = _acquire_part_style_session()
    style_context = None
    try:
        style_context = mpl.rc_context()
        style_context.__enter__()
        apply_publication_style()
        fig = Figure(
            figsize=(spec.width_mm / 25.4, spec.height_mm / 25.4),
            facecolor="white",
        )
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.set_size_inches(spec.width_mm / 25.4, spec.height_mm / 25.4, forward=False)
        ax.set_facecolor("white")
        fig._hrgaming_part_style_context = style_context
        fig._hrgaming_part_style_active = True
        fig._hrgaming_part_style_token = session_token
        fig._hrgaming_declared_part_spec = spec
        install_power_ticks(fig)
        fig._hrgaming_part_finalized = False
    except BaseException:
        try:
            if style_context is not None:
                style_context.__exit__(None, None, None)
        finally:
            _release_part_style_session(session_token)
        raise
    return fig, ax


def _release_part_style(fig: Figure) -> None:
    """Restore rcParams for a figure-owned publication-style session."""
    context = getattr(fig, "_hrgaming_part_style_context", None)
    if context is None or not bool(getattr(fig, "_hrgaming_part_style_active", False)):
        return
    fig._hrgaming_part_style_active = False
    token = getattr(fig, "_hrgaming_part_style_token", None)
    try:
        context.__exit__(None, None, None)
    finally:
        fig._hrgaming_part_style_context = None
        fig._hrgaming_part_style_token = None
        _release_part_style_session(token)


def close_part_figure(fig: Figure) -> None:
    """Release a part's active style session and restore its rcParams.

    Calling it twice is harmless. A drawing path that raises before :func:`finalize_part`
    releases the style session must call it. Part figures are not registered with pyplot,
    so there is no figure manager to close.

    Args:
        fig: Figure returned by :func:`new_part_figure`.
    """
    _release_part_style(fig)


def audit_part_figure(fig: Figure, spec: FigurePartSpec) -> None:
    """Validate exact canvas, legible text, bounds, and clipping metadata.

    Args:
        fig: Figure to inspect without writing it.
        spec: Declaration supplying the required physical dimensions.

    Raises:
        ValueError: If any submission constraint is violated.
    """
    actual_dimensions = np.asarray(fig.get_size_inches(), dtype=float) * 25.4
    expected_dimensions = np.asarray(spec.dimensions_mm, dtype=float)
    if (
        actual_dimensions.shape != (2,)
        or not np.isfinite(actual_dimensions).all()
        or np.any(np.abs(actual_dimensions - expected_dimensions) > 1e-9)
    ):
        raise ValueError("figure canvas does not match declared dimensions within 1e-9 mm")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_bounds = np.asarray(fig.bbox.extents, dtype=float)
    if canvas_bounds.shape != (4,) or not np.isfinite(canvas_bounds).all():
        raise ValueError("figure canvas has non-finite bounds")

    # A part such as a redrawn interface panel may lower its text floor to the 5 pt glyph
    # floor, but no part may go below it.
    minimum_pt = max(float(getattr(fig, "_hrgaming_min_text_pt", TICK_LABEL_PT)), SCRIPT_GLYPH_PT)
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        fontsize = float(artist.get_fontsize())
        if not math.isfinite(fontsize) or fontsize < minimum_pt:
            raise ValueError(f"minimum visible text size is {minimum_pt} pt")
        if (
            fontsize < MATH_SCRIPT_PARENT_PT
            and SCRIPTED_MATHTEXT.search(artist.get_text())
            and not (isinstance(artist, PowerTickText) and artist.native_power)
        ):
            raise ValueError(
                f"mathtext with a sub- or superscript must be at least {MATH_SCRIPT_PARENT_PT} pt "
                f"({fontsize:g} pt): {artist.get_text()!r}"
            )
        text_bounds = np.asarray(artist.get_window_extent(renderer).extents, dtype=float)
        if text_bounds.shape != (4,) or not np.isfinite(text_bounds).all():
            raise ValueError(f"visible text has non-finite bounds: {artist.get_text()!r}")
        if (
            text_bounds[0] < canvas_bounds[0]
            or text_bounds[1] < canvas_bounds[1]
            or text_bounds[2] > canvas_bounds[2]
            or text_bounds[3] > canvas_bounds[3]
        ):
            raise ValueError(f"visible text leaves the canvas: {artist.get_text()!r}")

    finite_values_clipped = bool(getattr(fig, "_hrgaming_finite_values_clipped", False))
    _clipping_metadata(fig, finite_values_clipped)


def _copy_source_counts(source_counts: Mapping[str, int]) -> dict[str, int]:
    """Validate and copy source-row counts."""
    if not isinstance(source_counts, Mapping):
        raise ValueError("source_counts must map source names to nonnegative integers")
    copied: dict[str, int] = {}
    for source, count in source_counts.items():
        if (
            not isinstance(source, str)
            or not source.strip()
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError("source_counts must map source names to nonnegative integers")
        copied[source] = count
    return copied


def _copy_source_fields(
    source_fields: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Validate and copy source-field declarations."""
    if not isinstance(source_fields, Mapping):
        raise ValueError("source_fields must map source names to tuples of nonblank strings")
    copied: dict[str, tuple[str, ...]] = {}
    for source, fields in source_fields.items():
        if (
            not isinstance(source, str)
            or not source.strip()
            or not isinstance(fields, tuple)
            or any(not isinstance(field, str) or not field.strip() for field in fields)
        ):
            raise ValueError("source_fields must map source names to tuples of nonblank strings")
        copied[source] = tuple(fields)
    return copied


def _validate_source_linkage(
    spec: FigurePartSpec,
    source_counts: Mapping[str, int],
    source_fields: Mapping[str, tuple[str, ...]],
) -> None:
    """Require both metadata mappings to use the spec's exact source vocabulary."""
    expected_sources = set(spec.sources)
    if set(source_counts) != expected_sources or set(source_fields) != expected_sources:
        raise ValueError("source_counts and source_fields keys must exactly match spec.sources")


def finalize_part(
    fig: Figure,
    spec: FigurePartSpec,
    *,
    source_counts: Mapping[str, int],
    source_fields: Mapping[str, tuple[str, ...]],
    finite_values_clipped: bool,
) -> Figure:
    """Attach source metadata to a completed figure part and audit the part.

    Args:
        fig: Completed standalone part figure.
        spec: Declaration for the part.
        source_counts: Row counts keyed by source name.
        source_fields: Source column names keyed by source name.
        finite_values_clipped: Whether any finite plotted value was clipped.

    Returns:
        The audited input figure.

    Raises:
        ValueError: If metadata or figure audit constraints are invalid.
    """
    try:
        install_power_ticks(fig)
        fig._hrgaming_part_finalized = False
        fig._hrgaming_finalized_metadata = None
        if getattr(fig, "_hrgaming_declared_part_spec", None) != spec:
            raise ValueError("figure finalized metadata does not match supplied spec")
        if not isinstance(finite_values_clipped, (bool, np.bool_)):
            raise ValueError("finite_values_clipped must be bool or numpy.bool_")
        copied_counts = _copy_source_counts(source_counts)
        copied_fields = _copy_source_fields(source_fields)
        _validate_source_linkage(spec, copied_counts, copied_fields)
        fig._hrgaming_part_key = spec.key
        fig._hrgaming_part_group = spec.group
        fig._hrgaming_dimensions_mm = spec.dimensions_mm
        fig._hrgaming_source_counts = copied_counts
        fig._hrgaming_source_fields = copied_fields
        fig._hrgaming_finite_values_clipped = bool(finite_values_clipped)
        continuation_count, silent_clip_count = _clipping_metadata(fig, bool(finite_values_clipped))
        fig._hrgaming_explicit_continuation_count = continuation_count
        fig._hrgaming_silent_clip_count = silent_clip_count
        audit_part_figure(fig, spec)
        fig._hrgaming_finalized_metadata = _FinalizedPartMetadata(
            spec=spec,
            source_counts=tuple((source, copied_counts[source]) for source in spec.sources),
            source_fields=tuple((source, copied_fields[source]) for source in spec.sources),
            finite_values_clipped=bool(finite_values_clipped),
            explicit_continuation_count=continuation_count,
            silent_clip_count=silent_clip_count,
        )
        fig._hrgaming_part_finalized = True
        return fig
    finally:
        _release_part_style(fig)


def _validate_finalized_metadata(fig: Figure, spec: FigurePartSpec) -> None:
    """Verify the complete finalized contract before any output path is created."""
    error = "figure finalized metadata does not match supplied spec"
    snapshot = getattr(fig, "_hrgaming_finalized_metadata", None)
    if (
        getattr(fig, "_hrgaming_part_finalized", None) is not True
        or not isinstance(snapshot, _FinalizedPartMetadata)
        or snapshot.spec != spec
        or getattr(fig, "_hrgaming_declared_part_spec", None) != spec
        or getattr(fig, "_hrgaming_part_key", None) != spec.key
        or getattr(fig, "_hrgaming_part_group", None) != spec.group
        or getattr(fig, "_hrgaming_dimensions_mm", None) != spec.dimensions_mm
    ):
        raise ValueError(error)

    try:
        source_counts = _copy_source_counts(getattr(fig, "_hrgaming_source_counts", None))
        source_fields = _copy_source_fields(getattr(fig, "_hrgaming_source_fields", None))
        _validate_source_linkage(spec, source_counts, source_fields)
    except ValueError as exc:
        raise ValueError(error) from exc

    finite_values_clipped = getattr(fig, "_hrgaming_finite_values_clipped", None)
    try:
        continuation_count, silent_clip_count = _clipping_metadata(
            fig, finite_values_clipped is True
        )
    except ValueError as exc:
        raise ValueError(error) from exc
    current_counts = tuple((source, source_counts[source]) for source in spec.sources)
    current_fields = tuple((source, source_fields[source]) for source in spec.sources)
    if (
        type(finite_values_clipped) is not bool
        or finite_values_clipped is not snapshot.finite_values_clipped
        or continuation_count != snapshot.explicit_continuation_count
        or silent_clip_count != snapshot.silent_clip_count
        or current_counts != snapshot.source_counts
        or current_fields != snapshot.source_fields
    ):
        raise ValueError(error)


def export_part(
    fig: Figure,
    spec: FigurePartSpec,
    root: str | Path = paths.FIGURES,
    *,
    transaction: FigureExportTransaction | None = None,
) -> dict[str, Path]:
    """Audit and export one standalone part in all publication formats.

    Args:
        fig: Finalized standalone part figure.
        spec: Declaration supplying its safe key and prospective figure group.
        root: Output root containing per-group format directories.
        transaction: Optional package-level transaction that defers promotion.

    Returns:
        Paths keyed by ``svg``, ``pdf``, ``tiff``, and ``png``.

    Raises:
        ValueError: If the figure fails its pre-write audit.
    """
    _validate_finalized_metadata(fig, spec)
    audit_part_figure(fig, spec)
    if transaction is not None:
        return transaction.stage_figure(
            fig,
            spec.key,
            root=Path(root) / spec.group,
            dpi=600,
        )
    return export_figure(fig, spec.key, root=Path(root) / spec.group, dpi=600)
