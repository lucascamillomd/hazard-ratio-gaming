"""Atomic clock-level interval assets for Extended Data Figure 7."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from hrgaming.analysis_frames import (
    declared_dataset_modalities,
    declared_dataset_order,
    external_dataset_order,
)
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.figures.common.axis_contract import (
    decade_ticks,
    decades_need_powers,
    format_decade_label,
    plain_number,
    tick_label_size,
)
from hrgaming.figures.common.encodings import (
    ESTIMATOR_LABELS,
    ESTIMATOR_UNITS,
    MODALITY_LABELS,
    MODALITY_MARKERS,
    SCORE_STATE_COLORS,
    SCORE_STATE_LABELS,
    SECONDARY_TEXT_COLOR,
    ZERO_REFERENCE_STYLE,
    declared_biological_cohort_count,
    declared_dependence_groups,
    display_sort_key,
    value_grid,
)
from hrgaming.figures.common.formatting import PANEL_TITLE_INSET_MM, clock_label, dataset_label
from hrgaming.figures.common.layout import place_axes_mm
from hrgaming.figures.common.panel_alignment import require_matplotlib_panel_alignment
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.style import MATH_SCRIPT_PARENT_PT, TEXT_PT, TICK_LABEL_PT
from hrgaming.figures.extended_data_figure_7.data import (
    ED7_INTERVAL_COLUMNS,
    validate_interval_source,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_STATE_OFFSETS = {"original": 0.27, "monotone": 0.0, "age_blend": -0.27}
"""Offsets of the score states within a clock row, in rows (about 1.5 mm at a 5.5 mm pitch)."""
_MARKER_AREA = 12.0
"""Scatter marker area, in square points, about 1.2 mm across."""
_HR_FLOOR = 0.5
"""Lower edge of the central pane whenever no estimate lies below it."""
_HR_CENTRAL_CEILING = 2.0
"""Smallest upper edge of the central pane."""
_EDGE_PAD = 0.12
"""Central-pane padding beyond its outermost estimates, as a fraction of the floor-to-cap span."""
_CENTRAL_PAD = 0.05
"""Smallest gap between a central estimate and a break, as a fraction of the central span."""
_PANE_CLEARANCE = 0.08
"""Smallest gap between a break and the first compressed-pane estimate, as a pane fraction."""
_ARROW_ROOM = 0.12
"""Gap between an off-cap central estimate and an edge without a pane, as a span fraction.

It exceeds the 7.5% arrow anchor, so a continuation arrow always starts beyond its marker.
"""
_OUTER_MARGIN = 0.035
_OUTER_MARGIN_MIN = 0.04
_PAD_ITERATIONS = 32
_PANE_WIDTH = 0.25
_PANE_GAP = 0.045
"""Gap between panes, as a fraction of the full plotting width (as is ``_PANE_WIDTH``)."""
_COMPRESSED_TICK_STEPS = (50, 25, 20, 10, 5)
"""Decade steps for compressed-pane ticks, roundest first."""
_COMPRESSED_TICK_FRACTION = 0.10
_BREAK_TICK_MARGIN_MM = 4.0
_COMPRESSED_BREAK_TICK_MARGIN_MM = 4.0
_LOWER_OUTER_TICK_MARGIN_MM = 0.5
_UPPER_OUTER_TICK_MARGIN_MM = 1.5
_TICK_LABEL_GAP_MM = 0.8

_CANVAS_TEXT_MARGIN_MM = 1.5
_TITLE_TOP_MM = 1.0
_KEY_TOP_MM = 4.0
_KEY_ROW_GAP_MM = 0.6
_HEADER_GAP_MM = 0.5
"""Smallest gap between the lowest key row and the plot area."""

_PLOT_LEFT_MM = 25.5
"""Fixed plot-area left edge, wide enough for the widest 5.5 pt clock label and the margin."""
_PLOT_RIGHT_MM = 1.5
_PLOT_BOTTOM_MM = 8.5
_HEADER_MM = 4.6
"""Plot-area top margin under a title and one key row."""
_MODALITY_KEY_ROW_MM = 2.9
"""Extra top margin for the second (modality) key row of a mixed cohort."""

_X_LABEL = f"{ESTIMATOR_LABELS['standard']} {ESTIMATOR_UNITS['standard']}"
_KEY_NEUTRAL_COLOR = "#444444"
_MODALITY_KEY_COLOR = "#555555"
_INTERVAL_LINEWIDTH = 0.7
_INTERVAL_ALPHA = 0.86
_BREAK_MARK_SIZE = 6.0
_BREAK_MARK_WIDTH = 0.8
_BREAK_MARK_COLOR = "#000000"

_BREAK_ANGLE = np.deg2rad(60.0)
_BREAK_MARKER = Path(
    np.asarray(
        [
            (-np.cos(_BREAK_ANGLE), -np.sin(_BREAK_ANGLE)),
            (np.cos(_BREAK_ANGLE), np.sin(_BREAK_ANGLE)),
        ]
    ),
    (Path.MOVETO, Path.LINETO),
)


@dataclass(frozen=True)
class IntervalPoint:
    """One successful source estimate, normalized for interval rendering."""

    clock: str
    modality: str
    state: str
    fit_status: str
    p: float
    y: float
    ci_low: float
    hr: float
    ci_high: float
    low_log: float
    point_log: float
    high_log: float


@dataclass(frozen=True)
class IntervalDisplay:
    """Axis-independent display geometry for one interval panel.

    The log10-HR axis is one central pane, optionally flanked by a compressed lower pane
    (``lower_limits``) and a compressed upper pane (``tail_limits``) that abut it. Every
    estimate must lie inside exactly one pane and every interval inside the outer limits of
    a compressed pane it reaches. Construction raises otherwise, so no value is clipped
    without notice.
    """

    dataset: str
    modalities: tuple[str, ...]
    clocks: tuple[str, ...]
    centres: tuple[float, ...]
    central_limits: tuple[float, float]
    tail_limits: tuple[float, float] | None
    lower_limits: tuple[float, float] | None
    low_anchor: float
    high_anchor: float
    points: tuple[IntervalPoint, ...]
    row_count: int

    def __post_init__(self) -> None:
        """Reject pane geometry that would hide or misplace an estimate or a bound."""
        low, high = self.central_limits
        if not low < high:
            raise ValueError("central interval limits must increase")
        if self.lower_limits is not None and not (
            self.lower_limits[0] < self.lower_limits[1] == low
        ):
            raise ValueError("the lower pane must increase and abut the central pane")
        if self.tail_limits is not None and not (low < high == self.tail_limits[0]):
            raise ValueError("the upper pane must abut the central pane")
        if self.tail_limits is not None and not self.tail_limits[0] < self.tail_limits[1]:
            raise ValueError("the upper pane limits must increase")
        for point in self.points:
            self.pane_of(point.point_log)
            if self.lower_limits is not None and point.low_log < self.lower_limits[0]:
                raise ValueError("an interval bound lies outside every display pane")
            if self.tail_limits is not None and point.high_log > self.tail_limits[1]:
                raise ValueError("an interval bound lies outside every display pane")

    def pane_of(self, value: float) -> str:
        """Name the pane that draws one log10-HR estimate, or raise if none can."""
        low, high = self.central_limits
        if low <= value <= high:
            return "central"
        if value < low and self.lower_limits is not None and self.lower_limits[0] <= value:
            return "lower"
        if value > high and self.tail_limits is not None and value <= self.tail_limits[1]:
            return "tail"
        raise ValueError(f"estimate at log10 HR {value:g} lies outside every display pane")


@dataclass
class _IntervalAudit:
    """Mutable audit records that the renderer fills while it draws the artists."""

    raw_values: dict[tuple[str, str], tuple[float, float, float]] = field(default_factory=dict)
    explicit_clips: list[tuple[str, str, str, str, float]] = field(default_factory=list)
    explicit_continuations: list[tuple[str, str, str]] = field(default_factory=list)
    scale_break_records: list[tuple[str, str, str, str, float]] = field(default_factory=list)


def _dataset_key(dataset: str) -> str:
    """Return the safe deterministic atomic-asset key for one cohort."""
    sanitized = re.sub(r"[^a-z0-9]+", "_", dataset.lower()).strip("_")
    return f"edf7_{sanitized}_clock_intervals"


def _display_modalities(dataset: str) -> tuple[str, ...]:
    """Return one cohort's declared modalities in the figure modality order."""
    return tuple(sorted(declared_dataset_modalities()[dataset], key=display_sort_key))


def _display_dataset_order() -> tuple[str, ...]:
    """Return the cohorts in figure display order.

    A cohort ranks by its first displayed modality, then by its declared position, so
    TCGA-SKCM (DNAm) and TCGA-NORMAL (Transcriptomics) precede MGH COVID-19
    (Proteomics), which precedes NHANES (Blood chemistry). The declared order is untouched.
    """
    declared = declared_dataset_order()
    return tuple(
        sorted(
            declared,
            key=lambda dataset: display_sort_key(
                _display_modalities(dataset)[0], dataset_index=declared.index(dataset)
            ),
        )
    )


_TICK_LABEL_WRAP_CHARS = 20
"""Clock labels longer than this break before their parenthetical qualifier."""


def _interval_tick_label(clock: str) -> str:
    """Return a clock tick label that fits the fixed ED7 left margin.

    Long qualified names such as ``OrganAge mortality (conventional)`` would push the
    labels off the 61 mm canvas, so they wrap onto a second line at `` (``.
    """
    label = clock_label(clock)
    if len(label) > _TICK_LABEL_WRAP_CHARS and " (" in label:
        return label.replace(" (", "\n(", 1)
    return label


_CANVAS_HEIGHTS_MM = MappingProxyType(
    {
        "GSE224218": 49.0,
        "NHANES_DNAM": 34.0,
        "TCGA-SKCM": 49.0,
        "TCGA-NORMAL": 34.0,
        "MGH_COVID19": 34.0,
        "NHANES_III": 24.0,
        "NHANES_IV": 34.0,
        "MESA_PROTEOME_T2D": 34.0,
        "MESA_PROTEOME_AF": 34.0,
        "MESA_RNA_T2D": 34.0,
    }
)
"""Canvas height of each cohort's panel.

The heights are declared here because the registry is built at import, which must not
read config. A test checks them against the full inventory of retained frames.
"""


def _canvas_height_mm(dataset: str) -> float:
    """Return the fixed page-grid height for one retained cohort."""
    return _CANVAS_HEIGHTS_MM[dataset]


def extended_data_7_part_specs() -> Mapping[str, FigurePartSpec]:
    """Return one immutable interval-panel declaration per cohort, in display order.

    Every canvas is one third of the page wide (61 mm), and its height follows the
    cohort's clock count.
    """
    specs = (
        FigurePartSpec(
            key=_dataset_key(dataset),
            group="extended_data_figure_7",
            width_mm=61.0,
            height_mm=_CANVAS_HEIGHTS_MM[dataset],
            title=f"{dataset_label(dataset)} clock intervals",
            sources=(f"extended_data_figure_7/{_dataset_key(dataset)}.csv",),
            value_grid="x",
        )
        for dataset in _display_dataset_order()
    )
    return MappingProxyType({spec.key: spec for spec in specs})


EXTENDED_DATA_7_PART_SPECS = extended_data_7_part_specs()
_DATASET_BY_KEY = MappingProxyType(
    {_dataset_key(dataset): dataset for dataset in _display_dataset_order()}
)


def _safe_log_limits(point_estimates: np.ndarray) -> tuple[float, float]:
    """Return a fixed floor at HR 0.5 and an upper cap that resists outlying estimates."""
    point_estimates = np.asarray(point_estimates, dtype=float)
    if point_estimates.size == 0:
        return float(np.log10(_HR_FLOOR)), float(np.log10(_HR_CENTRAL_CEILING))
    if not np.isfinite(point_estimates).all() or np.any(point_estimates <= 0.0):
        raise ValueError("log interval values must be finite and positive")
    logged = np.log10(point_estimates)
    centre = float(np.median(logged))
    median_absolute_deviation = float(np.median(np.abs(logged - centre)))
    robust_sigma = 1.4826 * median_absolute_deviation
    upper = max(centre + max(3.0 * robust_sigma, 0.08), float(np.log10(_HR_CENTRAL_CEILING)))
    return float(np.log10(_HR_FLOOR)), upper


def _outward_cut(
    outliers: np.ndarray,
    inner: float | None,
    minimum: float,
    pad: float,
    extreme: float,
) -> tuple[float, float | None]:
    """Place one side's central edge and, if a break is warranted, its compressed pane.

    The function works in outward coordinates, which are log10 HR for the upper side and
    its negation for the lower side. ``outliers`` are the estimates beyond the robust limit,
    in outward order, and ``inner`` is the outermost estimate within it. Moving outward, an
    estimate stays on the central scale, which then ends ``pad`` beyond it, unless it lies
    at least ``_PANE_CLEARANCE`` of the compressed pane's span beyond the break. A compressed pane
    therefore never crowds an estimate against its break.

    Returns:
        The central edge and the compressed pane's outer edge, or ``None`` when every
        estimate stays on the central scale.
    """
    last = minimum if inner is None else max(minimum, inner)
    index = 0
    while True:
        cut = last + pad
        while index < outliers.size and outliers[index] <= cut:
            last = max(last, float(outliers[index]))
            index += 1
            cut = last + pad
        if index == outliers.size:
            return cut, None
        outer = extreme + max((extreme - cut) * _OUTER_MARGIN, _OUTER_MARGIN_MIN)
        if outliers[index] - cut >= _PANE_CLEARANCE * (outer - cut):
            return cut, outer
        last = float(outliers[index])
        index += 1


def _pane_limits(
    point_logs: np.ndarray, low_logs: np.ndarray, high_logs: np.ndarray
) -> tuple[tuple[float, float] | None, tuple[float, float], tuple[float, float] | None]:
    """Return the lower pane, central limits and upper pane for one cohort, in log10 HR.

    The two compressed panes mirror each other. An estimate below the half-HR floor or
    above the robust cap may open a pane on its side; each opened pane reaches the most
    extreme interval bound on that side, so every bound beyond the central scale is drawn
    at its true position. A side without a pane keeps the fixed floor or the padded robust
    cap, and its bounds continue as arrows.
    """
    floor, cap = _safe_log_limits(np.power(10.0, point_logs))
    if point_logs.size == 0:
        return None, (floor, cap), None
    base_pad = _EDGE_PAD * (cap - floor)
    core = point_logs[(point_logs >= floor) & (point_logs <= cap)]
    above = np.sort(point_logs[point_logs > cap])
    below = np.sort(-point_logs[point_logs < floor])
    ceiling = float(np.log10(_HR_CENTRAL_CEILING))
    pad = base_pad
    for _ in range(_PAD_ITERATIONS):
        upper, upper_outer = (
            _outward_cut(
                above,
                float(core.max()) if core.size else None,
                ceiling,
                pad,
                float(max(point_logs.max(), high_logs.max())),
            )
            if above.size
            else (cap + base_pad, None)
        )
        negated_lower, negated_outer = (
            _outward_cut(
                below,
                -float(core.min()) if core.size else None,
                -floor,
                pad,
                float(max(-point_logs.min(), -low_logs.min())),
            )
            if below.size
            else (-floor, None)
        )
        lower = -negated_lower
        wanted = max(base_pad, _CENTRAL_PAD * (upper - lower))
        if wanted <= pad * (1.0 + 1e-9):
            break
        pad = wanted
    span = upper - lower
    if above.size and upper_outer is None:
        upper = max(upper, float(point_logs.max()) + _ARROW_ROOM * span)
    if below.size and negated_outer is None:
        lower = min(lower, float(point_logs.min()) - _ARROW_ROOM * span)
    lower_pane = None if negated_outer is None else (-negated_outer, lower)
    upper_pane = None if upper_outer is None else (upper, upper_outer)
    return lower_pane, (lower, upper), upper_pane


def _clip_arrow(
    ax: Axes,
    *,
    x: float,
    y: float,
    colour: str,
    gid: str,
    segment_edge: float,
) -> None:
    """Continue a visible interval endpoint directly to its truncation boundary.

    The shaft takes the interval's own width and alpha, so the arrow reads as the
    interval's continuation rather than a darker stub.
    """
    arrow = ax.annotate(
        "",
        xy=(x, y),
        xytext=(segment_edge, y),
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-|>",
            "color": colour,
            "lw": _INTERVAL_LINEWIDTH,
            "alpha": _INTERVAL_ALPHA,
            "mutation_scale": 6.5,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=2.5,
    )
    # Snap like the interval's own line, so the raster shaft is not a fainter stub.
    arrow.arrow_patch.set_snap(True)
    arrow.set_gid(gid)


def _break_mark(ax: Axes, x: float, *, gid: str) -> None:
    """Draw one pane edge's fixed 60-degree discontinuity marks, at the bottom and the top.

    With the facing pane's marks they form a visible pair of slashes on each side of the
    gap, at the bottom spine and again along the top of the plot area.
    """
    for y in (0.0, 1.0):
        ax.plot(
            [x],
            [y],
            linestyle="none",
            marker=_BREAK_MARKER,
            markersize=_BREAK_MARK_SIZE,
            markeredgewidth=_BREAK_MARK_WIDTH,
            markeredgecolor=_BREAK_MARK_COLOR,
            markerfacecolor="none",
            transform=ax.transAxes,
            clip_on=False,
            gid=gid,
            zorder=6,
        )


def _add_panes(ax: Axes, display: IntervalDisplay) -> dict[str, Axes]:
    """Split the axes into the central pane and its compressed panes, left to right."""
    position = ax.get_position()
    pane_width = position.width * _PANE_WIDTH
    gap = position.width * _PANE_GAP
    flanks = (display.lower_limits is not None) + (display.tail_limits is not None)
    central_width = position.width - flanks * (pane_width + gap)
    x0, y0, height = position.x0, position.y0, position.height
    panes: dict[str, Axes] = {}
    if display.lower_limits is not None:
        panes["lower"] = ax.figure.add_axes([x0, y0, pane_width, height], sharey=ax)
        x0 += pane_width + gap
    ax.set_position([x0, y0, central_width, height])
    panes["central"] = ax
    if display.tail_limits is not None:
        panes["tail"] = ax.figure.add_axes(
            [x0 + central_width + gap, y0, pane_width, height], sharey=ax
        )
    limits = {
        name: extent
        for name, extent in (
            ("lower", display.lower_limits),
            ("central", display.central_limits),
            ("tail", display.tail_limits),
        )
        if extent is not None
    }
    names = tuple(panes)
    for index, name in enumerate(names):
        pane = panes[name]
        pane.set_xlim(*limits[name])
        pane.set_autoscalex_on(False)
        pane.spines["right"].set_visible(False)
        if index:
            pane.spines["left"].set_visible(False)
            pane.tick_params(axis="y", left=False, labelleft=False)
            _break_mark(pane, 0.0, gid=f"axis_break:{name}:left")
        if index < len(names) - 1:
            _break_mark(pane, 1.0, gid=f"axis_break:{name}:right")
    return panes


def _label_width_mm(fig: Figure, text: str) -> float:
    """Measure one x tick label at its exported size."""
    probe = fig.text(0.0, 0.0, text, fontsize=MATH_SCRIPT_PARENT_PT)
    try:
        width = probe.get_window_extent(fig.canvas.get_renderer()).width
    finally:
        probe.remove()
    return width / fig.dpi * 25.4


def _usable_tick_range(
    limits: tuple[float, float], width_mm: float, *, name: str, breaks: tuple[bool, bool]
) -> tuple[float, float]:
    """Shrink one pane's limits so tick labels stay clear of breaks and the canvas edge."""
    low, high = limits
    per_mm = (high - low) / width_mm
    if name == "central":
        inner, outer = _BREAK_TICK_MARGIN_MM * per_mm, (0.0, 0.0)
    else:
        inner = max(
            _COMPRESSED_TICK_FRACTION * (high - low), _COMPRESSED_BREAK_TICK_MARGIN_MM * per_mm
        )
        outer = (
            _LOWER_OUTER_TICK_MARGIN_MM * per_mm,
            _UPPER_OUTER_TICK_MARGIN_MM * per_mm,
        )
    return (
        low + (inner if breaks[0] else outer[0]),
        high - (inner if breaks[1] else outer[1]),
    )


def _decade_labels_clear(fig: Figure, ticks: np.ndarray, width_per_decade: float) -> bool:
    """Return whether neighbouring decade labels keep the minimum gap at their exported size."""
    labels = _pane_tick_labels(ticks)
    widths = [_label_width_mm(fig, label) for label in labels]
    return all(
        (right - left) * width_per_decade >= (left_width + right_width) / 2.0 + _TICK_LABEL_GAP_MM
        for left, right, left_width, right_width in zip(
            ticks[:-1], ticks[1:], widths[:-1], widths[1:], strict=True
        )
    )


def _central_ticks(fig: Figure, first: float, last: float, width_per_decade: float) -> np.ndarray:
    """Return three or four decade ticks on a round step for the central pane, else 1-2-5 ticks.

    Wide plain labels such as ``10,000`` take a coarser decade step when their
    neighbours would crowd them.
    """
    ticks = decade_ticks(first, last, max_intervals=3)
    if ticks.size >= 3:
        for intervals in (3, 2):
            candidate = decade_ticks(first, last, max_intervals=intervals)
            if candidate.size < 3:
                break
            ticks = candidate
            if _decade_labels_clear(fig, ticks, width_per_decade):
                return ticks
        return ticks
    fine = np.asarray(
        [
            math.log10(mantissa * 10.0**exponent)
            for exponent in range(math.floor(first) - 1, math.ceil(last) + 1)
            for mantissa in (1.0, 2.0, 5.0)
        ]
    )
    fine = fine[(fine >= first - 1e-12) & (fine <= last + 1e-12)]
    candidates = fine if 2 <= fine.size <= 6 else ticks
    for stride in range(1, len(candidates)):
        candidate = candidates[::stride]
        if candidate.size >= 2 and _decade_labels_clear(fig, candidate, width_per_decade):
            return candidate
    return candidates[[0, -1]] if candidates.size > 1 else candidates


def _compressed_ticks(fig: Figure, first: float, last: float, width_per_decade: float):
    """Return two round decades whose labels clear each other, else the roundest single decade."""
    for step in _COMPRESSED_TICK_STEPS:
        multiples = np.arange(math.ceil(first / step), math.floor(last / step) + 1) * step
        if multiples.size < 2:
            continue
        pair = multiples[[0, -1]].astype(float)
        if _decade_labels_clear(fig, pair, width_per_decade):
            return pair
    centre = (first + last) / 2.0
    for step in _COMPRESSED_TICK_STEPS:
        multiples = np.arange(math.ceil(first / step), math.floor(last / step) + 1) * step
        if multiples.size:
            return np.asarray([multiples[np.argmin(np.abs(multiples - centre))]], dtype=float)
    return np.asarray([], dtype=float)


def _is_decade(value: float) -> bool:
    return math.isclose(value, round(value), abs_tol=1e-9)


def _pane_powers(ticks: np.ndarray) -> bool:
    """Return whether a pane needs powers because one of its decades leaves the plain window."""
    return decades_need_powers(round(value) for value in ticks if _is_decade(value))


def _pane_tick_labels(ticks: np.ndarray) -> list[str]:
    """Write one pane's log10-HR ticks in that pane's own notation.

    Decades read as plain numerals (``0.01``, ``1``, ``10,000``) unless the pane needs
    powers, and then as mathtext powers with ``1`` for 10^0; 1-2-5 values stay plain.
    """
    powers = _pane_powers(ticks)
    return [
        format_decade_label(round(value), powers=powers)
        if _is_decade(value)
        else plain_number(10.0**value)
        for value in ticks
    ]


def _set_pane_ticks(panes: Mapping[str, Axes]) -> None:
    """Tick every pane on round values, choosing the notation pane by pane.

    A pane is written in plain numerals with thousands separators unless one of its own
    located decades leaves 10^-3 to 10^5; then that pane alone is written in mathtext
    powers, with ``1`` for 10^0, so central panes stay plain beside power tails. The x
    axis keeps one tick size: the mathtext size as soon as any pane carries a power.
    """
    names = tuple(panes)
    fig = panes["central"].figure
    fig.canvas.draw()
    figure_width_mm = fig.get_size_inches()[0] * 25.4
    ticks = {}
    for index, name in enumerate(names):
        limits = panes[name].get_xlim()
        width_mm = panes[name].get_position().width * figure_width_mm
        first, last = _usable_tick_range(
            limits, width_mm, name=name, breaks=(index > 0, index < len(names) - 1)
        )
        if name == "central" and limits[0] <= 0 <= limits[1]:
            first = min(first, 0.0)
        if first > last:
            ticks[name] = np.asarray([], dtype=float)
        elif name == "central":
            ticks[name] = _central_ticks(fig, first, last, width_mm / (limits[1] - limits[0]))
        else:
            ticks[name] = _compressed_ticks(fig, first, last, width_mm / (limits[1] - limits[0]))
    size = tick_label_size(any(_pane_powers(values) for values in ticks.values()))
    for name, pane in panes.items():
        pane.xaxis.set_major_locator(FixedLocator(ticks[name]))
        pane.xaxis.set_major_formatter(FixedFormatter(_pane_tick_labels(ticks[name])))
        pane.xaxis.set_minor_locator(NullLocator())
        pane.tick_params(axis="x", labelsize=size)
    # Measure the final glyphs; comma-formatted labels can exceed the width estimate.
    for name, pane in panes.items():
        while len(ticks[name]) > 1:
            fig.canvas.draw()
            boxes = [
                label.get_window_extent(fig.canvas.get_renderer())
                for label in pane.get_xticklabels()
            ]
            if not any(a.overlaps(b) for a, b in pairwise(boxes)):
                break
            ticks[name] = ticks[name][::2]
            pane.xaxis.set_major_locator(FixedLocator(ticks[name]))
            pane.xaxis.set_major_formatter(FixedFormatter(_pane_tick_labels(ticks[name])))


def _key_handles(display: IntervalDisplay) -> list[Line2D]:
    """Return the score-state key and nominal nonsignificance encoding."""
    mixed = len(display.modalities) > 1
    marker = "" if mixed else MODALITY_MARKERS[display.modalities[0]]
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            color=SCORE_STATE_COLORS[state],
            markerfacecolor=SCORE_STATE_COLORS[state],
            linestyle="-",
            linewidth=1.2 if mixed else 0.7,
            markersize=3.5,
            label=label,
        )
        for state, label in SCORE_STATE_LABELS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker=marker or "o",
            color="#999999",
            markerfacecolor="none",
            linestyle="none",
            markersize=3.5,
            label=r"$P \geq 0.05$",
        )
    )
    return handles


def _plot_centre(fig: Figure) -> float:
    """Return the horizontal centre of the plot area (all panes), in figure units."""
    positions = [axes.get_position() for axes in fig.axes]
    return (min(box.x0 for box in positions) + max(box.x1 for box in positions)) / 2.0


def _row_key(fig: Figure, handles: list[Line2D], *, top: float, gid: str):
    """Place one frameless single-row 6 pt key centred over the plot area."""
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, top),
        bbox_transform=fig.transFigure,
        ncol=len(handles),
        fontsize=TICK_LABEL_PT,
        frameon=False,
        handlelength=0.6,
        handletextpad=0.35,
        columnspacing=0.3,
        borderpad=0.0,
        borderaxespad=0.0,
    )
    legend.set_gid(gid)
    return legend


def _draw_header(fig: Figure, display: IntervalDisplay) -> float:
    """Draw the bold cohort title at the top left and return the header's lower edge.

    The lower edge is in figure units. The title starts after the panel-letter slot, like
    every other panel title. It reads "cohort · modality", or the cohort alone when the
    label already names the modality. That happens when the label ends with the modality
    (NHANES DNAm) or belongs to an external cohort, whose label names its assay and
    endpoint (MESA proteomics, T2D).
    """
    height_mm = fig.get_size_inches()[1] * 25.4
    cohort = dataset_label(display.dataset)
    modalities = " + ".join(MODALITY_LABELS[modality] for modality in display.modalities)
    if display.dataset in external_dataset_order():
        modalities = cohort
    fig.text(
        PANEL_TITLE_INSET_MM / (fig.get_size_inches()[0] * 25.4),
        1.0 - _TITLE_TOP_MM / height_mm,
        cohort
        if cohort.endswith(f" {modalities}") or cohort == modalities
        else f"{cohort} · {modalities}",
        ha="left",
        va="top",
        weight="bold",
        fontsize=TEXT_PT,
        gid="title:dataset",
    )
    fig.canvas.draw()
    title = next(t for t in fig.texts if t.get_gid() == "title:dataset")
    return float(
        fig.transFigure.inverted().transform(
            (0.0, title.get_window_extent(fig.canvas.get_renderer()).y0)
        )[1]
    )


def _display_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one cohort's rows from top to bottom, by modality and then source clock order.

    The validated source keeps the declared clock order, so a cohort with two modalities
    follows the declared modality order.
    """
    clock_index = {clock: index for index, clock in enumerate(rows["clock"].drop_duplicates())}
    order = sorted(
        range(len(rows)),
        key=lambda position: display_sort_key(
            rows["modality"].iat[position], clock_index=clock_index[rows["clock"].iat[position]]
        ),
    )
    return rows.iloc[order]


def build_interval_display(rows: pd.DataFrame, *, dataset: str) -> IntervalDisplay:
    """Build the interval display geometry for one dataset without drawing any artists."""
    if set(rows["dataset"]) != {dataset}:
        raise ValueError("interval rows must match the requested dataset")
    modality_order = _display_modalities(dataset)
    observed_modalities = tuple(dict.fromkeys(rows["modality"]))
    if set(observed_modalities) != set(modality_order):
        raise ValueError("interval rows must contain every declared dataset modality")
    rows = _display_rows(rows)
    clocks = tuple(rows["clock"].drop_duplicates())
    centres = {clock: float(len(clocks) - 1 - index) for index, clock in enumerate(clocks)}
    ok_rows = rows.loc[reportable_finite_estimate_mask(rows.fit_status)]
    lower_limits, limits, tail_limits = _pane_limits(
        np.log10(ok_rows["HR"].to_numpy(dtype=float)),
        np.log10(ok_rows["CI_low"].to_numpy(dtype=float)),
        np.log10(ok_rows["CI_high"].to_numpy(dtype=float)),
    )
    span = limits[1] - limits[0]
    points = []
    for row in rows.itertuples(index=False):
        if row.fit_status not in ("ok", "weakly_identified"):
            continue
        low_log, point_log, high_log = np.log10((row.CI_low, row.HR, row.CI_high))
        points.append(
            IntervalPoint(
                clock=row.clock,
                modality=row.modality,
                state=row.score_state,
                fit_status=row.fit_status,
                p=float(row.p),
                y=centres[row.clock] + _STATE_OFFSETS[row.score_state],
                ci_low=float(row.CI_low),
                hr=float(row.HR),
                ci_high=float(row.CI_high),
                low_log=float(low_log),
                point_log=float(point_log),
                high_log=float(high_log),
            )
        )
    return IntervalDisplay(
        dataset=dataset,
        modalities=modality_order,
        clocks=clocks,
        centres=tuple(centres[clock] for clock in clocks),
        central_limits=limits,
        tail_limits=tail_limits,
        lower_limits=lower_limits,
        low_anchor=limits[0] + 0.075 * span,
        high_anchor=limits[1] - 0.075 * span,
        points=tuple(points),
        row_count=len(rows),
    )


def _interval_segments(
    display: IntervalDisplay, point: IntervalPoint
) -> dict[str, tuple[float, float]]:
    """Split one interval across the panes it reaches, ending at an arrow anchor if cut."""
    low, high = display.central_limits
    segments: dict[str, tuple[float, float]] = {}
    if display.lower_limits is not None and point.low_log < low:
        segments["lower"] = (point.low_log, min(point.high_log, low))
    if point.high_log >= low and point.low_log <= high:
        left, right = point.low_log, point.high_log
        # A bound continuing into a compressed pane stops at the break. One with no pane on
        # its side stops at the arrow anchor, or at a central estimate beyond that anchor.
        if left < low:
            left = low if display.lower_limits is not None else display.low_anchor
            if low <= point.point_log:
                left = min(left, point.point_log)
        if right > high:
            right = high if display.tail_limits is not None else display.high_anchor
            if point.point_log <= high:
                right = max(right, point.point_log)
        segments["central"] = (left, right)
    if display.tail_limits is not None and point.high_log > high:
        segments["tail"] = (max(point.low_log, high), point.high_log)
    return segments


def _draw_interval_point(
    panes: Mapping[str, Axes],
    display: IntervalDisplay,
    point: IntervalPoint,
    audit: _IntervalAudit,
) -> None:
    """Draw one normalized point and record its explicit display transformations."""
    low, high = display.central_limits
    state, y = point.state, point.y
    colour = SCORE_STATE_COLORS[state]
    if point.p >= 0.05:
        from matplotlib.colors import to_rgb

        colour = tuple(0.5 + 0.5 * value for value in to_rgb(colour))
    suffix = f"{point.clock}:{state}"
    audit.raw_values[(point.clock, state)] = (point.ci_low, point.hr, point.ci_high)
    point_pane = display.pane_of(point.point_log)
    segments = _interval_segments(display, point)
    for pane_name, (shown_low, shown_high) in segments.items():
        intervals = panes[pane_name].hlines(
            y,
            shown_low,
            shown_high,
            color=colour,
            linewidth=_INTERVAL_LINEWIDTH,
            alpha=_INTERVAL_ALPHA,
            zorder=2,
        )
        intervals.set_gid(
            f"interval:ci:{suffix}"
            if pane_name == point_pane
            else f"interval:ci_context:{suffix}:{pane_name}"
        )
    panes[point_pane].scatter(
        point.point_log,
        y,
        marker=MODALITY_MARKERS[point.modality],
        s=_MARKER_AREA,
        facecolor="none" if point.p >= 0.05 else colour,
        edgecolor=colour,
        linewidth=0.7,
        clip_on=False,
        zorder=3,
        gid=f"interval:point:{suffix}",
    )
    continuations = []
    if display.lower_limits is None and point.low_log < low:
        audit.explicit_clips.append(("ci", point.clock, state, "low", point.ci_low))
        continuations.append(("low", low, segments["central"][0]))
    if display.tail_limits is None and point.high_log > high:
        audit.explicit_clips.append(("ci", point.clock, state, "high", point.ci_high))
        continuations.append(("high", high, segments["central"][1]))
    for direction, boundary, edge in continuations:
        audit.explicit_continuations.append((point.clock, state, direction))
        _clip_arrow(
            panes["central"],
            x=boundary,
            y=y,
            colour=colour,
            gid=f"interval:continuation:{suffix}:{direction}",
            segment_edge=edge,
        )
    for kind, raw in (("ci", point.low_log), ("point", point.point_log)):
        if display.lower_limits is not None and raw < low:
            audit.scale_break_records.append((kind, point.clock, state, "low", float(10.0**raw)))
    for kind, raw in (("ci", point.high_log), ("point", point.point_log)):
        if display.tail_limits is not None and raw > high:
            audit.scale_break_records.append((kind, point.clock, state, "high", float(10.0**raw)))


def _require_axis_labels_on_canvas(fig: Figure, ax: Axes) -> None:
    """Fail when a clock label would come closer than the text margin to the canvas edge.

    The plot area keeps its fixed 25.5 mm left edge on every asset, so plot areas align
    on an assembled page. A label that does not fit raises an error instead of moving the
    plot area.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [tick for tick in ax.get_yticklabels() if tick.get_visible() and tick.get_text()]
    if not texts:
        return
    leftmost = min(text.get_window_extent(renderer).x0 for text in texts)
    if leftmost - fig.bbox.x0 < _CANVAS_TEXT_MARGIN_MM / 25.4 * fig.dpi - 0.5:
        raise ValueError("an ED7 clock label leaves the canvas text margin")


def _require_header_above_plot(fig: Figure, header_bottom: float) -> None:
    """Fail when the key rows reach into the fixed plot area."""
    height_mm = fig.get_size_inches()[1] * 25.4
    top = max(axes.get_position().y1 for axes in fig.axes)
    if header_bottom < top + _HEADER_GAP_MM / height_mm:
        raise ValueError("the ED7 header overlaps the plot area")


def _centre_x_label(panes: Mapping[str, Axes]) -> None:
    """Centre the x label under all panes, just below their lowest tick label."""
    ax = panes["central"]
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [pane.get_window_extent(renderer) for pane in panes.values()]
    ticks = [
        label.get_window_extent(renderer)
        for pane in panes.values()
        for label in pane.get_xticklabels()
        if label.get_visible() and label.get_text()
    ]
    lowest = min((tick.y0 for tick in ticks), default=min(box.y0 for box in boxes))
    own = ax.get_window_extent(renderer)
    centre = (min(box.x0 for box in boxes) + max(box.x1 for box in boxes)) / 2.0
    pad = ax.xaxis.labelpad * fig.dpi / 72.0
    ax.xaxis.set_label_coords((centre - own.x0) / own.width, (lowest - pad - own.y0) / own.height)


def _configure_interval_axes(panes: Mapping[str, Axes], display: IntervalDisplay) -> None:
    """Set the rows, the HR = 1 reference, the x label and the empty-panel note."""
    ax = panes["central"]
    unity = ax.axvline(0.0, **ZERO_REFERENCE_STYLE, zorder=1)
    unity.set_gid("reference:unity")
    ax.set_ylim(-0.55, len(display.clocks) - 0.45)
    ax.set_yticks(display.centres, [_interval_tick_label(clock) for clock in display.clocks])
    for label in ax.get_yticklabels():
        label.set_linespacing(1.1)
    ax.set_xlabel(_X_LABEL)
    if not display.points:
        note = ax.text(
            0.5,
            0.5,
            f"0/{display.row_count} estimable",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=TICK_LABEL_PT,
            color=SECONDARY_TEXT_COLOR,
        )
        note.set_gid("annotation:estimable_count")


def _assign_interval_audit(ax: Axes, display: IntervalDisplay, audit: _IntervalAudit) -> None:
    """Attach the renderer's audit record to the figure."""
    limits, tail_limits, lower_limits = (
        display.central_limits,
        display.tail_limits,
        display.lower_limits,
    )
    ax.figure._hrgaming_display_limits_hr = (
        float(10.0 ** limits[0]),
        float(10.0 ** limits[1]),
    )
    ax.figure._hrgaming_raw_interval_values = MappingProxyType(audit.raw_values)
    ax.figure._hrgaming_explicit_clip_records = tuple(audit.explicit_clips)
    ax.figure._hrgaming_explicit_clip_count = len(audit.explicit_clips)
    ax.figure._hrgaming_explicit_continuations = tuple(audit.explicit_continuations)
    ax.figure._hrgaming_explicit_continuation_count = len(audit.explicit_continuations)
    ax.figure._hrgaming_scale_break_records = tuple(audit.scale_break_records)
    ax.figure._hrgaming_tail_limits_hr = (
        None
        if tail_limits is None
        else (float(10.0 ** tail_limits[0]), float(10.0 ** tail_limits[1]))
    )
    ax.figure._hrgaming_lower_limits_hr = (
        None
        if lower_limits is None
        else (float(10.0 ** lower_limits[0]), float(10.0 ** lower_limits[1]))
    )
    ax.figure._hrgaming_silent_clip_count = 0


def draw_clock_intervals(ax: Axes, rows: pd.DataFrame, *, dataset: str) -> Mapping[str, Axes]:
    """Draw all three source-exact estimates and intervals for every clock.

    Returns:
        The drawn panes, left to right, keyed ``lower``, ``central`` and ``tail``.
    """
    display = build_interval_display(rows, dataset=dataset)
    panes = _add_panes(ax, display)
    audit = _IntervalAudit()
    for point in display.points:
        _draw_interval_point(panes, display, point, audit)
    _configure_interval_axes(panes, display)
    _set_pane_ticks(panes)
    _assign_interval_audit(ax, display, audit)
    ax.figure._hrgaming_interval_display = display
    return MappingProxyType(panes)


def _lay_out_interval_part(fig: Figure, panes: Mapping[str, Axes], *, grid: str) -> None:
    """Draw the header, check the fixed geometry, centre the x label and add the grid.

    The value grid comes last, once limits, ticks and pane positions are final; it skips
    the tick at HR = 1, where the null reference is drawn.
    """
    _require_header_above_plot(fig, _draw_header(fig, fig._hrgaming_interval_display))
    _require_axis_labels_on_canvas(fig, panes["central"])
    _centre_x_label(panes)
    for name, pane in panes.items():
        value_grid(pane, grid, skip=(0.0,) if name == "central" else ())
    if len(panes) > 1:
        require_matplotlib_panel_alignment(tuple(panes.values()), share=("top", "bottom", "height"))


def build_extended_data_7_part(
    key: str,
    *,
    intervals: pd.DataFrame | None = None,
    atomic: bool = False,
):
    """Validate the source package and build one unexported ED7 atomic asset."""
    try:
        spec = EXTENDED_DATA_7_PART_SPECS[key]
        dataset = _DATASET_BY_KEY[key]
    except KeyError as error:
        raise ValueError(f"unknown Extended Data 7 part: {key!r}") from error
    if intervals is None:
        raise ValueError(f"part {key!r} requires intervals")
    validated = intervals.copy() if atomic else validate_interval_source(intervals)
    rows = validated.loc[validated["dataset"].eq(dataset)].copy()

    fig, ax = new_part_figure(spec)
    try:
        width_mm, height_mm = spec.dimensions_mm
        top_mm = _HEADER_MM
        place_axes_mm(
            fig,
            ax,
            left=_PLOT_LEFT_MM,
            bottom=_PLOT_BOTTOM_MM,
            width=width_mm - _PLOT_LEFT_MM - _PLOT_RIGHT_MM,
            height=height_mm - _PLOT_BOTTOM_MM - top_mm,
        )
        panes = draw_clock_intervals(ax, rows, dataset=dataset)
        _lay_out_interval_part(fig, panes, grid=spec.value_grid)
        fig._hrgaming_dataset = dataset
        modalities = _display_modalities(dataset)
        fig._hrgaming_modalities = modalities
        # A single-modality cohort records its modality. TCGA mixes modalities, so it
        # records none.
        fig._hrgaming_modality = modalities[0] if len(modalities) == 1 else None
        fig._hrgaming_biological_cohort_count = declared_biological_cohort_count()
        fig._hrgaming_cohort_modality_arm_count = sum(
            len(arms) for arms in declared_dataset_modalities().values()
        )
        fig._hrgaming_dependence_groups = declared_dependence_groups()
        fig._hrgaming_independent_replications = False
        fig._hrgaming_x_transform = "log10"
        reportable = reportable_finite_estimate_mask(rows.fit_status)
        fig._hrgaming_estimable_count = int(reportable.sum())
        fig._hrgaming_weakly_identified_count = int(rows.fit_status.eq("weakly_identified").sum())
        failures = rows.loc[~reportable]
        failure_counts = {
            status: int(count)
            for status, count in failures.fit_status.value_counts(sort=False).items()
        }
        fig._hrgaming_failure_counts = MappingProxyType(failure_counts)
        fig._hrgaming_failures = tuple(
            (row.clock, row.score_state, row.fit_status, row.fit_error)
            for row in failures.itertuples(index=False)
        )
        source = spec.sources[0]
        fig._hrgaming_displayed_source_counts = {source: len(rows)}
        return finalize_part(
            fig,
            spec,
            source_counts={source: len(rows)},
            source_fields={source: ED7_INTERVAL_COLUMNS},
            finite_values_clipped=bool(fig._hrgaming_explicit_continuation_count),
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "EXTENDED_DATA_7_PART_SPECS",
    "IntervalDisplay",
    "build_extended_data_7_part",
    "build_interval_display",
    "draw_clock_intervals",
    "extended_data_7_part_specs",
]
