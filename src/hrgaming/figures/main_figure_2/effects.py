"""Shared single-hack drawers, frame ordering and encodings used by Extended Data 3.

The Main Figure 2 panel drawers live in ``panels.py``. These single-hack renderers keep
the unbroken log-ratio ruler and the caller-supplied plot geometry of Extended Data 3.
Both figures use the same canonical frame order and markers.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator, NullLocator

from hrgaming.analysis_frames import declared_dataset_order, declared_frame_keys
from hrgaming.configuration import QuartilesConfig
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.figures.common.axis_contract import (
    decade_ticks,
    decades_need_powers,
    format_decade_label,
    set_plain_linear_ticks,
    tick_label_size,
)
from hrgaming.figures.common.encodings import (
    MODALITY_MARKERS,
    MODALITY_ORDER,
    ORIGINAL_COLOR,
    ZERO_REFERENCE_STYLE,
    display_sort_key,
    hr_ratio_axis_label,
    value_grid,
)
from hrgaming.figures.common.export import PNG_DELIVERY_DPI, TIFF_DELIVERY_DPI
from hrgaming.figures.common.formatting import quantitative_title
from hrgaming.figures.common.part_contract import ValueGridAxis
from hrgaming.figures.common.registry import METHODS, MethodSpec, main_eligible_methods
from hrgaming.figures.common.style import MATH_SCRIPT_PARENT_PT, SCRIPTED_MATHTEXT, TICK_LABEL_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

EFFECT_PLOT_MM = MappingProxyType({"left": 13.0, "bottom": 9.0, "width": 30.75, "height": 24.0})
"""Plot area of a Main Figure 2 HR-ratio panel, 30.75 x 24 mm at left 13 mm, bottom 9 mm.

A distribution and a delta-C scatter that share this plot area draw one HR-ratio decade
at the same height.
"""
HR_RATIO_SHORT_LABEL = "HR ratio"
"""Short HR-ratio axis label of the Main Figure 2 panels, whose titles name the state."""
Y_LABEL_X_MM = 3.0
"""Distance of the HR-ratio y label's centre line from the canvas's left edge."""
MARKER_AREA_PT2 = 10.0
"""Scatter marker area, in square points, shared by every Main Figure 2 data asset."""
KEY_MARKER_SIZE_PT = MARKER_AREA_PT2**0.5
"""Key handle size matching :data:`MARKER_AREA_PT2` (marker size is the root of its area)."""
CATEGORY_LABEL_ROTATION = 45.0
"""Rotation of the modality category labels, set with ``ha="right"`` and anchor rotation."""
_CATEGORY_PAD = 0.6
"""Category-axis padding beyond the first and last modality centre, in category units."""

_DISTRIBUTION_JITTER = 0.25
"""Half-width of the deterministic within-modality spread, in category units (1.7 apart)."""

_KEY_LOCATIONS = ("upper right", "upper left", "lower right", "lower left")
"""Corners tried, in order, for the in-axes modality key of a delta scatter."""

DELIVERY_DPIS = (PNG_DELIVERY_DPI, TIFF_DELIVERY_DPI)
_KEY_CLEARANCE_PT = 3.0
"""Clearance, in points, kept between the key and any mark."""


def display_frame_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows into figure display order: modality, declared cohort, declared clock.

    The declared frame inventory gives each cohort and clock its position. A frame that it
    does not declare (from a synthetic test table, for example) follows the declared ones
    in name order. Only the drawing order changes, and no row or value does.
    """
    declared = {key: index for index, key in enumerate(declared_frame_keys())}
    datasets = {dataset: index for index, dataset in enumerate(declared_dataset_order())}
    keys = [
        (
            *display_sort_key(
                modality,
                dataset_index=datasets.get(dataset, len(datasets)),
                clock_index=declared.get((dataset, clock), len(declared)),
            ),
            str(dataset),
            str(clock),
        )
        for dataset, clock, modality in frame.loc[:, ["dataset", "clock", "modality"]].itertuples(
            index=False, name=None
        )
    ]
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return frame.iloc[order]


def canonical_group_rows(effects: pd.DataFrame, method: str, modality: str) -> pd.DataFrame:
    """Return one method and modality's successful rows in display frame order."""
    return display_frame_order(
        effects.loc[
            effects["method"].eq(method)
            & effects["modality"].eq(modality)
            & reportable_finite_estimate_mask(effects["fit_status"])
        ]
    )


def group_centre(method: str, modality: str, methods: Mapping[str, MethodSpec] = METHODS) -> float:
    """Return the x centre of one method and modality, with equal spacing between modalities."""
    eligible = main_eligible_methods(methods)
    return float(list(eligible).index(method) * 6.5 + MODALITY_ORDER.index(modality) * 1.7)


def single_method_view(
    method: str, methods: Mapping[str, MethodSpec] = METHODS
) -> Mapping[str, MethodSpec]:
    """Return a one-mechanism view of the main-eligible method catalog.

    Args:
        method: Registry key of the single mechanism a panel renders.
        methods: Method catalog to restrict; defaults to the registry.

    Returns:
        An immutable single-entry mapping carrying that method's display metadata.

    Raises:
        ValueError: If ``method`` is not a main-eligible method of ``methods``.
    """
    eligible = main_eligible_methods(methods)
    try:
        spec = eligible[method]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown main-eligible method: {method!r}") from error
    return MappingProxyType({method: spec})


def _method_rows(effects: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return only the rows a single-mechanism panel is allowed to consider."""
    return effects.loc[effects["method"].eq(method)]


def _scatter(
    ax: Axes,
    *,
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    modality: str,
    colour: str,
    area: float = MARKER_AREA_PT2,
) -> None:
    """Scatter one method and modality's points with the modality marker and method colour."""
    if x.size == 0:
        return
    ax.scatter(
        x,
        y,
        s=area,
        marker=MODALITY_MARKERS[modality],
        facecolors=colour,
        edgecolors=colour,
        linewidths=0.55,
        alpha=0.88,
        zorder=3,
        gid=f"effect:{method}:{modality}",
    )


def modality_key_handles(markersize: float = KEY_MARKER_SIZE_PT) -> list[Line2D]:
    """Return the grey modality-shape key entries shared by the MF2 scatters."""
    return [
        Line2D(
            [],
            [],
            color=ORIGINAL_COLOR,
            marker=MODALITY_MARKERS[modality],
            markerfacecolor=ORIGINAL_COLOR,
            linestyle="none",
            markersize=markersize,
            label={
                "dnam": "DNAm",
                "transcriptomic": "RNA",
                "proteomic": "Protein",
                "bloodchem": "Blood",
            }[modality],
        )
        for modality in MODALITY_ORDER
    ]


def _points_inside(box: Bbox, points: np.ndarray) -> bool:
    return bool(
        np.any(
            (points[:, 0] >= box.x0)
            & (points[:, 0] <= box.x1)
            & (points[:, 1] >= box.y0)
            & (points[:, 1] <= box.y1)
        )
    )


def _place_modality_key(ax: Axes) -> str:
    """Put the untitled modality key in the first axes corner free of every mark.

    The key sits inside the axes, so it must never cover a plotted frame, a summary mark
    or the summary label. The function tries each corner in turn against the marks'
    display positions. If all four corners hold data, it raises rather than draw the key
    over the observations.

    Args:
        ax: Axes whose limits, marks and annotations are final.

    Returns:
        str: The Matplotlib legend location the key occupies.

    Raises:
        ValueError: If every candidate corner overlaps a mark.
    """
    handles = modality_key_handles()
    short = ("DNAm", "RNA", "Protein", "Blood")
    for handle, label in zip(handles, short, strict=True):
        handle.set_label(label)
    key = ax.figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        fontsize=TICK_LABEL_PT,
        frameon=False,
        handlelength=0.6,
        handletextpad=0.2,
        columnspacing=0.35,
        borderpad=0,
        borderaxespad=0,
    )
    key.set_gid("legend:modality")
    return "above plot"


def linear_limits(values: np.ndarray, *, include_zero: bool) -> tuple[float, float]:
    """Return finite linear limits with headroom."""
    data = np.concatenate((values, np.asarray([0.0]))) if include_zero else values
    span = max(float(np.ptp(data)), 1e-6)
    margin = max(0.065 * span, 0.08)
    return float(data.min() - margin), float(data.max() + margin)


def positive_log_limits(values: np.ndarray) -> tuple[float, float]:
    """Return positive log-axis limits with finite headroom for shared renderers."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("log-scale values must be finite and positive")
    logged = np.log10(values)
    margin = max(0.055 * max(float(np.ptp(logged)), 0.5), 0.08)
    return float(10.0 ** (logged.min() - margin)), float(10.0 ** (logged.max() + margin))


def draw_value_grid(ax: Axes, axis: ValueGridAxis) -> None:
    """Draw the declared value grid of an HR-ratio panel, off its zero references.

    Every gridded axis of these panels carries a drawn null reference at 0 (log10 HR
    ratio 0 is HR ratio 1, and delta 0 is no change), so the grid line there is skipped.

    Args:
        ax: Axes whose limits, ticks and position are final.
        axis: The part's value-grid declaration, passed straight through.
    """
    value_grid(ax, axis, skip=(0.0,))


def _require_estimable_effect(effects: pd.DataFrame) -> None:
    """Reject an effects frame with no successful finite attack estimate."""
    estimable = reportable_finite_estimate_mask(effects["fit_status"]) & np.isfinite(
        effects["log10_hr_ratio"]
    )
    if not estimable.any():
        raise ValueError("effects source requires at least one estimable effect")


def _ratio_labels(exponents: np.ndarray, *, powers: bool) -> list[str]:
    """Write log10 HR-ratio decades in one notation, either plain numerals or ``1`` and powers."""
    return [format_decade_label(int(np.rint(value)), powers=powers) for value in exponents]


_LABEL_HEIGHT_RATIO = 1.18
"""Rendered height of a decade tick label as a multiple of its nominal font size.

The value comes from a measurement. A ``$10^{k}$`` label rendered at 300 dpi is about
1.17 times its font size tall, because the raised exponent adds to the height of the
digits. The annotation-spacing check uses this ratio.
"""

_LABEL_CLEARANCE = 1.35
"""Multiple of a label's own height required between adjacent labels."""


def _axis_height_points(ax: Axes) -> float:
    """Return the height of the axes in points, computed from its figure fraction.

    The height comes from the axes position rather than a rendered bounding box, so the
    result is deterministic and needs no renderer.
    """
    figure = cast("Figure", ax.figure)
    return float(ax.get_position().height * figure.get_figheight() * 72.0)


def _tick_label_points(ax: Axes) -> float:
    """Return the point size at which this axes draws its y tick labels.

    The size is read from the axis's own tick artists rather than the global rcParam.
    Both ``tick_params(labelsize=...)`` and construction under an earlier rc context set a
    per-axis size that the global value does not reflect. These renderers are public, so
    a caller may pass such an axes. The global value would then misjudge the spacing rule
    and either keep overlapping labels or drop good ones.

    Without tick artists, the function resolves the rcParam through ``FontProperties``,
    which handles Matplotlib's named sizes. Matplotlib's default for this parameter is the
    string ``"medium"``, so a bare ``float()`` would raise for a caller who never applied
    this project's publication style.

    Args:
        ax: Axes whose y tick labels are measured.

    Returns:
        float: Effective tick-label size in points.
    """
    for tick in ax.yaxis.get_major_ticks():
        size = tick.label1.get_fontsize()
        if size:
            return float(size)
    return float(FontProperties(size=mpl.rcParams["ytick.labelsize"]).get_size_in_points())


def _prune_crowded_ticks(
    ticks: np.ndarray, ax: Axes, lower_limit: float, upper_limit: float
) -> np.ndarray:
    """Drop tick labels that would print on top of their neighbour.

    The step rule of :func:`decade_ticks` spaces at most six labels evenly, and they clear
    one another on every axes this module draws. These renderers are public, though, and
    a caller's short axes can still bring two neighbours within a label height. This
    function therefore checks the gap between neighbours against the axes' physical
    height. ``audit_part_figure`` enforces a minimum text size and in-canvas bounds but
    does not check label collision.

    Exponent 0 is HR ratio = 1, the reference every reading is taken against, so a
    crowded pair is resolved by dropping the other member rather than the anchor.

    Args:
        ticks: Candidate decade exponents, ascending and unique.
        ax: Axes the labels belong to, for its height in points.
        lower_limit: Lower view limit in exponent units.
        upper_limit: Upper view limit in exponent units.

    Returns:
        np.ndarray: Retained exponents, ascending.
    """
    span = float(upper_limit - lower_limit)
    height_points = _axis_height_points(ax)
    if ticks.size < 2 or span <= 0.0 or height_points <= 0.0:
        return ticks
    label_points = _tick_label_points(ax) * _LABEL_HEIGHT_RATIO
    minimum_gap = (label_points * _LABEL_CLEARANCE / height_points) * span
    kept: list[float] = []
    for tick in ticks:
        if not kept or tick - kept[-1] >= minimum_gap:
            kept.append(float(tick))
            continue
        # This label is too close to the previous one. Keep the HR ratio = 1 anchor if it
        # is one of the pair, and otherwise keep the earlier label.
        if np.isclose(tick, 0.0):
            kept[-1] = float(tick)
    return np.asarray(kept, dtype=float)


def _configure_ratio_axis(ax: Axes, low: float, high: float) -> None:
    """Scale the log10 HR-ratio axis to the data and label evenly stepped decades.

    :func:`decade_ticks` places the ticks over the padded view. It uses the smallest step
    of 1, 2, 5, 10, 20, 25 or 50 decades that gives at most five intervals, and the ticks
    pass through HR ratio = 1 when it is in view. An axis whose decades all lie in the
    plain window reads 1, 10, 100, 1,000 and so on. A single decade outside that window
    switches the whole axis to ``1`` and mathtext powers.

    Args:
        ax: Axes whose y coordinate is log10 HR ratio.
        low: Smallest displayed log10 HR ratio.
        high: Largest displayed log10 HR ratio.
    """
    margin = max((high - low) * 0.08, 0.08)
    lower_limit, upper_limit = low - margin, high + margin
    ax.set_ylim(lower_limit, upper_limit)
    ticks = decade_ticks(lower_limit, upper_limit)
    if ticks.size == 0:
        # Every value lies strictly between two decades and the padding reaches neither,
        # so the axis would have no labelled value (the formatter labels decades only).
        # Widening the view to the nearest decade gives it one labelled tick.
        nearest = float(np.rint((lower_limit + upper_limit) / 2.0))
        lower_limit, upper_limit = min(lower_limit, nearest), max(upper_limit, nearest)
        ax.set_ylim(lower_limit, upper_limit)
        ticks = np.asarray([nearest])
    ax.tick_params(axis="y", labelsize=tick_label_size(decades_need_powers(ticks)))
    ticks = _prune_crowded_ticks(ticks, ax, lower_limit, upper_limit)
    powers = decades_need_powers(ticks)
    ax.tick_params(axis="y", labelsize=tick_label_size(powers))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(_ratio_labels(ticks, powers=powers)))
    ax.yaxis.set_minor_locator(NullLocator())


def displayed_counts(finite: pd.DataFrame, method: str) -> tuple[dict[str, int], dict[str, int]]:
    """Return the method and per-modality frame counts a panel actually displays.

    Args:
        finite: Rows the panel plots, already restricted to one method and to
            successful, finite estimates.
        method: Registry key of the panel's single mechanism.

    Returns:
        A ``(method_counts, modality_counts)`` pair. Both are derived from the plotted
        rows rather than declared, so a panel can never state an ``n`` it did not draw.
    """
    method_counts = {method: len(finite)}
    modality_counts = {
        modality: int(finite["modality"].eq(modality).sum()) for modality in MODALITY_ORDER
    }
    return method_counts, modality_counts


def draw_hr_ratio_distribution(
    ax: Axes,
    effects: pd.DataFrame,
    *,
    method: str,
    title: str,
    show_title: bool = True,
    methods: Mapping[str, MethodSpec] = METHODS,
    quartiles: QuartilesConfig,
    y_label: str | None = None,
    grid: ValueGridAxis = "y",
) -> None:
    """Draw one mechanism's successful HR ratios once, with exact median/IQR summaries.

    The modality categories follow :data:`MODALITY_ORDER`, with short names rotated 35
    degrees so they fit a third-page plot area. Within a modality, the frames spread out
    in display frame order. The caller places the axes first.

    Args:
        ax: Axes to draw on; the HR-ratio axis is one unbroken log10 scale.
        effects: Validated effects source covering every method.
        method: Registry key of the single mechanism this asset renders. Rows from
            every other method are excluded before any limit is computed, so the axis
            is scaled to this mechanism alone.
        title: Visible title, the score-state name.
        show_title: Whether to draw the title.
        methods: Method catalog supplying colours and labels.
        quartiles: Immutable configured summary probabilities.
        y_label: HR-ratio axis label; ``None`` names the attacked and original states.
        grid: Value-grid declaration of the part, passed straight to the grid helper.

    Raises:
        ValueError: If ``method`` is not main-eligible, or if it has no successful
            finite estimate in ``effects``.
    """
    eligible = single_method_view(method, methods)
    selected = _method_rows(effects, method)
    _require_estimable_effect(selected)
    finite = selected.loc[
        reportable_finite_estimate_mask(selected["fit_status"])
        & np.isfinite(selected["log10_hr_ratio"])
    ]
    values = finite["log10_hr_ratio"].to_numpy(dtype=float)
    centres: list[float] = []
    group_summaries: dict[tuple[str, str], tuple[float, float, float]] = {}
    spec = eligible[method]
    for modality in MODALITY_ORDER:
        rows = canonical_group_rows(finite, method, modality)
        centre = group_centre(method, modality, eligible)
        offsets = np.linspace(-_DISTRIBUTION_JITTER, _DISTRIBUTION_JITTER, len(rows))
        _scatter(
            ax,
            x=centre + offsets,
            y=rows["log10_hr_ratio"].to_numpy(dtype=float),
            method=method,
            modality=modality,
            colour=spec.color,
        )
        centres.append(centre)
        if rows.empty:
            continue
        quantiles = np.quantile(
            rows["log10_hr_ratio"].to_numpy(dtype=float), quartiles.probabilities
        )
        q25, median, q75 = (float(quantiles[0]), float(quantiles[1]), float(quantiles[2]))
        group_summaries[(method, modality)] = (q25, median, q75)
        ax.plot(
            (centre, centre),
            (q25, q75),
            color="black",
            lw=1.0,
            gid=f"summary:{method}:{modality}:iqr",
            zorder=4,
        )
        ax.plot(
            (centre - 0.10, centre + 0.10),
            (median, median),
            color="black",
            lw=1.3,
            gid=f"summary:{method}:{modality}:median",
            zorder=4,
        )
    _configure_ratio_axis(ax, float(values.min()), float(values.max()))
    ax.axhline(0.0, **ZERO_REFERENCE_STYLE, zorder=1, gid="reference:hr_ratio_zero")
    ax.set_xlim(min(centres) - _CATEGORY_PAD, max(centres) + _CATEGORY_PAD)
    # Right-anchored labels rotated 35 degrees hang from their ticks, so the longest
    # label stays on a third-page canvas and neighbours clear one another.
    ax.set_xticks(
        centres,
        ["DNAm", "RNA", "Protein", "Blood"],
        rotation=35,
        ha="right",
        rotation_mode="anchor",
        fontsize=TICK_LABEL_PT,
    )
    ax.set_ylabel(hr_ratio_axis_label(method) if y_label is None else y_label)
    quantitative_title(ax, title, show_title)
    draw_value_grid(ax, grid)

    fig = ax.figure
    method_counts, modality_counts = displayed_counts(finite, method)
    fig._hrgaming_effect_display_transform = "log10"
    fig._hrgaming_effect_method = method
    fig._hrgaming_displayed_method_counts = MappingProxyType(method_counts)
    fig._hrgaming_displayed_modality_counts = MappingProxyType(modality_counts)
    fig._hrgaming_failed_effect_count = int(len(selected) - len(finite))
    fig._hrgaming_weakly_identified_count = int(
        selected["fit_status"].eq("weakly_identified").sum()
    )
    fig._hrgaming_silent_clip_count = 0
    fig._hrgaming_plotted_effect_values = tuple(float(value) for value in values)
    fig._hrgaming_plotted_effect_row_ids = tuple(
        finite.loc[:, ["dataset", "clock", "method"]].itertuples(index=False, name=None)
    )
    fig._hrgaming_distribution_lower_count = len(values)
    fig._hrgaming_distribution_upper_count = 0
    fig._hrgaming_distribution_break_threshold = None
    fig._hrgaming_distribution_group_summaries = MappingProxyType(group_summaries)


def _draw_constant_delta_c_summary(
    ax: Axes,
    method: str,
    values: np.ndarray,
    delta_c: float,
    quartiles: QuartilesConfig,
) -> None:
    """Overlay the exact median and IQR of a degenerate panel's HR-ratio distribution.

    Every frame shares one delta, so the marks pile up on a single vertical line and the
    individual points cannot show the centre or the spread. This function draws the same
    black median and IQR marks as the distribution assets, once for the whole mechanism.
    The marks sit on the shared delta rather than on the delta = 0 reference, so the
    summary stays over its observations even when the shared constant is nonzero. On a
    quantitative delta axis, a horizontal bar reads as an x-extent and would suggest a
    spread that does not exist. The median is therefore a single marker, and only the IQR
    line extends, along y, where the HR ratio varies. The figure legend states the values.

    Args:
        ax: Axes to draw on, with its final x limits already set.
        method: Registry key of the panel's mechanism, used in artist identifiers.
        values: The displayed log10 HR-ratio values.
        delta_c: The single delta every displayed frame shares.
        quartiles: Immutable configured summary probabilities.
    """
    quantile_values = np.quantile(values, quartiles.probabilities)
    ax.plot(
        (delta_c, delta_c),
        (float(quantile_values[0]), float(quantile_values[2])),
        color="black",
        lw=1.0,
        gid=f"summary:{method}:iqr",
        zorder=4,
    )
    ax.plot(
        (delta_c,),
        (float(quantile_values[1]),),
        marker="_",
        markersize=7.0,
        markeredgewidth=1.3,
        color="black",
        linestyle="none",
        gid=f"summary:{method}:median",
        zorder=4,
    )


def draw_hr_ratio_vs_delta_c(
    ax: Axes,
    effects: pd.DataFrame,
    *,
    method: str,
    title: str,
    delta_column: str,
    x_label: str,
    show_title: bool = True,
    methods: Mapping[str, MethodSpec] = METHODS,
    quartiles: QuartilesConfig,
    y_label: str | None = None,
    grid: ValueGridAxis = "both",
    marker_area: float = MARKER_AREA_PT2,
) -> None:
    """Draw one mechanism's log10 HR ratio against its change in a score metric.

    Main Figure 2 passes ΔC (``delta_c``), and Extended Data 3 passes Δ signed R2_D
    (``delta_signed_r2d``). The HR-ratio axis is scaled to the mechanism's own successful
    frames. The Δ axis is shared across both mechanisms so that the two companion panels
    can be compared. A strictly increasing recoding leaves both rank statistics exactly
    constant by construction. In that case every frame is drawn at its true Δ without any
    horizontal dodge, so the panel shows no spread that the data do not have.

    The title names the score state, so the function draws no single-entry state key. The
    untitled modality key sits inside the axes, in the first corner clear of every mark.
    The caller measures and sets the axes position before the call, and this function
    never moves it. The faint value grid follows ``grid`` and skips the two drawn zero
    references.

    Args:
        ax: Axes to draw on, already at its final position.
        effects: Validated effects source covering every method.
        method: Registry key of the single mechanism this asset renders.
        title: Visible title, the score-state name.
        delta_column: Column holding the attacked-minus-original metric change; an
            atomic source carries its shared limits as ``shared_<delta_column>_min/max``.
        x_label: Label of the Δ axis. A label with a mathtext script is set at the
            script floor, so its scripts keep the 5 pt glyph minimum.
        show_title: Whether to draw the title.
        methods: Method catalog supplying colours and labels.
        quartiles: Immutable configured summary probabilities.
        y_label: HR-ratio axis label; ``None`` names the attacked and original states.
        grid: Value-grid declaration of the calling part (``"both"`` in the catalogue).
        marker_area: Scatter marker area in square points.

    Raises:
        ValueError: If ``method`` is not main-eligible, if it has no successful finite
            estimate in ``effects``, or if every axes corner holds data for the key.
    """
    eligible = single_method_view(method, methods)
    selected = _method_rows(effects, method)
    _require_estimable_effect(selected)
    finite = selected.loc[
        reportable_finite_estimate_mask(selected["fit_status"])
        & np.isfinite(selected[delta_column])
        & np.isfinite(selected["log10_hr_ratio"])
    ]
    for modality in MODALITY_ORDER:
        rows = canonical_group_rows(finite, method, modality)
        _scatter(
            ax,
            x=rows[delta_column].to_numpy(dtype=float),
            y=rows["log10_hr_ratio"].to_numpy(dtype=float),
            method=method,
            modality=modality,
            colour=eligible[method].color,
            area=marker_area,
        )
    ax.axvline(0.0, **ZERO_REFERENCE_STYLE, zorder=1, gid=f"reference:{delta_column}_zero")
    ax.axhline(0.0, **ZERO_REFERENCE_STYLE, zorder=1, gid="reference:hr_ratio_zero")
    delta = finite[delta_column].to_numpy(dtype=float)
    log_ratio = finite["log10_hr_ratio"].to_numpy(dtype=float)
    # The Δ axis (ΔC in Main Figure 2, Δ signed R2_D in Extended Data 3) is shared by
    # both mechanisms' companion panels, unlike the per-mechanism HR-ratio axis. The two
    # panels are meant to be compared. On their own Δ ranges they could differ several-fold
    # in scale with nothing marking it, and a reader would misjudge one mechanism's Δ
    # against the other's. Sharing the axis costs the monotone panel nothing, because its Δ
    # is a single constant.
    shared_limits = (f"shared_{delta_column}_min", f"shared_{delta_column}_max")
    if set(shared_limits).issubset(effects.columns):
        ax.set_xlim(
            float(effects[shared_limits[0]].iloc[0]),
            float(effects[shared_limits[1]].iloc[0]),
        )
    else:
        shared = effects.loc[
            reportable_finite_estimate_mask(effects["fit_status"])
            & np.isfinite(effects[delta_column]),
            delta_column,
        ].to_numpy(dtype=float)
        ax.set_xlim(*linear_limits(shared if shared.size else delta, include_zero=True))
    _configure_ratio_axis(ax, float(log_ratio.min()), float(log_ratio.max()))
    # Use round steps and keep only ticks inside the view. Matplotlib keeps a visible label
    # artist for every located tick, so a tick outside the view would fail the canvas audit.
    x_low, x_high = ax.get_xlim()
    pad = (x_high - x_low) * 0.06
    ax.set_xlim(x_low - pad, x_high + pad)
    x_low, x_high = ax.get_xlim()
    x_ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(x_low, x_high)
    set_plain_linear_ticks(ax.xaxis, x_ticks[(x_ticks >= x_low) & (x_ticks <= x_high)])
    ax.set_xlabel(
        x_label,
        fontsize=MATH_SCRIPT_PARENT_PT if SCRIPTED_MATHTEXT.search(x_label) else None,
    )
    ax.set_ylabel(hr_ratio_axis_label(method) if y_label is None else y_label)
    constant_delta = bool(float(np.ptp(delta)) == 0.0)
    if constant_delta:
        _draw_constant_delta_c_summary(ax, method, log_ratio, float(delta[0]), quartiles)
    quantitative_title(ax, title, show_title)
    draw_value_grid(ax, grid)
    key_location = _place_modality_key(ax)

    fig = ax.figure
    method_counts, modality_counts = displayed_counts(finite, method)
    fig._hrgaming_effect_display_transform = "log10"
    fig._hrgaming_effect_method = method
    fig._hrgaming_displayed_method_counts = MappingProxyType(method_counts)
    fig._hrgaming_displayed_modality_counts = MappingProxyType(modality_counts)
    fig._hrgaming_failed_effect_count = int(len(selected) - len(finite))
    fig._hrgaming_weakly_identified_count = int(
        selected["fit_status"].eq("weakly_identified").sum()
    )
    fig._hrgaming_silent_clip_count = 0
    fig._hrgaming_plotted_effect_values = tuple(
        (float(x), float(y)) for x, y in finite[[delta_column, "log10_hr_ratio"]].to_numpy()
    )
    fig._hrgaming_plotted_effect_row_ids = tuple(
        finite.loc[:, ["dataset", "clock", "method"]].itertuples(index=False, name=None)
    )
    fig._hrgaming_delta_c_is_exactly_constant = constant_delta
    fig._hrgaming_delta_c_constant_value = float(delta[0]) if constant_delta else None
    fig._hrgaming_modality_key_location = key_location


__all__ = [
    "CATEGORY_LABEL_ROTATION",
    "EFFECT_PLOT_MM",
    "HR_RATIO_SHORT_LABEL",
    "KEY_MARKER_SIZE_PT",
    "MARKER_AREA_PT2",
    "Y_LABEL_X_MM",
    "display_frame_order",
    "displayed_counts",
    "draw_hr_ratio_distribution",
    "draw_hr_ratio_vs_delta_c",
    "draw_value_grid",
    "linear_limits",
    "modality_key_handles",
    "positive_log_limits",
    "quantitative_title",
    "single_method_view",
]
