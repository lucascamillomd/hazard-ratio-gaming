"""Atomic complete-dose and candidate-search assets for Extended Data Figure 2."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from matplotlib.transforms import ScaledTranslation
from scipy.stats import spearmanr

from hrgaming.analysis_frames import declared_dataset_modalities
from hrgaming.configuration import QuartilesConfig, SweepsConfig
from hrgaming.figures.common.axis_contract import (
    AGE_BLEND_AXIS_LABEL,
    AGE_BLEND_DOSE_TICKS,
    HR_SHORT_AXIS_LABEL,
    MONOTONE_DOSE_AXIS_LABEL,
    MONOTONE_DOSE_TICKS,
    age_blend_display,
    decade_tick_formatter,
    decade_ticks,
    set_plain_linear_ticks,
    tick_label_size,
)
from hrgaming.figures.common.encodings import (
    MODALITY_LABELS,
    MODALITY_LINESTYLES,
    MODALITY_MARKERS,
    MODALITY_ORDER,
    NULL_BAND_COLOR,
    SCORE_STATE_COLORS,
    SCORE_STATE_LABELS,
    SECONDARY_TEXT_COLOR,
    ZERO_REFERENCE_STYLE,
    biological_cohort_count,
    declared_biological_cohort_count,
    declared_dependence_groups,
    value_grid,
)
from hrgaming.figures.common.formatting import clock_label, dataset_label, quantitative_title
from hrgaming.figures.common.layout import (
    QUARTER_WIDTH_MM,
    pin_ylabel_mm,
    place_axes_mm,
)
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    ValueGridAxis,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.registry import METHODS, MethodSpec, main_eligible_methods
from hrgaming.figures.common.style import MATH_SCRIPT_PARENT_PT, TICK_LABEL_PT
from hrgaming.figures.extended_data_figure_2.data import (
    CANDIDATE_GRID_COLUMNS,
    DOSE_DETAIL_COLUMNS,
    DOSE_SUMMARY_COLUMNS,
    validate_candidate_grid_source,
    validate_extended_data_2_dose_sources,
)

_SEARCH_KEY = "edf1_nhanes_monotone_candidate_search"

DoseMetric = Literal["HR", "C", "R2D"]
_DOSE_METRICS = ("HR", "C", "R2D")
# Extended Data 3 draws signed R2_D through this drawer; its detail column carries the sign.
_DETAIL_COLUMNS = {"HR": "HR", "C": "C", "R2D": "signed_R2_D"}
C_AXIS_LABEL = "C-index"
R2D_AXIS_LABEL = r"Signed ${R^2}_D$"
"""Signed R²_D axis label, with the subscript set after the grouped square, not beneath it.

A stacked script shares the text box of the ``2`` above it, which the export collision
audit reads as two overlapping texts.
"""
_Y_LABELS = {"HR": HR_SHORT_AXIS_LABEL, "C": C_AXIS_LABEL, "R2D": R2D_AXIS_LABEL}

DOSE_CANVAS_MM = (QUARTER_WIDTH_MM, 31.5)
"""Canvas of every Extended Data 2 and 3 dose cell, one quarter of the 183 mm page wide."""
DOSE_PLOT_AREA_MM = MappingProxyType({"left": 12.0, "bottom": 7.2, "width": 30.0, "height": 16.5})
"""Dose plot area shared by Extended Data 2 and 3, sized for the 6 and 5.5 pt type tiers."""
SEARCH_CANVAS_MM = (110.0, 50.0)
"""Canvas of the monotone candidate-search panel, 110 x 50 mm."""
SEARCH_PLOT_AREA_MM = MappingProxyType(
    {"left": 12.5, "bottom": 16.5, "width": 95.5, "height": 29.0}
)
"""Plot area of the candidate-search panel, with one category column per candidate."""
Y_LABEL_X_MM = 2.0
"""Centre line of every Extended Data 2 and 3 y label, from the canvas's left edge.

This line keeps the thickest label, the 6 pt scripted ``Signed R²_D``, on the canvas. The
other labels share it so that they align.
"""
_HEADER_TITLE_LIFT_PT = 5.2
"""Lift of the title above its standard pad. ``_draw_header`` does not read it."""
_RHO_GAP_PT = 1.5
"""Gap, in points, between the plot area's top and the rho line.

``_draw_header`` does not read it. It sets the 5.5 pt rho line 4.4 mm below the canvas top.
"""
_FRAME_LINEWIDTH = 0.5
_MEDIAN_LINEWIDTH = 1.2
_MEDIAN_MARKERSIZE = 2.8
_MEDIAN_MARKER_EDGE = 0.3
_MARKER_SPACING_MM = 1.6
"""Smallest distance between two drawn median markers. The median line passes every dose."""
_DOSE_LABEL_GAP_MM = 0.8
"""Smallest gap between two dose tick labels. Below it the inner label is dropped, not its tick."""
_POWER_MAX_INTERVALS = 4
"""Most decade steps on a powers axis, because more powers crowd the 16.5 mm plot height."""
_POWER_LOWER_PAD_MM = 1.8
"""Space left below an extended lowest power tick.

The space keeps the tick clear of the x-axis corner and beyond the value grid's 1.5 mm
edge clearance, so the tick keeps its grid line.
"""
_NULL_FLOOR_RULE_PT = 0.5
"""Band height, in points, below which the null floor is drawn as the reference rule at zero."""
_SAME_TICK = 1e-9


def _dose_eligible_methods(methods: Mapping[str, MethodSpec]) -> Mapping[str, MethodSpec]:
    """Return the eligible methods whose declared dose contract this module can draw."""
    eligible = main_eligible_methods(methods)
    return MappingProxyType(
        {key: method for key, method in eligible.items() if key in {"monotone", "age_blend"}}
    )


def extended_data_2_part_specs(
    methods: Mapping[str, MethodSpec] = METHODS,
) -> Mapping[str, FigurePartSpec]:
    """Return the dose specs, grouped by method, followed by the fixed candidate search."""
    eligible = _dose_eligible_methods(methods)
    specs = [
        FigurePartSpec(
            key=f"edf2_{method.key}_{modality}_dose_{metric.lower()}",
            group="extended_data_figure_2",
            width_mm=DOSE_CANVAS_MM[0],
            height_mm=DOSE_CANVAS_MM[1],
            title=(
                f"{method.short_label}: {MODALITY_LABELS[modality]} "
                f"{'hazard ratio' if metric == 'HR' else 'discrimination'}"
            ),
            sources=(
                f"extended_data_figure_2/edf2_{method.key}_{modality}_dose_{metric.lower()}.csv",
            ),
            value_grid="y",
        )
        for method in eligible.values()
        for modality in MODALITY_ORDER
        for metric in ("HR", "C")
    ]
    specs.append(
        FigurePartSpec(
            key=_SEARCH_KEY,
            group="extended_data_figure_1",
            width_mm=SEARCH_CANVAS_MM[0],
            height_mm=SEARCH_CANVAS_MM[1],
            title="NHANES III monotone candidate search",
            sources=(f"extended_data_figure_1/{_SEARCH_KEY}.csv",),
            value_grid="y",
        )
    )
    return MappingProxyType({spec.key: spec for spec in specs})


EXTENDED_DATA_2_PART_SPECS = extended_data_2_part_specs()


def _dose_targets(
    methods: Mapping[str, MethodSpec],
) -> Mapping[str, tuple[MethodSpec, str, Literal["HR", "C"]]]:
    eligible = _dose_eligible_methods(methods)
    return MappingProxyType(
        {
            f"edf2_{method.key}_{modality}_dose_{metric.lower()}": (method, modality, metric)
            for method in eligible.values()
            for modality in MODALITY_ORDER
            for metric in ("HR", "C")
        }
    )


def _display_dose(values, method: MethodSpec) -> np.ndarray:
    numeric = np.asarray(values, dtype=float)
    return age_blend_display(numeric) if method.dose_method == "age_blend" else numeric


def _finite_limits(values: np.ndarray, metric: DoseMetric) -> tuple[float, float]:
    """Return limits containing every finite value without changing coordinates."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise ValueError(f"dose part has no finite {metric} values")
    if metric == "HR":
        if np.any(finite <= 0.0):
            raise ValueError("finite HR dose values must be positive")
        logged = np.log10(finite)
        margin = max(0.06 * max(float(np.ptp(logged)), 0.5), 0.08)
        low_log = max(float(logged.min()) - margin, np.log10(np.nextafter(0.0, 1.0)))
        high_log = min(float(logged.max()) + margin, np.log10(np.finfo(float).max))
        with np.errstate(over="ignore", under="ignore"):
            lower, upper = float(10.0**low_log), float(10.0**high_log)
        lower = lower if 0.0 < lower < finite.min() else float(finite.min())
        upper = upper if np.isfinite(upper) and upper > finite.max() else float(finite.max())
        return lower, upper
    span = max(float(np.ptp(finite)), 0.02)
    margin = max(0.06 * span, 0.006)
    # Signed R2_D lies in [-1, 1] and C lies in [0, 1].
    floor = -1.0 if metric == "R2D" else 0.0
    return max(floor, float(finite.min()) - margin), min(1.0, float(finite.max()) + margin)


def _set_log_ticks(ax, axis_min: float, axis_max: float) -> tuple[float, float]:
    """Label a positive log axis with evenly stepped decades, or plain values within a decade.

    Decades come from the shared nice-step rule, so HR = 1 is a tick whenever it is in view.
    One notation labels the whole axis. It uses plain numerals from 0.001 to 100,000 and
    mathtext powers once a decade leaves that window. A powers axis takes at most four
    steps. If its view reaches more than half a step below 1 with no tick there, the view
    is extended to the next step down, placed 1.8 mm above the bottom of the plot area, so
    that both sides of HR = 1 are labelled. A view holding fewer than two decades gets
    plain 1-2-5 values instead. Call it once the axes are placed.

    Returns:
        The view limits, which only a powers axis may have extended downwards.
    """
    low_log, high_log = float(np.log10(axis_min)), float(np.log10(axis_max))
    exponents = decade_ticks(low_log, high_log)
    if exponents.size >= 2:
        formatter = decade_tick_formatter()
        formatter.set_locs(np.power(10.0, exponents))
        if formatter.powers:
            exponents = decade_ticks(low_log, high_log, max_intervals=_POWER_MAX_INTERVALS)
            step = float(np.diff(exponents).min()) if exponents.size >= 2 else 1.0
            if exponents.min() >= 0.0 and low_log < -step / 2.0:
                exponents = np.concatenate(([-step], exponents))
                fig = ax.get_figure(root=True)
                height_mm = ax.get_position().height * fig.get_figheight() * 25.4
                share = _POWER_LOWER_PAD_MM / height_mm
                low_log = -step - share / (1.0 - share) * (high_log + step)
                with np.errstate(under="ignore"):
                    axis_min = max(float(10.0**low_log), float(np.nextafter(0.0, 1.0)))
        with np.errstate(over="ignore", under="ignore"):
            ticks = np.power(10.0, exponents)
        ticks = ticks[np.isfinite(ticks) & (ticks > 0.0)]
        formatter = decade_tick_formatter()
        formatter.set_locs(ticks)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(formatter)
        # Powers have superscripts, which need the script-floor parent size.
        ax.tick_params(axis="y", labelsize=tick_label_size(formatter.powers))
    else:
        ticks = np.asarray(
            MaxNLocator(nbins=5, steps=[1, 2, 5, 10]).tick_values(axis_min, axis_max), dtype=float
        )
        ticks = ticks[(ticks > 0.0) & (ticks >= axis_min) & (ticks <= axis_max)]
        set_plain_linear_ticks(ax.yaxis, ticks)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_PT)
    ax.yaxis.set_minor_locator(NullLocator())
    return axis_min, axis_max


def _linear_ticks(axis_min: float, axis_max: float) -> np.ndarray:
    """Return round 1-2-5 ticks inside the view, at least three where the locator allows.

    Ticks outside the view are dropped, because each still owns a visible label artist
    placed off the canvas, which the export audit rejects. The locator counts intervals out
    to ticks beyond the view, so the loop tries finer grids until at least three ticks fall
    inside it.
    """
    for bins in (5, 7, 9):
        located = MaxNLocator(nbins=bins, steps=[1, 2, 5, 10]).tick_values(axis_min, axis_max)
        ticks = np.asarray(located, dtype=float)
        ticks = ticks[(ticks >= axis_min - _SAME_TICK) & (ticks <= axis_max + _SAME_TICK)]
        if ticks.size >= 3:
            break
    return ticks


def _set_dose_axis(ax, method: MethodSpec, dose_values: np.ndarray) -> None:
    """Draw the dose axis with its shared label and its one shared tick set.

    Call it once the axes are placed. A tick label closer than 0.8 mm to the label on its
    left is blanked while its tick stays, which keeps the crowded age-blend ``0`` and
    ``0.5`` apart.
    """
    span = max(float(np.ptp(dose_values)), 0.05)
    low = float(dose_values.min()) - 0.035 * span
    high = float(dose_values.max()) + 0.035 * span
    ax.set_xlim(low, high)
    ticks = AGE_BLEND_DOSE_TICKS if method.dose_method == "age_blend" else MONOTONE_DOSE_TICKS
    positions = _display_dose([dose for dose, _label in ticks], method)
    shown = [
        (position, label)
        for position, (_dose, label) in zip(positions, ticks, strict=True)
        if low <= position <= high
    ]
    labels = [label for _position, label in shown]
    ax.set_xticks([position for position, _label in shown], labels)
    ax.set_xlabel(
        AGE_BLEND_AXIS_LABEL if method.dose_method == "age_blend" else MONOTONE_DOSE_AXIS_LABEL
    )
    fig = ax.get_figure(root=True)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    extents = [text.get_window_extent(renderer) for text in ax.get_xticklabels()]
    minimum_gap = _DOSE_LABEL_GAP_MM / 25.4 * fig.dpi
    kept = 0
    for index in range(1, len(extents)):
        if extents[index].x0 - extents[kept].x1 < minimum_gap:
            labels[index] = ""
        else:
            kept = index
    if "" in labels:
        ax.set_xticks([position for position, _label in shown], labels)


def _draw_header(ax, title: str, slot_text: str | None) -> None:
    """Draw the header: the bold panel title, then the grey rho line above the plot area.

    The title is the shared bold panel title in the top-left corner of the canvas. The
    rho line sits just above the plot area, right-aligned with it.
    """
    quantitative_title(ax, title, True)
    fig = ax.get_figure(root=True)
    height = float(fig.get_size_inches()[1]) * 25.4
    if slot_text is not None:
        ax.text(
            ax.get_position().x1,
            1 - 4.4 / height,
            slot_text,
            ha="right",
            va="top",
            fontsize=TICK_LABEL_PT,
            color=SECONDARY_TEXT_COLOR,
            transform=fig.transFigure,
            gid="dose:spearman",
        )


def _spearman_slot(doses: np.ndarray, medians: np.ndarray):
    """Return the Spearman statistic and its slot text, or None when the median is constant.

    The slot shows rho alone, and the legend defines it as Spearman's and gives its
    descriptive P. Leaving out "Spearman's" keeps the grey second header line short on the
    30.75 mm plot area. A constant median leaves the slot empty, because the legend states
    why rho is undefined (a strictly increasing recoding cannot change rank statistics).
    Fewer than two finite medians give the text "rho undefined" and no statistic.
    """
    finite = np.isfinite(medians)
    finite_doses, finite_medians = doses[finite], medians[finite]
    if len(finite_medians) < 2:
        return None, r"$\rho$ undefined"
    if np.unique(finite_medians).size < 2:
        return None, None
    result = spearmanr(finite_doses, finite_medians)
    statistic = (float(result.statistic), float(result.pvalue))
    return statistic, rf"$\rho = {statistic[0]:.2f}$"


def _require_r2d_contract(detail: pd.DataFrame, summary: pd.DataFrame, method: MethodSpec) -> float:
    """Return the panel's median null floor after checking what the panel will assert."""
    floors = summary["null_floor_median"].to_numpy(float)
    if not len(floors) or not np.isfinite(floors).all() or np.unique(floors).size != 1:
        raise ValueError("signed R2_D dose panel requires one finite median null floor")
    if not 0.0 < floors[0] <= 1.0:
        raise ValueError("signed R2_D median null floor must lie in (0, 1]")
    if method.dose_method == "log1p":
        # Iterated log1p preserves ranks, so R2_D (a rank statistic) cannot change with
        # dose. The figure legend says so, and a changing trajectory or median would
        # contradict it.
        medians = summary["R2D_median"].to_numpy(float)
        per_frame = detail.groupby(["dataset", "clock"])["signed_R2_D"].nunique()
        if np.unique(medians[np.isfinite(medians)]).size > 1 or per_frame.gt(1).any():
            raise ValueError("monotone signed R2_D must be constant by construction")
    return float(floors[0])


def _draw_null_floor(ax, floor: float) -> None:
    """Shade the band where |signed R2_D| is below the median null floor, with no edge or text."""
    band = ax.axhspan(-floor, floor, facecolor=NULL_BAND_COLOR, linewidth=0.0, zorder=0)
    band.set_gid("dose:null_floor")
    ax._hrgaming_null_floor = floor


def _draw_thin_null_floor_rule(ax, floor: float) -> bool:
    """Draw a band thinner than 0.5 pt (a large cohort) as the null reference rule at zero.

    Call it once the view is final. A taller band stays a plain fill, so its edges do not
    double the value-grid lines beside them.

    Returns:
        Whether the rule was drawn.
    """
    low, high = (ax.transData.transform((0.0, edge))[1] for edge in (-floor, floor))
    if (high - low) * 72.0 / ax.get_figure(root=True).dpi >= _NULL_FLOOR_RULE_PT:
        return False
    ax.axhline(0.0, **ZERO_REFERENCE_STYLE, zorder=1, gid="dose:null_floor_rule")
    return True


def _spaced_marker_indices(ax, doses: np.ndarray) -> list[int]:
    """Return dose indices whose markers sit at least 1.6 mm apart, both ends always kept.

    Walking up the sorted doses, the function keeps a marker once it lies far enough from
    the last kept one. It always keeps the highest dose, which replaces the previous kept
    marker when the two would crowd. Call it once the axes are placed and the dose limits
    are final.
    """
    fig = ax.get_figure(root=True)
    low, high = ax.get_xlim()
    width_mm = ax.get_position().width * fig.get_figwidth() * 25.4
    positions = (np.asarray(doses, dtype=float) - low) / (high - low) * width_mm
    kept = [0]
    for index in range(1, len(positions)):
        if positions[index] - positions[kept[-1]] >= _MARKER_SPACING_MM:
            kept.append(index)
    last = len(positions) - 1
    if kept[-1] != last:
        if len(kept) > 1 and positions[last] - positions[kept[-1]] < _MARKER_SPACING_MM:
            kept.pop()
        kept.append(last)
    return kept


def draw_complete_dose(
    ax,
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    method: MethodSpec,
    modality: str,
    metric: DoseMetric,
    grid: ValueGridAxis,
) -> None:
    """Draw every clock trajectory and the exact estimable-fit summary.

    ``metric="R2D"`` draws signed R2_D (Extended Data 3) on a linear axis and shades the
    band where ``|signed R2_D|`` is below the panel's median null floor. For a monotone
    recoding it also requires the rank invariance that the figure legend asserts
    ("constant by construction"). The header has the bold title (state and modality) in
    the top-left corner and, when the median varies with dose, Spearman's rho in grey,
    right-aligned above the plot area. The figure legend gives the P value of rho and
    explains why rho is undefined for a constant median.

    The caller places the axes first (Extended Data 2 and 3 share
    :data:`DOSE_PLOT_AREA_MM`), because marker thinning, the dose-label guard, the thin
    null-floor rule and the value grid are measured on the placed plot area. ``grid`` is
    the part's :attr:`FigurePartSpec.value_grid` declaration, drawn once the view is final.
    """
    if modality not in MODALITY_ORDER or metric not in _DOSE_METRICS:
        raise ValueError("unknown modality or dose metric")
    if set(detail["method"]) != {method.key} or set(detail["modality"]) != {modality}:
        raise ValueError("dose detail must match the requested method and modality")
    if set(summary["method"]) != {method.key} or set(summary["modality"]) != {modality}:
        raise ValueError("dose summary must match the requested method and modality")

    value_column = _DETAIL_COLUMNS[metric]
    summary_fields = [f"{metric}_q25", f"{metric}_median", f"{metric}_q75"]
    plotted_values = np.concatenate(
        [detail[value_column].to_numpy(float), summary[summary_fields].to_numpy(float).ravel()]
    )
    null_floor = 0.0
    references: tuple[float, ...] = ()
    if metric == "R2D":
        null_floor = _require_r2d_contract(detail, summary, method)
        # The axis always shows zero and the whole null-floor band around it.
        lower, upper = _finite_limits(
            np.concatenate([plotted_values, (-null_floor, 0.0, null_floor)]), metric
        )
    else:
        lower, upper = _finite_limits(plotted_values, metric)
    if metric == "HR":
        ax.set_yscale("log")
        lower, upper = _set_log_ticks(ax, lower, upper)
        if lower <= 1.0 <= upper:
            ax.axhline(1.0, **ZERO_REFERENCE_STYLE, zorder=0.6, gid="dose:hr_one")
            references = (1.0,)
    else:
        set_plain_linear_ticks(ax.yaxis, _linear_ticks(lower, upper))
    ax.set_ylim(lower, upper)

    colour = method.color
    smallest = np.nextafter(0.0, 1.0)
    largest = np.finfo(float).max
    for (dataset, clock), rows in detail.groupby(["dataset", "clock"], sort=False):
        rows = rows.sort_values("dose", kind="mergesort")
        values = rows[value_column].to_numpy(float)
        # A constant score is an estimable R2_D of exactly zero, so only a failed fit
        # leaves a gap in a signed R2_D trajectory.
        failed = (
            rows["fit_status"].eq("not_estimable")
            if metric == "R2D"
            else rows["fit_status"].ne("ok")
        )
        values[failed.to_numpy()] = np.nan
        # Frames keep the pale attack tint, because grey frames would merge with the value grid.
        line = ax.plot(
            _display_dose(rows["dose"], method),
            values,
            color=colour,
            lw=_FRAME_LINEWIDTH,
            alpha=0.25,
            zorder=1,
            gid=f"dose:cohort:{dataset}:{clock}",
            clip_on=not (metric == "HR" and np.any((values == smallest) | (values == largest))),
        )[0]
        line.set_solid_capstyle("round")

    rows = summary.sort_values("dose", kind="mergesort")
    doses = _display_dose(rows["dose"], method)
    median_values = rows[f"{metric}_median"].to_numpy(float)
    ribbon = ax.fill_between(
        doses,
        rows[f"{metric}_q25"].to_numpy(float),
        rows[f"{metric}_q75"].to_numpy(float),
        color=colour,
        alpha=0.16,
        linewidth=0.0,
        zorder=2,
    )
    ribbon.set_gid("dose:iqr")
    # A thin white edge separates the median markers where the low doses crowd together.
    median_line = ax.plot(
        doses,
        median_values,
        color=colour,
        lw=_MEDIAN_LINEWIDTH,
        ls=MODALITY_LINESTYLES[modality],
        marker=MODALITY_MARKERS[modality],
        markersize=_MEDIAN_MARKERSIZE,
        markerfacecolor=colour,
        markeredgecolor="white",
        markeredgewidth=_MEDIAN_MARKER_EDGE,
        zorder=3,
        gid="dose:summary",
        clip_on=not (
            metric == "HR" and np.any((median_values == smallest) | (median_values == largest))
        ),
    )[0]

    statistic, slot_text = _spearman_slot(rows["dose"].to_numpy(float), median_values)
    ax._hrgaming_spearman = statistic
    _draw_header(ax, f"{SCORE_STATE_LABELS[method.key]}: {MODALITY_LABELS[modality]}", slot_text)

    _set_dose_axis(ax, method, _display_dose(detail["dose"], method))
    median_line.set_markevery(_spaced_marker_indices(ax, doses))
    ax.set_ylabel(_Y_LABELS[metric])
    pin_ylabel_mm(ax.get_figure(root=True), ax, Y_LABEL_X_MM)
    if metric == "R2D":
        # Signed R²_D has scripts, which need the script-floor parent size.
        ax.yaxis.label.set_fontsize(MATH_SCRIPT_PARENT_PT)
        _draw_null_floor(ax, null_floor)
        if _draw_thin_null_floor_rule(ax, null_floor):
            references = (0.0,)
        value_grid(ax, grid, skip=references)
        ax._hrgaming_nonestimable_count = int(detail["fit_status"].eq("not_estimable").sum())
        ax._hrgaming_summary_counts = tuple(
            rows[["n_frames", "n_not_estimable"]].itertuples(index=False, name=None)
        )
        ax._hrgaming_endpoint_headroom_counts = (0, 0)
        return
    value_grid(ax, grid, skip=references)
    ax._hrgaming_nonestimable_count = int(detail["fit_status"].ne("ok").sum())
    ax._hrgaming_summary_counts = tuple(
        rows[["n_total", "n_estimable", "n_nonestimable"]].itertuples(index=False, name=None)
    )
    successful_hr = detail.loc[detail["fit_status"].eq("ok"), "HR"].to_numpy(float)
    ax._hrgaming_endpoint_headroom_counts = (
        int(np.count_nonzero(successful_hr == smallest)),
        int(np.count_nonzero(successful_hr == largest)),
    )


_CANDIDATE_FAMILIES = (
    ("log1p", "log1p_x", MONOTONE_DOSE_AXIS_LABEL.replace("of ", "of\n", 1)),
    ("power_root", "power_root_", r"Power, $p$"),
    ("logistic", "logistic_x", "Iterations of\nlogistic, $k$"),
)
"""Multi-parameter recoding families: ``(key, candidate prefix, bracket label)``.

The log1p label is the shared dose-axis label broken after "of". Two short lines keep each
family label clear of the rotated Original and Rank-normal tick labels beside it.
"""
_FAMILY_LABEL_FONTSIZE = TICK_LABEL_PT
_SINGLE_CANDIDATE_LABELS = MappingProxyType(
    {"identity": SCORE_STATE_LABELS["original"], "rank_gauss": "Rank-normal"}
)
"""Single-column candidates, named by their own tick label."""
_DIVIDER_COLOR = "#CCCCCC"
"""Colour of the family dividers, a step darker than the value grid."""
_BRACKET_COLOR = "#555555"
_BRACKET_GAP_PT = 3.0
"""Gap between the lowest tick label and the bracket rule, in points."""
_BRACKET_LABEL_GAP_PT = 1.5
"""Gap between a bracket rule and its family label, in points."""


def _candidate_family(candidate: str) -> str:
    """Return a candidate's recoding family, or the candidate itself when it stands alone."""
    if candidate in _SINGLE_CANDIDATE_LABELS:
        return candidate
    for family, prefix, _label in _CANDIDATE_FAMILIES:
        if candidate.startswith(prefix):
            return family
    raise ValueError(f"unknown monotone candidate: {candidate!r}")


def _candidate_tick_label(candidate: str) -> str:
    """Name the Original score and Rank-normal; write every other recoding by its parameter."""
    if candidate in _SINGLE_CANDIDATE_LABELS:
        return _SINGLE_CANDIDATE_LABELS[candidate]
    for _family, prefix, _label in _CANDIDATE_FAMILIES:
        if candidate.startswith(prefix):
            return candidate.removeprefix(prefix)
    raise ValueError(f"unknown monotone candidate: {candidate!r}")


def _family_runs(candidates) -> list[tuple[str, int, int]]:
    """Return contiguous ``(family, first column, last column)`` runs in display order."""
    runs: list[tuple[str, int, int]] = []
    for index, candidate in enumerate(candidates):
        family = _candidate_family(candidate)
        if runs and runs[-1][0] == family:
            runs[-1] = (family, runs[-1][1], index)
        else:
            runs.append((family, index, index))
    return runs


def _draw_family_brackets(ax, runs: list[tuple[str, int, int]]) -> None:
    """Bracket each multi-parameter family just below its parameter ticks and name it.

    All brackets share one row, under the deepest parameter tick label, so each family
    name sits next to its numbers. The longer single-column tick labels (Original,
    Rank-normal) reach below that row, beside the brackets rather than under them.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    axes_bottom = ax.get_window_extent(renderer).y0
    labels = {family: label for family, _prefix, label in _CANDIDATE_FAMILIES}
    ticks = ax.get_xticklabels()
    bracketed = [
        ticks[index]
        for family, first, last in runs
        if family in labels
        for index in range(first, last + 1)
    ]
    lowest = min(
        (label.get_window_extent(renderer).y0 for label in bracketed if label.get_text()),
        default=axes_bottom,
    )
    depth_pt = (axes_bottom - lowest) * 72.0 / fig.dpi + _BRACKET_GAP_PT
    rule = ax.get_xaxis_transform() + ScaledTranslation(0.0, -depth_pt / 72.0, fig.dpi_scale_trans)
    text = ax.get_xaxis_transform() + ScaledTranslation(
        0.0, -(depth_pt + _BRACKET_LABEL_GAP_PT) / 72.0, fig.dpi_scale_trans
    )
    for family, first, last in runs:
        if family not in labels:
            continue
        ax.plot(
            (first - 0.35, last + 0.35),
            (0.0, 0.0),
            transform=rule,
            color=_BRACKET_COLOR,
            lw=0.5,
            solid_capstyle="butt",
            clip_on=False,
            gid=f"candidate:family_bracket:{family}",
        )
        ax.text(
            (first + last) / 2.0,
            0.0,
            labels[family],
            transform=text,
            ha="center",
            va="top",
            linespacing=1.4,
            fontsize=_FAMILY_LABEL_FONTSIZE,
            color="black",
            gid=f"candidate:family_label:{family}",
        )


def draw_monotone_candidate_search(
    ax, grid: pd.DataFrame, sweeps: SweepsConfig, *, value_grid_axis: ValueGridAxis
) -> None:
    """Draw all monotone candidates categorically, with failed estimates left absent.

    The Original score is drawn in its state colour with a dashed reference at its HR, so
    each recoding reads as inflation or deflation relative to it. A bracket below the
    parameter ticks names each recoding family, and Original and Rank-normal stand alone.
    The caller places the axes first. ``value_grid_axis`` is the part's grid declaration.
    """
    rows = (
        grid.loc[grid["method"].eq("monotone")]
        .set_index("candidate")
        .loc[list(sweeps.monotone_variants)]
        .reset_index()
    )
    candidates = tuple(rows["candidate"])
    x = np.arange(len(rows), dtype=float)
    hr = rows["HR"].to_numpy(float)
    ok = rows["fit_status"].eq("ok").to_numpy(bool)
    finite = hr[ok]
    if not len(finite):
        raise ValueError("monotone candidate search has no finite HR estimates")
    lower, upper = _finite_limits(finite, "HR")
    ax.set_yscale("log")
    lower, upper = _set_log_ticks(ax, lower, upper)
    ax.set_ylim(lower, upper)

    original = np.asarray([candidate == "identity" for candidate in candidates]) & ok
    recoded = ok & ~original
    marker = MODALITY_MARKERS[rows["modality"].iat[0]]
    estimates = ax.scatter(
        x[recoded],
        hr[recoded],
        marker=marker,
        s=16.0,
        facecolor=SCORE_STATE_COLORS["monotone"],
        edgecolor=SCORE_STATE_COLORS["monotone"],
        linewidth=0.0,
        zorder=3,
        gid="candidate:estimates",
    )
    artists = [estimates]
    if original.any():
        artists.append(
            ax.scatter(
                x[original],
                hr[original],
                marker=marker,
                s=16.0,
                facecolor=SCORE_STATE_COLORS["original"],
                edgecolor=SCORE_STATE_COLORS["original"],
                linewidth=0.0,
                zorder=3,
                gid="candidate:original",
            )
        )
        ax.axhline(
            float(hr[original][0]),
            color=SCORE_STATE_COLORS["original"],
            ls="--",
            lw=0.5,
            zorder=1,
            gid="candidate:original_reference",
        )
    runs = _family_runs(candidates)
    for _family, first, _last in runs[1:]:
        ax.axvline(
            first - 0.5,
            color=_DIVIDER_COLOR,
            lw=0.5,
            zorder=0.6,  # Above the faint value grid and below every mark.
            gid="candidate:family_divider",
        )
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_xticks(x, tuple(_candidate_tick_label(value) for value in candidates))
    ax.tick_params(axis="x", rotation=90, pad=2.0)
    ax.set_ylabel(HR_SHORT_AXIS_LABEL)
    pin_ylabel_mm(ax.get_figure(root=True), ax, Y_LABEL_X_MM)
    quantitative_title(
        ax, f"{dataset_label(rows['dataset'].iat[0])} {clock_label(rows['clock'].iat[0])}", True
    )
    _draw_family_brackets(ax, runs)
    references = tuple(float(value) for value in hr[original][:1])
    value_grid(ax, value_grid_axis, skip=references)
    ax._hrgaming_nonestimable_count = int(np.count_nonzero(~ok))
    ax._hrgaming_candidate_artists = tuple(artists)


def _preflight(
    key: str,
    *,
    dose_detail: pd.DataFrame | None,
    dose_summary: pd.DataFrame | None,
    candidate_grid: pd.DataFrame | None,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
    methods: Mapping[str, MethodSpec],
    atomic: bool = False,
):
    specs = {**EXTENDED_DATA_1_PART_SPECS, **extended_data_2_part_specs(methods)}
    targets = _dose_targets(methods)
    try:
        spec = specs[key]
    except KeyError as error:
        raise ValueError(f"unknown Extended Data 2 part: {key!r}") from error
    if key in targets:
        if candidate_grid is not None:
            raise ValueError(f"part {key!r} does not declare candidate_grid")
        if dose_detail is None:
            raise ValueError(f"part {key!r} requires dose_detail")
        if dose_summary is None:
            raise ValueError(f"part {key!r} requires dose_summary")
        detail, summary = (
            (dose_detail.copy(), dose_summary.copy())
            if atomic
            else validate_extended_data_2_dose_sources(
                dose_detail, dose_summary, quartiles, sweeps, methods=methods
            )
        )
        method, modality, metric = targets[key]
        return (
            spec,
            "dose",
            (
                detail.loc[
                    detail["method"].eq(method.key) & detail["modality"].eq(modality)
                ].copy(),
                summary.loc[
                    summary["method"].eq(method.key) & summary["modality"].eq(modality)
                ].copy(),
                method,
                modality,
                metric,
            ),
        )
    for name, value in (("dose_detail", dose_detail), ("dose_summary", dose_summary)):
        if value is not None:
            raise ValueError(f"part {key!r} does not declare {name}")
    if candidate_grid is None:
        raise ValueError(f"part {key!r} requires candidate_grid")
    return spec, "search", validate_candidate_grid_source(candidate_grid, sweeps)


def build_extended_data_2_part(
    key: str,
    *,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
    dose_detail: pd.DataFrame | None = None,
    dose_summary: pd.DataFrame | None = None,
    candidate_grid: pd.DataFrame | None = None,
    methods: Mapping[str, MethodSpec] = METHODS,
    atomic: bool = False,
):
    """Validate declared inputs and build one unexported Extended Data 2 asset."""
    eligible = _dose_eligible_methods(methods)
    spec, family, payload = _preflight(
        key,
        dose_detail=dose_detail,
        dose_summary=dose_summary,
        candidate_grid=candidate_grid,
        quartiles=quartiles,
        sweeps=sweeps,
        methods=eligible,
        atomic=atomic,
    )
    fig, ax = new_part_figure(spec)
    try:
        if family == "dose":
            detail, summary, method, modality, metric = payload
            place_axes_mm(fig, ax, **DOSE_PLOT_AREA_MM)
            draw_complete_dose(
                ax,
                detail,
                summary,
                method=method,
                modality=modality,
                metric=metric,
                grid=spec.value_grid,
            )
            source = spec.sources[0]
            source_counts = {source: len(detail) + len(summary)}
            source_fields = {
                source: (
                    "record_kind",
                    *DOSE_DETAIL_COLUMNS,
                    *(
                        column
                        for column in DOSE_SUMMARY_COLUMNS
                        if column not in DOSE_DETAIL_COLUMNS
                    ),
                )
            }
            fig._hrgaming_method = method.key
            fig._hrgaming_modality = modality
            fig._hrgaming_metric = metric
            fig._hrgaming_nonestimable_count = ax._hrgaming_nonestimable_count
            fig._hrgaming_summary_counts = ax._hrgaming_summary_counts
            fig._hrgaming_endpoint_headroom_counts = ax._hrgaming_endpoint_headroom_counts
            fig._hrgaming_displayed_source_counts = dict(source_counts)
            frame_inventory = detail[["dataset", "clock"]].drop_duplicates()
            fig._hrgaming_summary_unit = "dataset_clock_frame"
            fig._hrgaming_frame_count = len(frame_inventory)
            fig._hrgaming_biological_cohort_count = biological_cohort_count(
                frame_inventory["dataset"]
            )
            fig._hrgaming_total_biological_cohort_count = declared_biological_cohort_count()
            fig._hrgaming_cohort_modality_arm_count = sum(
                len(arms) for arms in declared_dataset_modalities().values()
            )
            fig._hrgaming_dependence_groups = declared_dependence_groups()
            fig._hrgaming_independent_replications = False
        else:
            grid = payload
            place_axes_mm(fig, ax, **SEARCH_PLOT_AREA_MM)
            draw_monotone_candidate_search(ax, grid, sweeps, value_grid_axis=spec.value_grid)
            source = spec.sources[0]
            source_counts = {source: len(grid)}
            source_fields = {source: CANDIDATE_GRID_COLUMNS}
            fig._hrgaming_candidate_order = tuple(sweeps.monotone_variants)
            fig._hrgaming_displayed_candidate_count = len(sweeps.monotone_variants)
            fig._hrgaming_consumed_source_counts = {source: len(grid)}
            fig._hrgaming_displayed_source_counts = {source: len(sweeps.monotone_variants)}
            fig._hrgaming_nonestimable_count = ax._hrgaming_nonestimable_count
        return finalize_part(
            fig,
            spec,
            source_counts=source_counts,
            source_fields=source_fields,
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "DOSE_CANVAS_MM",
    "DOSE_PLOT_AREA_MM",
    "EXTENDED_DATA_2_PART_SPECS",
    "SEARCH_CANVAS_MM",
    "SEARCH_PLOT_AREA_MM",
    "Y_LABEL_X_MM",
    "build_extended_data_2_part",
    "draw_complete_dose",
    "draw_monotone_candidate_search",
    "extended_data_2_part_specs",
]

EXTENDED_DATA_1_PART_SPECS = {_SEARCH_KEY: EXTENDED_DATA_2_PART_SPECS[_SEARCH_KEY]}
EXTENDED_DATA_2_PART_SPECS = {
    k: v for k, v in EXTENDED_DATA_2_PART_SPECS.items() if k != _SEARCH_KEY
}
