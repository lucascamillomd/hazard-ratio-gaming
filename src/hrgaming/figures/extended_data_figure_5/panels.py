"""Draw the known-HR simulation panels from the shared figure source table.

Panels in each sweep share axis limits. A value outside the display range raises an
error before export.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from matplotlib.transforms import blended_transform_factory

from hrgaming.figures.common.axis_contract import (
    HR_SHORT_AXIS_LABEL,
    plain_tick_formatter,
    tick_label_size,
)
from hrgaming.figures.common.encodings import (
    ESTIMATOR_COLORS,
    ESTIMATOR_FILLED,
    ESTIMATOR_LABELS,
    ESTIMATOR_MARKERS,
    ZERO_REFERENCE_STYLE,
    hr_ratio_axis_label,
    value_grid,
)
from hrgaming.figures.common.formatting import quantitative_title
from hrgaming.figures.common.layout import pin_ylabel_mm, place_axes_mm
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT
from hrgaming.figures.extended_data_figure_5.data import (
    ED5_SELECTIONS,
    KNOWN_HR_COLUMNS,
    select_known_hr_rows,
    validate_known_hr_source,
)

_GROUP = "extended_data_figure_5"
_TITLES = (
    ("edf5_known_hr_original_recovery", "Original score: estimated versus true HR"),
    ("edf5_known_hr_monotone_ratio", "Monotone hack: ln HR ratio"),
    ("edf5_known_hr_age_blend_ratio", "Age-blend hack: ln HR ratio"),
    ("edf5_known_hr_size_bias", "Sample size: Original-score bias"),
    ("edf5_known_hr_size_monotone_ratio", "Sample size: Monotone ln HR ratio"),
)
_SHORT_TITLES = MappingProxyType(
    {
        "edf5_known_hr_original_recovery": "Original score",
        "edf5_known_hr_monotone_ratio": "Monotone hack",
        "edf5_known_hr_age_blend_ratio": "Age-blend hack",
        "edf5_known_hr_size_bias": "Original score",
        "edf5_known_hr_size_monotone_ratio": "Monotone hack",
    }
)
"""Drawn panel titles, naming each panel's score state in the legend's lead-in words."""
_ESTIMATORS = ("standard", "robust")
_Y_LABEL_MM = 4.0
"""Centre line of every y label, in millimetres from the canvas's left edge."""
_VALUE_GRID = "y"
_EFFECT_XLIM = (0.92, 3.25)
_SIZE_XLIM = (82.0, 3700.0)
_MONOTONE_YLIM = (-1.0, 11.0)
_MONOTONE_YTICKS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
_BIAS_YLIM = (-0.03, 0.06)
_BIAS_YTICKS = (-0.02, 0.0, 0.02, 0.04)
_BIAS_DECIMALS = 2
_MARKER_PT = 3.6
_RECOVERY_YTICKS = (0.8, 1.0, 1.5, 2.0, 3.0, 4.0)
_ANALYTIC_COLOR = "black"
_HR_DODGE = 0.03
_N_DODGE = 0.045
_TRUE_HR_LABEL = f"True {HR_SHORT_AXIS_LABEL}"
_N_LABEL = "Sample size, $n$"
_BIAS_LABEL = "Mean ln(estimated HR/\nreference HR)"
_PANEL_FACTS = MappingProxyType({"effect": ("family", "n"), "size": ("family", "true_hr")})
"""Design fields that every row of a sweep must share, because the legend states them once."""


def extended_data_5_part_specs() -> Mapping[str, FigurePartSpec]:
    """Return the known-HR panel specifications in publication order."""
    return MappingProxyType(
        {
            key: FigurePartSpec(
                key=key,
                group=_GROUP,
                width_mm=61.0,
                height_mm=39.0,
                title=title,
                sources=(f"{_GROUP}/{key}.csv",),
                value_grid=_VALUE_GRID,
            )
            for key, title in _TITLES
        }
    )


EXTENDED_DATA_5_PART_SPECS = extended_data_5_part_specs()


def _plain_ticks(axis: Any, *, decimals: int | None = None) -> None:
    """Write an axis's ticks as plain numerals: separators, true minus, a bare 0."""
    axis.set_major_formatter(plain_tick_formatter(decimals=decimals))


def _ratio_label(state: str) -> str:
    """Return the ln fold-change label; the panel title names the hack."""
    return hr_ratio_axis_label(state, log=True)


def _single(rows: pd.DataFrame, column: str, *, role: str) -> Any:
    """Return a column's one value across a panel's rows, failing if the rows disagree."""
    values = rows[column].drop_duplicates()
    if len(values) != 1:
        raise ValueError(f"{role} rows must share one {column}, found {sorted(values.tolist())}")
    return values.iloc[0]


def _replicates(rows: pd.DataFrame, *, role: str = "ED5 panel") -> int:
    return int(_single(rows, "n_replicates", role=role))


def _require_panel_facts(rows: pd.DataFrame, key: str) -> None:
    """Require one replicate count and the sweep's fixed design across the panel's rows."""
    sweep = ED5_SELECTIONS[key][0]
    role = f"ED5 {sweep} panel"
    _replicates(rows, role=role)
    for column in _PANEL_FACTS[sweep]:
        _single(rows, column, role=role)


def _true_hr_ticks(rows: pd.DataFrame) -> tuple[float, ...]:
    values = tuple(float(value) for value in sorted(rows["true_hr"].unique()))
    # The 61 mm panels keep every estimate, but at 7 pt the 1.25 label crowds 1.0 and 1.5,
    # so it is dropped when both are present.
    return tuple(value for value in values if value != 1.25 or not {1.0, 1.5}.issubset(values))


def _marker_style(estimator: str) -> dict[str, Any]:
    color = ESTIMATOR_COLORS[estimator]
    return {
        "color": color,
        "marker": ESTIMATOR_MARKERS[estimator],
        "markeredgecolor": color,
        "markerfacecolor": color if ESTIMATOR_FILLED[estimator] else "white",
        "markeredgewidth": 0.7,
        "markersize": _MARKER_PT,
    }


def _series(rows: pd.DataFrame, estimator: str, x: str, columns: tuple[str, ...]) -> pd.DataFrame:
    """Return one estimator's finite rows for the plotted columns, sorted by the x axis."""
    selected = rows.loc[rows["estimator"].eq(estimator)].sort_values(x, kind="mergesort")
    finite = np.isfinite(selected.loc[:, list(columns)].to_numpy(float)).all(axis=1)
    return selected.loc[finite]


def _dodge(estimator: str, step: float) -> float:
    return float(np.exp(-step if estimator == "standard" else step))


def _draw_estimator(
    ax: Axes,
    rows: pd.DataFrame,
    estimator: str,
    *,
    x: str,
    center: str,
    low: Callable[[pd.DataFrame], np.ndarray],
    high: Callable[[pd.DataFrame], np.ndarray],
    step: float,
    join: bool,
) -> pd.DataFrame:
    """Draw one estimator's dodged centres and interval bars, sorted by x.

    ``join`` draws a thin line through the centres. Only sample-size sweeps use it,
    because there the trend over n is the content.
    """
    series = _series(rows, estimator, x, (x, center))
    positions = series[x].to_numpy(float) * _dodge(estimator, step)
    lows, highs = low(series), high(series)
    bars = ax.vlines(
        positions, lows, highs, color=ESTIMATOR_COLORS[estimator], linewidth=0.8, zorder=2
    )
    bars.set_gid(f"interval:{estimator}")
    (line,) = ax.plot(
        positions,
        series[center].to_numpy(float),
        linestyle="-" if join else "none",
        linewidth=0.6,
        zorder=3,
        **_marker_style(estimator),
    )
    line.set_gid(f"center:{estimator}")
    return series


def _end_label(ax: Axes, estimator: str, y: float) -> None:
    """Label a series in black in the right margin, beside its final mark."""
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    label = ax.text(
        1.02,
        y,
        ESTIMATOR_LABELS[estimator],
        transform=transform,
        ha="left",
        va="center",
        fontsize=TICK_LABEL_PT,
        color="black",
        clip_on=False,
    )
    label.set_gid(f"label:{estimator}")


def _separate_end_labels(ax: Axes, *, height_mm: float) -> None:
    """Move right-margin series labels apart so that no two overlap vertically.

    Each label starts at its series' final data value. When two labels are closer than
    their combined half-heights, the upper one moves up. All labels then shift together so
    that their mean position is unchanged.
    """
    gids = {f"label:{estimator}" for estimator in _ESTIMATORS}
    labels = [text for text in ax.texts if text.get_gid() in gids]
    if not labels:
        return
    ax.autoscale_view()
    to_axes = ax.transAxes.inverted()
    x_anchor = float(ax.get_xlim()[0])
    line_axes = TICK_LABEL_PT * 1.25 / 72.0 * 25.4 / (ax.get_position().height * height_mm)
    labels.sort(
        key=lambda text: float(
            to_axes.transform(ax.transData.transform((x_anchor, text.get_position()[1])))[1]
        )
    )
    positions = [
        float(to_axes.transform(ax.transData.transform((x_anchor, text.get_position()[1])))[1])
        for text in labels
    ]
    original_mean = float(np.mean(positions))
    for index in range(1, len(labels)):
        lines = sum(text.get_text().count("\n") + 1 for text in labels[index - 1 : index + 1])
        gap = lines / 2.0 * line_axes + 0.01
        positions[index] = max(positions[index], positions[index - 1] + gap)
    shift = float(np.mean(positions)) - original_mean
    for y, text in zip(positions, labels, strict=True):
        text.set_transform(ax.transAxes)
        text.set_position((1.02, y - shift))


def _zero_line(ax: Axes) -> None:
    ax.axhline(0.0, **ZERO_REFERENCE_STYLE, zorder=1).set_gid("reference:zero")


def _log_axis(ax: Axes, ticks: tuple[float, ...], *, axis: str = "x") -> None:
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target.set_major_locator(FixedLocator(ticks))
    _plain_ticks(target)
    target.set_minor_locator(NullLocator())


def _drawn_coordinates(ax: Axes, axis: str) -> np.ndarray:
    """Return every finite coordinate the axes draws in data space along one axis."""
    column = 0 if axis == "x" else 1
    values: list[np.ndarray] = []
    for artist in ax.get_children():
        if artist.get_transform() != ax.transData:
            continue
        if isinstance(artist, Line2D):
            data = artist.get_xdata() if axis == "x" else artist.get_ydata()
            values.append(np.asarray(data, dtype=float).ravel())
        elif isinstance(artist, LineCollection):
            values.extend(
                np.asarray(segment, dtype=float)[:, column] for segment in artist.get_segments()
            )
    drawn = np.concatenate(values) if values else np.empty(0)
    return drawn[np.isfinite(drawn)]


def _fixed_limits(
    ax: Axes, axis: str, limits: tuple[float, float], *, ticks: tuple[float, ...] | None = None
) -> None:
    """Apply shared display limits after proving that no finite drawn value lies outside.

    Raises:
        ValueError: If a finite plotted centre or interval end lies outside ``limits``.
    """
    low, high = limits
    drawn = _drawn_coordinates(ax, axis)
    outside = drawn[(drawn < low) | (drawn > high)]
    if outside.size:
        raise ValueError(
            f"finite plotted values {sorted(outside.tolist())} lie outside the fixed ED5 "
            f"{axis}-limits {limits}; widen the shared limits rather than clip"
        )
    if axis == "x":
        ax.set_xlim(limits)
    else:
        ax.set_ylim(limits)
    if ticks is not None:
        (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)


def _quantile_bounds(
    low: str, high: str
) -> tuple[Callable[[pd.DataFrame], np.ndarray], Callable[[pd.DataFrame], np.ndarray]]:
    return (lambda series: series[low].to_numpy(float), lambda series: series[high].to_numpy(float))


def _mcse_bound(sign: float) -> Callable[[pd.DataFrame], np.ndarray]:
    """Return the mean ln bias plus ``sign`` times 1.96 combined Monte Carlo SE."""
    return lambda series: (
        series["mean_log_bias"].to_numpy(float)
        + sign * 1.96 * series["mean_log_bias_mc_se"].to_numpy(float)
    )


def _draw_original_recovery(ax: Axes, rows: pd.DataFrame) -> None:
    low, high = _quantile_bounds("hr_q025", "hr_q975")
    for estimator in _ESTIMATORS:
        series = _draw_estimator(
            ax,
            rows,
            estimator,
            x="true_hr",
            center="median_hr",
            low=low,
            high=high,
            step=_HR_DODGE,
            join=False,
        )
        truth = _series(rows, estimator, "true_hr", ("true_hr", "truth_hr"))
        (line,) = ax.plot(
            truth["true_hr"].to_numpy(float),
            truth["truth_hr"].to_numpy(float),
            linestyle="--",
            linewidth=0.7,
            color=ESTIMATOR_COLORS[estimator],
            zorder=1,
        )
        line.set_gid(f"truth:{estimator}")
        _end_label(ax, estimator, float(series["truth_hr"].iloc[-1]))
    _log_axis(ax, _true_hr_ticks(rows))
    _fixed_limits(ax, "x", _EFFECT_XLIM)
    _log_axis(ax, _RECOVERY_YTICKS, axis="y")
    ax.set_xlabel(_TRUE_HR_LABEL)
    ax.set_ylabel(f"Estimated {HR_SHORT_AXIS_LABEL}")


def _draw_ratio_panel(ax: Axes, rows: pd.DataFrame, *, state: str) -> None:
    low, high = _quantile_bounds("paired_log_ratio_q025", "paired_log_ratio_q975")
    _zero_line(ax)
    finals = {}
    for estimator in _ESTIMATORS:
        finals[estimator] = _draw_estimator(
            ax,
            rows,
            estimator,
            x="true_hr",
            center="median_paired_log_ratio",
            low=low,
            high=high,
            step=_HR_DODGE,
            join=False,
        )
    if state == "age_blend":
        analytic = _series(rows, "standard", "true_hr", ("true_hr", "analytic_log_ratio"))
        true_hr = analytic["true_hr"].to_numpy(float)
        values = analytic["analytic_log_ratio"].to_numpy(float)
        (line,) = ax.plot(true_hr, values, color=_ANALYTIC_COLOR, linewidth=0.7, zorder=4)
        line.set_gid("reference:analytic_log_ratio")
    for estimator, series in finals.items():
        _end_label(ax, estimator, float(series["median_paired_log_ratio"].iloc[-1]))
    _log_axis(ax, _true_hr_ticks(rows))
    _fixed_limits(ax, "x", _EFFECT_XLIM)
    if state == "monotone":
        _fixed_limits(ax, "y", _MONOTONE_YLIM, ticks=_MONOTONE_YTICKS)
    else:
        # The age-blend ratios span about -27 to 141, so this axis keeps its own scale.
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    _plain_ticks(ax.yaxis)
    ax.set_xlabel(_TRUE_HR_LABEL)
    ax.set_ylabel(_ratio_label(state))


def _draw_size_bias(ax: Axes, rows: pd.DataFrame) -> None:
    _zero_line(ax)
    for estimator in _ESTIMATORS:
        series = _draw_estimator(
            ax,
            rows,
            estimator,
            x="n",
            center="mean_log_bias",
            low=_mcse_bound(-1.0),
            high=_mcse_bound(1.0),
            step=_N_DODGE,
            join=True,
        )
        _end_label(ax, estimator, float(series["mean_log_bias"].iloc[-1]))
    _log_axis(ax, tuple(float(n) for n in sorted(rows["n"].unique())))
    _fixed_limits(ax, "x", _SIZE_XLIM)
    _fixed_limits(ax, "y", _BIAS_YLIM, ticks=_BIAS_YTICKS)
    _plain_ticks(ax.yaxis, decimals=_BIAS_DECIMALS)
    ax.set_xlabel(_N_LABEL)
    ax.set_ylabel(_BIAS_LABEL)


def _draw_size_monotone(ax: Axes, rows: pd.DataFrame) -> None:
    low, high = _quantile_bounds("paired_log_ratio_q025", "paired_log_ratio_q975")
    _zero_line(ax)
    for estimator in _ESTIMATORS:
        series = _draw_estimator(
            ax,
            rows,
            estimator,
            x="n",
            center="median_paired_log_ratio",
            low=low,
            high=high,
            step=_N_DODGE,
            join=True,
        )
        _end_label(ax, estimator, float(series["median_paired_log_ratio"].iloc[-1]))
    _log_axis(ax, tuple(float(n) for n in sorted(rows["n"].unique())))
    _fixed_limits(ax, "x", _SIZE_XLIM)
    _fixed_limits(ax, "y", _MONOTONE_YLIM, ticks=_MONOTONE_YTICKS)
    _plain_ticks(ax.yaxis)
    ax.set_xlabel(_N_LABEL)
    ax.set_ylabel(_ratio_label("monotone"))


_DRAWERS: Mapping[str, Callable[[Axes, pd.DataFrame], None]] = MappingProxyType(
    {
        "edf5_known_hr_original_recovery": _draw_original_recovery,
        "edf5_known_hr_monotone_ratio": lambda ax, rows: _draw_ratio_panel(
            ax, rows, state="monotone"
        ),
        "edf5_known_hr_age_blend_ratio": lambda ax, rows: _draw_ratio_panel(
            ax, rows, state="age_blend"
        ),
        "edf5_known_hr_size_bias": _draw_size_bias,
        "edf5_known_hr_size_monotone_ratio": _draw_size_monotone,
    }
)


def _finish_axes(fig: Figure, ax: Axes, spec: FigurePartSpec) -> None:
    """Apply the type tiers, pin the y label and draw the value grid on final limits."""
    _separate_end_labels(ax, height_mm=spec.height_mm)
    ax.tick_params(axis="both", labelsize=tick_label_size(False))
    ax.xaxis.label.set_fontsize(TEXT_PT)
    ax.yaxis.label.set_fontsize(TEXT_PT)
    pin_ylabel_mm(fig, ax, _Y_LABEL_MM)
    zeros = tuple(
        float(np.asarray(line.get_ydata(), dtype=float)[0])
        for line in ax.get_lines()
        if str(line.get_gid()).startswith("reference:zero")
    )
    value_grid(ax, spec.value_grid, skip=zeros)


def build_extended_data_5_part(
    key: str, *, known_hr: pd.DataFrame, atomic: bool = False, show_title: bool = True
):
    """Render one known-HR asset from its slice (atomic) or from the shared source.

    Args:
        key: Declared ED5 asset key.
        known_hr: The asset's validated atomic rows when ``atomic``; otherwise the
            complete shared source, which is validated and sliced here.
        atomic: Whether ``known_hr`` is the already-validated atomic slice. Production
            always renders atomically; only the atomic loader binds the panel's cells to
            the configured design, so the non-atomic path checks the shared source only.
        show_title: Whether to draw the short title; an assembled page may hide a
            repeated one.

    Returns:
        The finalized panel figure.

    Raises:
        ValueError: If the key is undeclared, the rows disagree on a design fact the
            legend states once, or a drawn value lies outside a fixed display limit.
    """
    if key not in EXTENDED_DATA_5_PART_SPECS:
        raise ValueError(f"unknown ED5 asset: {key!r}")
    spec = EXTENDED_DATA_5_PART_SPECS[key]
    rows = (
        known_hr.copy() if atomic else select_known_hr_rows(validate_known_hr_source(known_hr), key)
    )
    _require_panel_facts(rows, key)
    fig, ax = new_part_figure(spec)
    try:
        place_axes_mm(fig, ax, left=13.0, bottom=8.5, width=spec.width_mm - 26.5, height=24.5)
        _DRAWERS[key](ax, rows)
        quantitative_title(ax, _SHORT_TITLES[key], show_title)
        _finish_axes(fig, ax, spec)
        audit_fig: Any = fig
        audit_fig._hrgaming_exploratory = True
        audit_fig._hrgaming_summary_unit = "simulation_cell"
        audit_fig._hrgaming_replicates_per_cell = _replicates(rows)
        audit_fig._hrgaming_cell_ids = tuple(dict.fromkeys(rows["cell_id"]))
        return finalize_part(
            fig,
            spec,
            source_counts={spec.sources[0]: len(rows)},
            source_fields={spec.sources[0]: KNOWN_HR_COLUMNS},
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "EXTENDED_DATA_5_PART_SPECS",
    "build_extended_data_5_part",
    "extended_data_5_part_specs",
]
