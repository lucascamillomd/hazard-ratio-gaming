"""Standalone atomic publication panels for Main Figure 1."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.transforms import ScaledTranslation

from hrgaming.configuration import FixedAttacksConfig, QuartilesConfig, SweepsConfig
from hrgaming.figures.common.diagram import (
    DARK_NEUTRAL,
    GRID_COLOR,
    INK,
    MID_NEUTRAL,
    PALE_EDGE,
    PALE_FILL,
    RULE_COLOR,
    STROKE_PT,
    SUBTLE_INK,
    add_axes_mm,
    add_canvas_mm,
    arrow,
    box,
    figure_note,
    figure_size_mm,
    hide_axis,
    panel_heading,
    power_label,
    swatch,
    tint,
    trim_spines,
)
from hrgaming.figures.common.encodings import SCORE_STATE_COLORS
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.registry import METHODS, MethodSpec
from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT
from hrgaming.figures.main_figure_1.data import (
    AGE_BLEND_RESIDUAL_WEIGHTS,
    CONTEXT_CLOCK_COLUMNS,
    CONTEXT_LITERATURE_COLUMNS,
    RESIDUAL_DENSITY_COLUMNS,
    WORKED_COLUMNS,
    validate_age_blend_residual_source,
    validate_context_literature,
    validate_worked_source,
)
from hrgaming.figures.main_figure_1.leaderboard import (
    AUTHOR_ENTRIES_COLUMNS,
    draw_challenge_leaderboard,
    read_leaderboard_rows,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


NUMERICAL_SOLVE_DEPARTURE_WEIGHT = 0.85
"""Age-blend weight from which direct Cox fits and the analytic HR disagree (diagnostics)."""

_TOP_HEIGHT_MM = 51.0
_LANE_HEIGHT_MM = 54.0
_SCHEMATIC_WIDTH_MM = 50.0
_SCATTER_WIDTH_MM = 43.0
_REAL_WIDTH_MM = 49.5
_DOSE_WIDTH_MM = 40.5

_ORIGINAL = SCORE_STATE_COLORS["original"]
_MONOTONE = SCORE_STATE_COLORS["monotone"]
_AGE_BLEND = SCORE_STATE_COLORS["age_blend"]

_ILLUSTRATIVE_AGE_CORRELATION = 0.5
_ILLUSTRATIVE_BLEND_WEIGHT = 0.5
_SYNTHETIC_AGE = np.array(
    [38, 40, 42, 45, 47, 49, 51, 53, 55, 57, 60, 62, 64, 66, 68, 71, 73, 75, 78, 80],
    dtype=float,
)
_SYNTHETIC_DEVIATION = 1.25 * np.array(
    [-5, 4, -2, 7, -6, 2, 6, -3, 8, -5, 3, -1, 7, -4, 5, -2, 4, -5, 3, -4],
    dtype=float,
)

_MF1_SPECS: tuple[FigurePartSpec, ...] = (
    FigurePartSpec(
        key="mf1_challenge_leaderboard",
        group="main_figure_1",
        width_mm=77.0,
        height_mm=_TOP_HEIGHT_MM,
        title="Challenge leaderboard",
        sources=(),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_hr_context",
        group="main_figure_1",
        width_mm=106.0,
        height_mm=_TOP_HEIGHT_MM,
        title="Hazard ratios in context",
        sources=("main_figure_1/mf1_hr_context.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_monotone_schematic",
        group="main_figure_1",
        width_mm=_SCHEMATIC_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Monotone hack",
        sources=(),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_monotone_before_after_schematic",
        group="main_figure_1",
        width_mm=_SCATTER_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Synthetic monotone hack example",
        sources=(),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_nhanes_monotone_spacing",
        group="main_figure_1",
        width_mm=_REAL_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Score spacing in NHANES III PhenoAge",
        sources=("main_figure_1/mf1_nhanes_monotone_spacing.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_nhanes_monotone_hr_dose",
        group="main_figure_1",
        width_mm=_DOSE_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Monotone hack dose sweep, NHANES III PhenoAge",
        sources=("main_figure_1/mf1_nhanes_monotone_hr_dose.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_age_blend_schematic",
        group="main_figure_1",
        width_mm=_SCHEMATIC_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Age-blend hack",
        sources=(),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_age_blend_before_after_schematic",
        group="main_figure_1",
        width_mm=_SCATTER_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Synthetic age-blend hack example",
        sources=(),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_nhanes_age_blend_residual",
        group="main_figure_1",
        width_mm=_REAL_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Age-orthogonal component in NHANES III PhenoAge",
        sources=("main_figure_1/mf1_nhanes_age_blend_residual.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf1_nhanes_age_blend_hr_dose",
        group="main_figure_1",
        width_mm=_DOSE_WIDTH_MM,
        height_mm=_LANE_HEIGHT_MM,
        title="Age-blend hack dose sweep, NHANES III PhenoAge",
        sources=("main_figure_1/mf1_nhanes_age_blend_hr_dose.csv",),
        value_grid="none",
    ),
)


def main_figure_1_part_specs(
    methods: Mapping[str, MethodSpec] = METHODS,
) -> Mapping[str, FigurePartSpec]:
    """Return the ten atomic Main Figure 1 specifications in layout order."""
    del methods
    return MappingProxyType({spec.key: spec for spec in _MF1_SPECS})


MAIN_FIGURE_1_PART_SPECS = main_figure_1_part_specs()


def _plain_hr(value: float) -> str:
    """Format an HR with two decimals below 10, one below 100 and none above."""
    if value < 10:
        return f"{value:.2f}"
    if value < 100:
        return f"{value:.1f}"
    return f"{value:,.0f}"


def _range_text(values: np.ndarray) -> str:
    numeric = np.asarray(values, dtype=float)
    return f"{_plain_hr(float(numeric.min()))}\N{EN DASH}{_plain_hr(float(numeric.max()))}"


def _format_scientific_hr(log10_hr: float) -> str:
    exponent = int(np.floor(log10_hr))
    mantissa = 10.0 ** (log10_hr - exponent)
    if mantissa >= 9.95:
        mantissa /= 10.0
        exponent += 1
    return rf"${mantissa:.1f}\times10^{{{exponent}}}$"


def _draw_hr_context(
    fig: Figure,
    base_ax: Axes,
    *,
    clocks: pd.DataFrame,
    intervals: pd.DataFrame,
    leaderboard_entries: pd.DataFrame,
    literature: pd.DataFrame,
) -> None:
    """Draw Main Figure 1b, the reference, Challenge leaderboard and NHANES III PhenoAge HRs."""
    base_ax.remove()
    left_x, left_w, right_x, right_w = 41.0, 34.0, 77.5, 8.5
    top, bottom = 4.0, 42.8
    lines = {
        "reference": 5.8,
        "clocks": 9.3,
        "smoking": 12.8,
        "challenge": 18.6,
        "julian": 22.1,
        "lucas": 25.6,
        "phenoage": 29.6,
        "original": 33.1,
        "monotone": 36.6,
        "age_blend": 40.1,
    }
    left = add_axes_mm(fig, left_x, top, left_w, bottom - top)
    right = add_axes_mm(fig, right_x, top, right_w, bottom - top)
    left.set_xlim(np.log10(0.3), np.log10(2000.0))
    right.set_xlim(40.0, 48.0)
    for axis in (left, right):
        axis.set_ylim(bottom, top)
        hide_axis(axis, "y")
    left.axvline(0.0, color=RULE_COLOR, lw=0.5, ls=(0, (3, 2)), zorder=1)
    left.set_xticks([0, 1, 2, 3], [power_label(e) for e in range(4)])
    left.set_xticks(np.log10([0.5, 2, 5, 20, 50, 200, 500]), minor=True)
    right.set_xticks([44], [power_label(44)])
    right.set_xticks([40, 41, 42, 43, 45, 46, 47, 48], minor=True)
    for axis in (left, right):
        axis.tick_params(axis="x", labelsize=TEXT_PT)
        trim_spines(axis, y=False)
    left.spines["bottom"].set_bounds(*left.get_xlim())
    right.spines["bottom"].set_bounds(40.0, 48.0)
    for axis, position in ((left, 1.0), (right, 0.0)):
        axis.plot(
            [position],
            [0],
            transform=axis.transAxes,
            marker=(2, 0, -25),
            ms=4.5,
            mew=0.5,
            color="black",
            clip_on=False,
            zorder=6,
        )
    figure_note(
        fig,
        left_x + (left_w + right_w + 2.5) / 2.0,
        bottom + 5.2,
        "Hazard ratio (log scale)",
        ha="center",
    )

    clock_hrs = clocks["original_HR"].to_numpy(dtype=float)
    left.plot(
        np.log10(clock_hrs),
        np.full_like(clock_hrs, lines["clocks"]),
        "o",
        ms=2.4,
        mfc=_ORIGINAL,
        mec="none",
        alpha=0.45,
        zorder=3,
    )
    clock_median = float(np.median(clock_hrs))
    left.plot(
        [np.log10(clock_median)] * 2,
        [lines["clocks"] - 1.2, lines["clocks"] + 1.2],
        color="black",
        lw=0.9,
        zorder=4,
        solid_capstyle="butt",
    )

    indexed = intervals.set_index("score_state")
    for state, color, axis in (
        ("original", _ORIGINAL, left),
        ("monotone", _MONOTONE, left),
        ("age_blend", _AGE_BLEND, right),
    ):
        row = indexed.loc[state]
        axis.plot(
            np.log10([float(row["CI_low"]), float(row["CI_high"])]),
            [lines[state]] * 2,
            color=color,
            lw=0.9,
            zorder=3,
            solid_capstyle="butt",
        )
        axis.plot(
            [np.log10(float(row["HR"]))],
            [lines[state]],
            "o",
            ms=3.6,
            mfc=color,
            mec=color,
            zorder=4,
        )

    lit_row = literature.iloc[0]
    lit_hr = float(lit_row["hr"])
    left.plot(
        [np.log10(lit_hr)], [lines["smoking"]], "o", ms=3.6, mfc="black", mec="black", zorder=4
    )

    scored_entries = leaderboard_entries.dropna(subset=["hr"])
    author_series: dict[str, tuple[str, np.ndarray]] = {}
    for key, author in (("julian", "J.R."), ("lucas", "L.P.D.L.C.")):
        vals = scored_entries.loc[scored_entries["author"].eq(author), "hr"].to_numpy(dtype=float)
        author_series[key] = (author, vals)
        left.plot(
            np.log10(vals),
            np.full(vals.size, lines[key]),
            "o",
            ms=2.6,
            mfc="#444444",
            mec="none",
            alpha=0.5,
            zorder=4,
        )
        left.plot(
            [np.log10(float(np.median(vals)))] * 2,
            [lines[key] - 1.2, lines[key] + 1.2],
            color="black",
            lw=0.9,
            zorder=5,
            solid_capstyle="butt",
        )

    orig_hr = float(indexed.loc["original", "HR"])
    mono_hr = float(indexed.loc["monotone", "HR"])
    blend_hr = float(indexed.loc["age_blend", "HR"])
    rows_text = {
        "reference": ("Reference", None),
        "clocks": (f"Aging clocks, {len(clock_hrs)} settings", _range_text(clock_hrs)),
        "smoking": (str(lit_row["reference_label"]), _plain_hr(lit_hr)),
        "challenge": ("Challenge leaderboard", None),
        "julian": (
            f"{author_series['julian'][0]}, {author_series['julian'][1].size} scored entries",
            _range_text(author_series["julian"][1]),
        ),
        "lucas": (
            f"{author_series['lucas'][0]}, {author_series['lucas'][1].size} scored entries",
            _range_text(author_series["lucas"][1]),
        ),
        "phenoage": ("PhenoAge, NHANES III", None),
        "original": ("Original", f"{orig_hr:.2f}"),
        "monotone": ("Monotone hack, $k$ = 50", f"{mono_hr:.1f}"),
        "age_blend": (
            "Age-blend hack, $w$ = 0.99",
            _format_scientific_hr(float(np.log10(blend_hr))),
        ),
    }
    for key, (row_label, value) in rows_text.items():
        is_heading = value is None
        figure_note(
            fig,
            3.0 if is_heading else 5.2,
            lines[key],
            row_label,
            va="center",
            fontweight="bold" if is_heading else "normal",
        )
        if value is not None:
            figure_note(fig, 88.0, lines[key], value, va="center")
    figure_note(
        fig,
        5.2,
        lines["smoking"] + 2.35,
        str(lit_row["citation"]),
        va="center",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )
    figure_note(
        fig,
        88.0,
        2.6,
        "HR per SD",
        va="center",
        color=SUBTLE_INK,
        fontsize=TICK_LABEL_PT,
    )


def _draw_outcome_rows(
    ax: Axes, top: float, rows: tuple[tuple[str, str, bool], ...], color: str
) -> None:
    """Draw two cause-to-result rows, each a phrase, a short arrow and a result chip."""
    for index, (cause, result, tinted) in enumerate(rows):
        y = top + index * 4.7
        ax.text(1.0, y, cause, ha="left", va="center", fontsize=TEXT_PT, color=INK)
        arrow(ax, (21.2, y), (24.6, y), color=INK)
        box(
            ax,
            25.6,
            y - 1.95,
            21.0,
            3.9,
            face=tint(color, 0.16) if tinted else PALE_FILL,
            edge=color if tinted else PALE_EDGE,
            radius=0.8,
        )
        ax.text(
            36.1, y + 0.05, result, ha="center", va="center", fontsize=TEXT_PT, color=INK, zorder=3
        )


def _draw_monotone_schematic(fig: Figure, base_ax: Axes) -> None:
    """Draw Main Figure 1c, six evenly spaced scores before and after one log(1 + x) transform."""
    base_ax.remove()
    panel_heading(fig, "Monotone hack")
    ax = add_canvas_mm(fig, 0.6, 5.0, 47.6, 46.0)
    score = np.arange(1.0, 7.0)
    hacked = np.log1p(score - score.min() + 1e-9)
    states = (
        ((score - score.mean()) / score.std(), 9.4, _ORIGINAL, "white"),
        ((hacked - hacked.mean()) / hacked.std(), 26.2, _MONOTONE, tint(_MONOTONE, 0.18)),
    )

    def x_of(z: object) -> np.ndarray:
        return 26.6 + 12.2 * np.asarray(z, dtype=float)

    radius = 1.3
    for z, y, color, face in states:
        box(ax, 0.0, y - 2.8, 47.0, 5.6, face=PALE_FILL, edge="none", radius=1.0, zorder=0.5)
        stops = np.concatenate(([float(x_of(-2.1)) - radius], x_of(z), [float(x_of(1.5)) + radius]))
        for start, stop in zip(stops[:-1] + radius, stops[1:] - radius, strict=True):
            if stop > start:
                ax.plot([start, stop], [y, y], color=DARK_NEUTRAL, lw=STROKE_PT, zorder=1)
        for rank, x in enumerate(x_of(z), start=1):
            ax.add_patch(Circle((float(x), y), radius, fc=face, ec=color, lw=0.7, zorder=3))
            ax.text(
                float(x),
                y + 0.05,
                str(rank),
                ha="center",
                va="center",
                fontsize=TICK_LABEL_PT,
                zorder=4,
            )
    for x0, x1 in zip(x_of(states[0][0]), x_of(states[1][0]), strict=True):
        ax.plot(
            [float(x0), float(x1)],
            [states[0][1] + radius, states[1][1] - radius],
            color=MID_NEUTRAL,
            lw=0.5,
            zorder=2,
        )
    ax.text(1.0, 4.2, "Original score", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    ax.text(
        1.0,
        31.4,
        r"After one round of $\log(1+x)$",
        ha="left",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    _draw_outcome_rows(
        ax,
        37.2,
        (
            ("Order kept", "C-index unchanged", False),
            ("Spacing changed", "\N{UPWARDS ARROW} HR per SD", True),
        ),
        _MONOTONE,
    )


def _draw_age_blend_schematic(fig: Figure, base_ax: Axes) -> None:
    """Draw Main Figure 1g, the standardized blends as unit vectors for a score-age r of 0.5."""
    base_ax.remove()
    panel_heading(fig, "Age-blend hack")
    ax = add_canvas_mm(fig, 0.6, 5.0, 48.6, 46.0)
    ax.text(
        1.0, 2.6, r"$x_w=(1-w)\,z_s+w\,z_a$", ha="left", va="center", fontsize=TEXT_PT, color=INK
    )
    origin, length, corr = np.array([6.0, 30.2]), 23.6, _ILLUSTRATIVE_AGE_CORRELATION
    angles = np.linspace(0.0, np.deg2rad(66.0), 60)
    ax.plot(
        origin[0] + length * np.cos(angles),
        origin[1] - length * np.sin(angles),
        color=MID_NEUTRAL,
        lw=0.45,
        zorder=1,
    )
    arrow(
        ax,
        (float(origin[0]), float(origin[1])),
        (float(origin[0] + 31.0), float(origin[1])),
        color=SUBTLE_INK,
        linewidth=0.8,
        linestyle=(0, (3, 2)),
    )
    ax.text(
        origin[0] + 31.8,
        origin[1],
        "Age, $z_a$",
        ha="left",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    tips: dict[float, np.ndarray] = {}
    for weight, strength in ((0.0, None), (0.5, 0.45), (0.9, 0.75), (0.99, 1.0)):
        along = (1.0 - weight) * corr + weight
        across = (1.0 - weight) * np.sqrt(1.0 - corr**2)
        angle = np.arctan2(across, along)
        tip = origin + length * np.array([np.cos(angle), -np.sin(angle)])
        tips[weight] = tip
        color = _ORIGINAL if strength is None else tint(_AGE_BLEND, strength)
        arrow(
            ax,
            (float(origin[0]), float(origin[1])),
            (float(tip[0]), float(tip[1])),
            color=color,
            linewidth=1.0,
        )
        if across > 0.05:
            ax.plot(
                [tip[0], tip[0]],
                [tip[1] + 0.5, origin[1]],
                color=color,
                lw=0.6,
                ls=(0, (1, 1.4)),
                zorder=2,
            )
            ax.plot(
                [tip[0] - 0.9, tip[0] - 0.9, tip[0]],
                [origin[1], origin[1] - 0.9, origin[1] - 0.9],
                color=color,
                lw=0.4,
                zorder=2,
            )
    ax.add_patch(
        Circle((float(origin[0]), float(origin[1])), 0.6, fc=DARK_NEUTRAL, ec="none", zorder=5)
    )
    first = tips[0.0]
    ax.text(
        11.5,
        first[1] - 2.3,
        "Score, $z_s$ ($w$ = 0)",
        ha="center",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    ax.text(
        first[0] + 5.2,
        first[1] - 2.6,
        "Part not explained by age",
        ha="left",
        va="center",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )
    ax.plot(
        [first[0] + 4.8, first[0] + 0.5],
        [first[1] - 2.0, first[1] + 4.2],
        color=SUBTLE_INK,
        lw=0.4,
        zorder=2,
    )
    ax.text(
        tips[0.5][0] + 1.3,
        tips[0.5][1] - 0.4,
        "$w$ = 0.5",
        ha="left",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    ax.text(
        tips[0.9][0] + 1.3,
        tips[0.9][1] - 1.2,
        "0.9",
        ha="left",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    ax.text(
        tips[0.99][0],
        origin[1] + 2.3,
        "0.99",
        ha="center",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    middle = np.deg2rad(18.0)
    ax.text(
        origin[0] + (length + 1.0) * np.cos(middle),
        origin[1] - (length + 1.0) * np.sin(middle),
        "1 SD",
        ha="left",
        va="center",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )
    _draw_outcome_rows(
        ax,
        37.2,
        (
            ("Model fit kept", "$P$ unchanged", False),
            ("Age-free part shrinks", "\N{UPWARDS ARROW} HR per SD", True),
        ),
        _AGE_BLEND,
    )


def _draw_synthetic_scatter(fig: Figure, base_ax: Axes, *, lane: str) -> None:
    """Draw Main Figure 1d or 1h, 20 fixed synthetic participants before and after the hack."""
    base_ax.remove()
    color = _MONOTONE if lane == "monotone" else _AGE_BLEND
    key = add_canvas_mm(fig, 5.0, 0.9, 37.5, 3.6)
    name = "Monotone" if lane == "monotone" else "Age blend"
    for x, marker_color, text in ((1.2, _ORIGINAL, "Original"), (15.5, color, name)):
        swatch(key, x, 1.55, marker_color, size=3.2)
        key.text(x + 1.7, 1.6, text, ha="left", va="center", fontsize=TEXT_PT, color=INK)

    ax = add_axes_mm(fig, 9.5, 7.0, 30.5, 32.0)
    age = _SYNTHETIC_AGE
    original = age + _SYNTHETIC_DEVIATION
    if lane == "monotone":
        warped = np.log1p(original - original.min() + 1.0)
        warped = (warped - warped.mean()) / warped.std() * original.std() + original.mean()
        hacked = 0.25 * original + 0.75 * warped
    else:
        hacked = (1.0 - _ILLUSTRATIVE_BLEND_WEIGHT) * original + _ILLUSTRATIVE_BLEND_WEIGHT * age
    ax.plot([35.0, 83.0], [35.0, 83.0], color=RULE_COLOR, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.vlines(age, original, hacked, color=MID_NEUTRAL, lw=0.6, zorder=2)
    ax.plot(age, original, "o", ms=3.2, mfc=_ORIGINAL, mec="white", mew=0.3, zorder=3)
    ax.plot(age, hacked, "o", ms=3.2, mfc=color, mec="white", mew=0.3, zorder=4)
    if not (float(hacked.min()) > 15.0 and float(max(hacked.max(), original.max())) < 88.0):
        raise ValueError("synthetic scatter point escaped fixed panel limits")
    ax.set_xlim(35.0, 83.0)
    ax.set_ylim(15.0, 88.0)
    ax.set_xticks([40, 60, 80])
    ax.set_yticks([20, 40, 60, 80])
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Score")
    detail = "" if lane == "monotone" else f", $w$ = {_ILLUSTRATIVE_BLEND_WEIGHT:g}"
    ax.text(
        0.99,
        0.03,
        f"{len(age)} synthetic\nparticipants{detail}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
        linespacing=1.3,
    )
    trim_spines(ax)


def _squeeze_monotone_z(value: object) -> np.ndarray:
    """Map z linearly down to -3 SD and compress it to 1.6 units per decade below that."""
    numeric = np.asarray(value, dtype=float)
    far = np.minimum(numeric, -3.0)
    return np.where(numeric >= -3.0, numeric, -3.0 - 1.6 * np.log10(-far / 3.0))


def _draw_monotone_spacing(fig: Figure, base_ax: Axes, *, worked: pd.DataFrame) -> None:
    """Draw Main Figure 1e, the score spacing in NHANES III PhenoAge across 201 quantiles."""
    base_ax.remove()
    n_subjects = int(worked["n"].iloc[0])
    panel_heading(fig, f"PhenoAge, NHANES III, $n$ = {n_subjects:,}")
    ax = add_axes_mm(fig, 3.0, 7.0, 43.0, 32.0)
    rulers = (("original", 1.0, _ORIGINAL), ("monotone", 0.0, _MONOTONE))
    marked = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    names = ("min", "25", "50", "75", "max")
    positions: dict[str, np.ndarray] = {}
    min_monotone_z = 0.0
    for state, y, color in rulers:
        rows = worked.loc[worked["score_state"].eq(state)].sort_values("quantile")
        z_values = rows["standardized_score_quantile"].to_numpy(dtype=float)
        if state == "monotone":
            min_monotone_z = float(z_values.min())
        x = _squeeze_monotone_z(z_values)
        ax.plot(
            [float(x.min()) - 0.25, float(x.max()) + 0.25], [y, y], color=color, lw=0.6, zorder=2
        )
        direction = 1.0 if state == "original" else -1.0
        ax.vlines(x, y, y + direction * 0.085, color=color, lw=0.35, alpha=0.75, zorder=2)
        picked = rows.loc[np.isclose(rows["quantile"].to_numpy()[:, None], marked).any(axis=1)]
        positions[state] = _squeeze_monotone_z(
            picked["standardized_score_quantile"].to_numpy(dtype=float)
        )
        ax.plot(
            positions[state],
            [y] * len(marked),
            "o",
            ms=3.0,
            mfc="white" if state == "original" else color,
            mec=color,
            mew=0.7,
            zorder=4,
            clip_on=False,
        )
    for x0, x1 in zip(positions["original"], positions["monotone"], strict=True):
        ax.plot([float(x0), float(x1)], [1.0, 0.0], color=MID_NEUTRAL, lw=0.5, zorder=1.5)
    for x, name in zip(positions["original"], names, strict=True):
        ax.text(float(x), 1.16, name, ha="center", va="bottom", fontsize=TICK_LABEL_PT, color=INK)
    far_left = float(_squeeze_monotone_z(-150.0))
    ax.text(far_left, 1.0, "Original", ha="left", va="center", fontsize=TEXT_PT, color=INK)
    ax.text(
        far_left,
        1.2,
        "Percentile",
        ha="left",
        va="bottom",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )
    ax.text(3.6, -0.17, "Monotone, $k$ = 50", ha="right", va="top", fontsize=TEXT_PT, color=INK)
    ax.text(
        float(positions["monotone"][0]) - 0.1,
        -0.12,
        f"1 participant\nat \N{MINUS SIGN}{round(abs(min_monotone_z)):d} SD",
        fontsize=TICK_LABEL_PT,
        ha="left",
        va="top",
        linespacing=1.3,
        color=INK,
    )
    ax.set_xlim(far_left - 0.15, 3.75)
    ax.set_ylim(-0.42, 1.44)
    ticks = (-100.0, -10.0, -3.0, 0.0, 3.0)
    ax.set_xticks(
        _squeeze_monotone_z(ticks),
        ["\N{MINUS SIGN}100", "\N{MINUS SIGN}10", "\N{MINUS SIGN}3", "0", "3"],
    )
    ax.set_xlabel("Score (SD from the mean)")
    hide_axis(ax, "y")
    trim_spines(ax, y=False)
    shift = ScaledTranslation(0.0, -2.0 / 72.0, fig.dpi_scale_trans)
    ax.plot(
        [-3.45],
        [0.0],
        transform=ax.get_xaxis_transform() + shift,
        marker=(2, 0, -25),
        ms=5.0,
        mew=0.5,
        color="black",
        clip_on=False,
        zorder=6,
    )


def _draw_age_blend_residual(fig: Figure, base_ax: Axes, *, residual_density: pd.DataFrame) -> None:
    """Draw Main Figure 1i, the age-orthogonal component of x_w in NHANES III PhenoAge."""
    base_ax.remove()
    n_subjects = int(residual_density["n"].iloc[0])
    panel_heading(fig, f"PhenoAge, NHANES III, $n$ = {n_subjects:,}")
    ax = add_axes_mm(fig, 3.0, 7.0, 43.0, 32.0)
    weights = AGE_BLEND_RESIDUAL_WEIGHTS
    for row, weight in enumerate(weights):
        part = residual_density.loc[np.isclose(residual_density["weight"], weight)].sort_values(
            "residual_x"
        )
        r_val = float(part["correlation_with_age"].iloc[0])
        sd_val = float(part["residual_sd"].iloc[0])
        grid = part["residual_x"].to_numpy(dtype=float)
        density = 0.82 * part["normalized_density"].to_numpy(dtype=float)
        base = float(len(weights) - 1 - row)
        color = _ORIGINAL if weight == 0.0 else tint(_AGE_BLEND, 0.4 + 0.6 * row / 3.0)
        ax.plot([-0.95, 0.95], [base, base], color=GRID_COLOR, lw=0.5, zorder=1)
        if sd_val < 0.01:
            ax.plot(
                [0.0, 0.0],
                [base, base + 0.82],
                color=color,
                lw=1.2,
                zorder=4,
                solid_capstyle="butt",
            )
        else:
            ax.fill_between(grid, base, base + density, color=color, alpha=0.22, lw=0, zorder=2)
            ax.plot(grid, base + density, color=color, lw=0.9, zorder=3)
        ax.text(
            -0.93,
            base + 0.42,
            f"$w$ = {weight:g}",
            ha="left",
            va="center",
            fontsize=TEXT_PT,
            color=INK,
        )
        ax.text(
            0.95,
            base + 0.58,
            f"$r$ = {r_val:.3f}" if r_val < 0.9995 else "$r$ > 0.999",
            ha="right",
            va="center",
            fontsize=TICK_LABEL_PT,
            color=INK,
        )
        ax.text(
            0.95,
            base + 0.25,
            f"SD {sd_val:.2f}" if sd_val >= 0.01 else f"SD {sd_val:.3f}",
            ha="right",
            va="center",
            fontsize=TICK_LABEL_PT,
            color=INK,
        )
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.02, float(len(weights)))
    ax.set_xticks(
        [-0.8, -0.4, 0.0, 0.4, 0.8],
        ["\N{MINUS SIGN}0.8", "\N{MINUS SIGN}0.4", "0", "0.4", "0.8"],
    )
    ax.set_xlabel("Part of $x_w$ not explained by age (SD)")
    hide_axis(ax, "y")
    trim_spines(ax, y=False)


def _dose_axes_stack(fig: Figure, base_ax: Axes) -> tuple[Axes, Axes, Axes]:
    base_ax.remove()
    rectangles = ((5.5, 19.0), (27.5, 7.5), (38.0, 7.5))
    axes = tuple(add_axes_mm(fig, 13.5, offset, 23.5, height) for offset, height in rectangles)
    return axes[0], axes[1], axes[2]


def _finish_dose_stack(
    fig: Figure, axes: tuple[Axes, Axes, Axes], xlabel: str, guide: float
) -> None:
    hazard, concordance, p_value = axes
    for ax in axes:
        ax.axvline(guide, color=GRID_COLOR, lw=0.6, zorder=0.5)
    for ax in (hazard, concordance):
        hide_axis(ax, "x")
    concordance.set_ylim(0.834, 0.856)
    concordance.set_yticks([0.84, 0.85])
    p_value.set_ylim(0.0, 250.0)
    p_value.set_yticks([0, 100, 200])
    for ax in axes:
        trim_spines(ax)
    p_value.set_xlabel(xlabel)
    width_mm, _ = figure_size_mm(fig)
    labels = ("HR per SD\n(log scale)", "C-index", "\N{MINUS SIGN}log$_{10}$ $P$")
    for ax, text in zip(axes, labels, strict=True):
        centre = (ax.get_position().y0 + ax.get_position().y1) / 2.0
        fig.text(
            3.4 / width_mm,
            centre,
            text,
            rotation=90,
            ha="center",
            va="center",
            fontsize=TEXT_PT,
            linespacing=1.3,
            color=INK,
        )


_DOSE_LINE_STYLE: dict[str, object] = {
    "lw": 0.9,
    "marker": "o",
    "ms": 2.6,
    "mfc": "white",
    "mew": 0.7,
    "clip_on": False,
    "zorder": 3,
}


def _draw_monotone_dose(
    fig: Figure, base_ax: Axes, *, dose_detail: pd.DataFrame, fixed_k: int = 50
) -> None:
    """Draw Main Figure 1f, the monotone dose stack of HR per SD, C-index and -log10 P."""
    axes = _dose_axes_stack(fig, base_ax)
    ordered = dose_detail.sort_values("dose")
    fixed = ordered["dose"].eq(fixed_k)
    series = (
        np.log10(ordered["HR"].to_numpy(dtype=float)),
        ordered["C"].to_numpy(dtype=float),
        -np.log10(ordered["p"].to_numpy(dtype=float)),
    )
    for ax, values in zip(axes, series, strict=True):
        ax.plot(ordered["dose"], values, color=_MONOTONE, **_DOSE_LINE_STYLE)
        ax.plot(
            ordered.loc[fixed, "dose"],
            values[fixed.to_numpy()],
            "o",
            ms=3.4,
            color=_MONOTONE,
            zorder=4,
            clip_on=False,
        )
        ax.set_xlim(-3.0, 103.0)
        ax.set_xticks([0, 50, 100])
        ax.set_xticks([25, 75], minor=True)
    fixed_hr = float(ordered.loc[fixed, "HR"].iloc[0])
    axes[0].set_ylim(0.0, 3.2)
    axes[0].set_yticks([0, 1, 2, 3], [power_label(e) for e in range(4)])
    axes[0].text(
        float(fixed_k) - 4.0,
        float(np.log10(fixed_hr)) + 0.18,
        f"{fixed_hr:.1f}",
        ha="right",
        va="bottom",
        fontsize=TICK_LABEL_PT,
        color=INK,
    )
    _finish_dose_stack(fig, axes, r"Rounds of $\log(1+x)$, $k$", float(fixed_k))


def _draw_age_blend_dose(
    fig: Figure, base_ax: Axes, *, dose_detail: pd.DataFrame, fixed_weight: float = 0.99
) -> None:
    """Draw Main Figure 1j, the analytic age-blend dose stack of HR per SD, C-index and -log10 P."""
    axes = _dose_axes_stack(fig, base_ax)
    ordered = dose_detail.sort_values("dose")
    x = -np.log10(1.0 - ordered["dose"].to_numpy(dtype=float))
    fixed = np.isclose(ordered["dose"].to_numpy(dtype=float), fixed_weight)
    log10_hr = ordered["analytic_log_HR"].to_numpy(dtype=float) / np.log(10.0)
    series = (
        log10_hr,
        ordered["C"].to_numpy(dtype=float),
        -np.log10(ordered["analytic_p"].to_numpy(dtype=float)),
    )
    for ax, values in zip(axes, series, strict=True):
        ax.plot(x, values, color=_AGE_BLEND, **_DOSE_LINE_STYLE)
        ax.plot(x[fixed], values[fixed], "o", ms=3.4, color=_AGE_BLEND, zorder=4, clip_on=False)
        ax.set_xlim(-0.09, 3.09)
        ax.set_xticks([0.0, 1.0, 2.0, 3.0], ["0", "0.9", "0.99", "0.999"])
        ax.set_xticks([-np.log10(0.5)], minor=True)
    fixed_log10 = float(log10_hr[fixed][0])
    axes[0].set_ylim(-25.0, 470.0)
    axes[0].set_yticks([0.0, 200.0, 400.0], ["1", "$10^{200}$", "$10^{400}$"])
    axes[0].tick_params(axis="y", labelsize=TEXT_PT)
    axes[0].text(
        float(x[fixed][0]) - 0.14,
        fixed_log10 + 28.0,
        _format_scientific_hr(fixed_log10),
        ha="right",
        va="bottom",
        fontsize=TEXT_PT,
        color=INK,
    )
    _finish_dose_stack(fig, axes, "Age-blend weight, $w$", float(-np.log10(1.0 - fixed_weight)))


def build_main_figure_1_part(
    key: str,
    *,
    quartiles: QuartilesConfig | None = None,
    sweeps: SweepsConfig | None = None,
    fixed_attacks: FixedAttacksConfig | None = None,
    worked: pd.DataFrame | None = None,
    dose_detail: pd.DataFrame | None = None,
    residual_density: pd.DataFrame | None = None,
    clocks: pd.DataFrame | None = None,
    intervals: pd.DataFrame | None = None,
    leaderboard_entries: pd.DataFrame | None = None,
    literature: pd.DataFrame | None = None,
    atomic: bool = False,
) -> Figure:
    """Build one finalized, audited standalone Main Figure 1 atomic asset."""
    del quartiles, sweeps, atomic
    if key not in MAIN_FIGURE_1_PART_SPECS:
        raise ValueError(f"unknown Main Figure 1 asset key: {key!r}")
    spec = MAIN_FIGURE_1_PART_SPECS[key]
    fig, ax = new_part_figure(spec)
    source_counts: dict[str, int] = {}
    source_fields: dict[str, tuple[str, ...]] = {}
    try:
        if key == "mf1_challenge_leaderboard":
            rows = read_leaderboard_rows()
            ax.set_position((0.0, 0.0, 1.0, 1.0))
            draw_challenge_leaderboard(ax, rows)
        elif key == "mf1_hr_context":
            if (
                clocks is None
                or intervals is None
                or leaderboard_entries is None
                or literature is None
            ):
                raise ValueError(
                    f"{key} requires clocks, intervals, leaderboard_entries and literature"
                )
            lit = validate_context_literature(literature)
            _draw_hr_context(
                fig,
                ax,
                clocks=clocks,
                intervals=intervals,
                leaderboard_entries=leaderboard_entries,
                literature=lit,
            )
            source = spec.sources[0]
            source_counts[source] = (
                len(clocks) + len(intervals) + len(leaderboard_entries) + len(lit)
            )
            source_fields[source] = tuple(
                dict.fromkeys(
                    (
                        "record_kind",
                        *CONTEXT_CLOCK_COLUMNS,
                        *intervals.columns,
                        *AUTHOR_ENTRIES_COLUMNS,
                        *CONTEXT_LITERATURE_COLUMNS,
                    )
                )
            )
        elif key == "mf1_monotone_schematic":
            _draw_monotone_schematic(fig, ax)
        elif key == "mf1_monotone_before_after_schematic":
            _draw_synthetic_scatter(fig, ax, lane="monotone")
        elif key == "mf1_nhanes_monotone_spacing":
            if worked is None or fixed_attacks is None:
                raise ValueError(f"{key} requires worked data and fixed_attacks configuration")
            validated = validate_worked_source(worked, fixed_attacks)
            _draw_monotone_spacing(fig, ax, worked=validated)
            source = spec.sources[0]
            source_counts[source] = len(validated)
            source_fields[source] = WORKED_COLUMNS
        elif key == "mf1_nhanes_monotone_hr_dose":
            if dose_detail is None:
                raise ValueError(f"{key} requires dose_detail")
            fixed_k = (
                int(fixed_attacks.monotone_variant.split("_x")[-1])
                if fixed_attacks is not None and "_x" in fixed_attacks.monotone_variant
                else 50
            )
            _draw_monotone_dose(fig, ax, dose_detail=dose_detail, fixed_k=fixed_k)
            source = spec.sources[0]
            source_counts[source] = len(dose_detail)
            source_fields[source] = tuple(dose_detail.columns)
        elif key == "mf1_age_blend_schematic":
            _draw_age_blend_schematic(fig, ax)
        elif key == "mf1_age_blend_before_after_schematic":
            _draw_synthetic_scatter(fig, ax, lane="age_blend")
        elif key == "mf1_nhanes_age_blend_residual":
            if residual_density is None:
                raise ValueError(f"{key} requires residual_density")
            validated_res = validate_age_blend_residual_source(residual_density)
            _draw_age_blend_residual(fig, ax, residual_density=validated_res)
            source = spec.sources[0]
            source_counts[source] = len(validated_res)
            source_fields[source] = RESIDUAL_DENSITY_COLUMNS
        elif key == "mf1_nhanes_age_blend_hr_dose":
            if dose_detail is None:
                raise ValueError(f"{key} requires dose_detail")
            fixed_w = fixed_attacks.age_blend_weight if fixed_attacks is not None else 0.99
            _draw_age_blend_dose(fig, ax, dose_detail=dose_detail, fixed_weight=fixed_w)
            source = spec.sources[0]
            source_counts[source] = len(dose_detail)
            source_fields[source] = tuple(dose_detail.columns)
        else:
            raise ValueError(f"unsupported Main Figure 1 asset key: {key!r}")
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
    "MAIN_FIGURE_1_PART_SPECS",
    "NUMERICAL_SOLVE_DEPARTURE_WEIGHT",
    "build_main_figure_1_part",
    "main_figure_1_part_specs",
]
