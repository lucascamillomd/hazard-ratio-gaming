"""Best-practice rail of Main Figure 2g, drawn as four numbered schematic stations."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon, Rectangle

from hrgaming.figures.common.diagram import (
    BADGE_COLOR,
    DARK_NEUTRAL,
    INK,
    MID_NEUTRAL,
    PALE_EDGE,
    SUBTLE_INK,
    arrow,
    badge,
    box,
    millimetre_axes,
)
from hrgaming.figures.common.encodings import SCORE_STATE_COLORS
from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT

CANVAS_MM = (56.5, 55.0)
_AGE_BLEND = SCORE_STATE_COLORS["age_blend"]

STATEMENTS = (
    "State the covariates and\nunits of the Cox model,\nincluding collinearities",
    "Check Cox assumptions\n(Schoenfeld PH tests,\nmartingale residuals)",
    "Residualize scores on age\nand remove outliers, or\nuse the robust HR",
    "Do not rely on one metric;\nreport age-adjusted\nalternatives (C-index)",
)

_PH_OFFSETS = np.array([0.04, -0.07, 0.08, -0.05, 0.06, -0.08, 0.03], dtype=float)
_OUTLIER_OFFSETS = np.array(
    [0.03, -0.04, 0.05, -0.02, 0.04, -0.05, 0.02, 0.04, -0.03, 0.03, -0.04],
    dtype=float,
)


def _mini_plot(ax: Axes, x: float, y: float, w: float, h: float) -> None:
    """Draw the two axis lines of a tick-free miniature plot on a millimetre canvas."""
    ax.plot(
        [x, x, x + w],
        [y, y + h, y + h],
        color=DARK_NEUTRAL,
        lw=0.6,
        zorder=3,
        solid_joinstyle="miter",
    )


def _draw_collinearity_glyph(ax: Axes, gx: float, gy: float) -> None:
    """Draw the score-and-age vector glyph for recommendation 1."""
    origin = (gx + 3.0, gy + 8.6)
    arrow(ax, origin, (gx + 6.6, gy + 1.8), color=BADGE_COLOR, linewidth=0.8)
    arrow(
        ax,
        origin,
        (gx + 11.0, gy + 4.4),
        color=MID_NEUTRAL,
        linewidth=0.8,
        linestyle=(0, (2.4, 1.4)),
    )
    ax.text(
        gx + 7.8,
        gy + 1.4,
        "Score",
        ha="left",
        va="center",
        fontsize=TICK_LABEL_PT,
        color=INK,
    )
    ax.text(
        gx + 12.0,
        gy + 5.2,
        "Age",
        ha="left",
        va="center",
        fontsize=TICK_LABEL_PT,
        color=INK,
    )


def _draw_ph_glyph(ax: Axes, gx: float, gy: float) -> None:
    """Draw the holds-versus-violated proportional-hazards glyph for recommendation 2."""
    time = np.linspace(0.1, 0.9, _PH_OFFSETS.size)
    for column, (name, slope) in enumerate((("Holds", 0.0), ("Violated", 0.6))):
        ox, oy, w, h = gx + 0.8 + column * 9.0, gy + 2.8, 7.2, 5.8
        _mini_plot(ax, ox, oy, w, h)
        centre_line = 0.5 + slope * (time - 0.5)
        ax.plot(
            ox + time * w,
            oy + h - np.clip(centre_line + _PH_OFFSETS, 0.08, 0.92) * h,
            "o",
            ms=1.4,
            mfc=MID_NEUTRAL,
            mec="none",
            zorder=3,
        )
        ax.plot(
            ox + np.array([0.06, 0.94]) * w,
            oy + h - (0.5 + slope * (np.array([0.06, 0.94]) - 0.5)) * h,
            color=BADGE_COLOR,
            lw=0.8,
            zorder=4,
        )
        ax.text(
            ox + w / 2.0,
            gy + 1.0,
            name,
            ha="center",
            va="center",
            fontsize=TICK_LABEL_PT,
            color=INK,
        )


def _draw_outlier_glyph(ax: Axes, gx: float, gy: float) -> None:
    """Draw the age-residual and flagged-outlier glyph for recommendation 3."""
    ox, oy, w, h = gx + 3.4, gy + 0.2, 11.6, 7.0
    _mini_plot(ax, ox, oy, w, h)
    age = np.linspace(0.08, 0.9, _OUTLIER_OFFSETS.size)
    level = 0.2 + 0.42 * age + _OUTLIER_OFFSETS
    ax.plot(
        ox + age * w,
        oy + h - level * h,
        "o",
        ms=1.5,
        mfc=MID_NEUTRAL,
        mec="none",
        zorder=3,
    )
    ax.plot(
        ox + np.array([0.04, 0.96]) * w,
        oy + h - (0.2 + 0.42 * np.array([0.04, 0.96])) * h,
        color=BADGE_COLOR,
        lw=0.8,
        zorder=4,
    )
    px, py = ox + 0.3 * w, oy + 0.1 * h
    ax.plot([px], [py], "o", ms=1.5, mfc=MID_NEUTRAL, mec="none", zorder=3)
    ax.plot([px], [py], "x", ms=4.2, mew=0.9, color=_AGE_BLEND, zorder=5)
    ax.text(
        ox + w / 2.0,
        gy + 8.6,
        "Age",
        ha="center",
        va="center",
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )
    ax.text(
        ox - 1.5,
        oy + h / 2.0,
        "Score",
        ha="center",
        va="center",
        rotation=90,
        fontsize=TICK_LABEL_PT,
        color=SUBTLE_INK,
    )


def _draw_metrics_glyph(ax: Axes, gx: float, gy: float) -> None:
    """Draw the multi-metric checklist glyph for recommendation 4."""
    # Set the R^2_D subscript after the square so the glyphs never overlap.
    for row, name in enumerate(("HR", "C-index", r"${R^2}_D$")):
        y = gy + 1.5 + row * 3.0
        ax.add_patch(
            Rectangle(
                (gx + 2.4, y - 0.95),
                1.9,
                1.9,
                fc="white",
                ec=DARK_NEUTRAL,
                lw=0.5,
                zorder=4,
            )
        )
        ax.plot(
            [gx + 2.8, gx + 3.25, gx + 4.0],
            [y + 0.05, y + 0.55, y - 0.55],
            color=BADGE_COLOR,
            lw=0.8,
            zorder=5,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        ax.text(
            gx + 5.6,
            y + 0.05,
            name,
            ha="left",
            va="center",
            fontsize=TEXT_PT,
            color=INK,
            zorder=5,
        )


_GLYPH_DRAWERS = (
    _draw_collinearity_glyph,
    _draw_ph_glyph,
    _draw_outlier_glyph,
    _draw_metrics_glyph,
)


def draw_recommendations(ax: Axes) -> None:
    """Draw four schematic recommendation stations down a rail on a 56.5 x 55.0 mm canvas."""
    millimetre_axes(ax, *CANVAS_MM)
    ax.set_axis_off()
    rail_x, card_x, card_w, card_h, pitch, first = 5.4, 8.4, 47.6, 11.4, 12.6, 1.2
    centres = [first + index * pitch + card_h / 2.0 for index in range(4)]
    ax.add_patch(
        Rectangle(
            (rail_x - 0.7, centres[0]),
            1.4,
            centres[-1] - centres[0] + 3.6,
            fc=PALE_EDGE,
            ec="none",
            zorder=1,
            gid="recommend:rail",
        )
    )
    ax.add_patch(
        Polygon(
            [
                (rail_x - 1.8, centres[-1] + 3.6),
                (rail_x, centres[-1] + 6.4),
                (rail_x + 1.8, centres[-1] + 3.6),
            ],
            closed=True,
            fc=PALE_EDGE,
            ec="none",
            zorder=1,
            gid="recommend:rail-head",
        )
    )

    for number, (centre, statement, draw_glyph) in enumerate(
        zip(centres, STATEMENTS, _GLYPH_DRAWERS, strict=True), start=1
    ):
        y0 = centre - card_h / 2.0
        box(
            ax,
            card_x,
            y0,
            card_w,
            card_h,
            face="white",
            edge=PALE_EDGE,
            radius=0.9,
            gid=f"recommend:stage:{number}",
        )
        ax.plot([rail_x + 1.5, card_x], [centre, centre], color=DARK_NEUTRAL, lw=0.6, zorder=1.5)
        badge(ax, rail_x, centre, number, radius=1.5)
        ax.text(
            card_x + 21.0,
            centre + 0.05,
            statement,
            ha="left",
            va="center",
            fontsize=TEXT_PT,
            linespacing=1.3,
            color=INK,
            zorder=3,
            gid=f"recommend:phrase:{number}",
        )
        draw_glyph(ax, card_x + 1.4, y0 + 1.2)
