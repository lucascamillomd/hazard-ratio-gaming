"""Registry-independent renderers for Main Figure 1 mechanism cards.

Each renderer draws on a card axes that spans its whole canvas, so axes fractions are
canvas fractions. Every position is set in millimetres from the canvas's top-left corner,
so a change of canvas size cannot rescale the layout. Formulas are whole mathtext strings
at ``MATH_SCRIPT_PARENT_PT``, and the figure legend defines their symbols. Text is black
or grey because Nature does not use coloured text. The method colour goes on a nearby
mark instead, such as a short rule beside a formula, a row guide, an arrow or a card frame.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np

from hrgaming.figures.common.axis_contract import HR_SHORT_AXIS_LABEL
from hrgaming.figures.common.diagram import (
    BOX_EDGE_COLOR,
    FAINT_LINE_COLOR,
    LINE_COLOR,
    MUTED_INK,
    NEUTRAL_TINT,
    STROKE_PT,
    arrow,
    box,
    headline_box,
    label,
    millimetre_axes,
    tint,
)
from hrgaming.figures.common.formatting import CARD_TITLE_INSET_MM
from hrgaming.figures.common.icons import draw_icon
from hrgaming.figures.common.style import MATH_SCRIPT_PARENT_PT, TICK_LABEL_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class MechanismRenderer(Protocol):
    """Callable contract for one equation or schematic layer of a family card."""

    def __call__(
        self,
        ax: Axes,
        *,
        color: str,
        context: Mapping[str, object],
    ) -> None:
        """Draw one mechanism layer on an existing card axes."""
        ...


CARD_INSET_MM = CARD_TITLE_INSET_MM
"""Distance of card titles and formulas from the left edge of the canvas."""
FORMULA_TOPS_MM = (10.0, 15.2, 20.4)
"""Centres of an equation card's formula lines below the canvas top, 5.2 mm apart."""
_ACCENT_RULE_X_MM = 1.6
_ACCENT_RULE_HALF_MM = 1.3
_ACCENT_RULE_PT = 1.2


def canvas_mm(ax: Axes) -> tuple[float, float]:
    """Return the width and height, in millimetres, of the canvas holding ``ax``."""
    figure = ax.get_figure(root=True)
    if figure is None:
        raise ValueError("mechanism card axes must belong to a figure")
    width_in, height_in = figure.get_size_inches()
    return (
        float(width_in) * 25.4 * ax.get_position().width,
        float(height_in) * 25.4 * ax.get_position().height,
    )


def mm_x(ax: Axes, x_mm: float) -> float:
    """Return the canvas fraction ``x_mm`` from the left edge of a full-canvas card axes."""
    return x_mm / canvas_mm(ax)[0]


def mm_y(ax: Axes, top_mm: float) -> float:
    """Return the canvas fraction ``top_mm`` below the top edge of a full-canvas card axes."""
    return 1.0 - top_mm / canvas_mm(ax)[1]


def card_x(ax: Axes) -> float:
    """Return the canvas fraction ``CARD_INSET_MM`` from the left edge."""
    return mm_x(ax, CARD_INSET_MM)


def _white_axes(ax: Axes) -> None:
    """Give the card axes a white background."""
    ax.set_facecolor("white")


def formula(ax: Axes, line: int, text: str) -> None:
    """Write one black formula line of an equation card at its fixed millimetre centre."""
    ax.text(
        card_x(ax),
        mm_y(ax, FORMULA_TOPS_MM[line]),
        text,
        va="center",
        fontsize=MATH_SCRIPT_PARENT_PT,
    )


def _accent_rule(ax: Axes, line: int, *, color: str, gid: str) -> None:
    """Mark one formula line with a short vertical rule in the method colour on its left."""
    top = FORMULA_TOPS_MM[line]
    ax.plot(
        (mm_x(ax, _ACCENT_RULE_X_MM),) * 2,
        (mm_y(ax, top - _ACCENT_RULE_HALF_MM), mm_y(ax, top + _ACCENT_RULE_HALF_MM)),
        color=color,
        lw=_ACCENT_RULE_PT,
        solid_capstyle="butt",
        transform=ax.transAxes,
        gid=gid,
    )


def render_monotone_equation(
    ax: Axes,
    *,
    color: str,
    context: Mapping[str, object],
) -> None:
    """Draw the strictly monotone transformation and the order it preserves."""
    del context
    _white_axes(ax)
    formula(ax, 0, r"$y_i = f(z_{s{,}i}),\quad \mathrm{d}f/\mathrm{d}z_s > 0$")
    _accent_rule(ax, 0, color=color, gid="mechanism:method-accent:equation")
    formula(ax, 1, r"$z_{s{,}i} < z_{s{,}j} \;\Leftrightarrow\; y_i < y_j$")


def render_age_blend_equation(
    ax: Axes,
    *,
    color: str,
    context: Mapping[str, object],
) -> None:
    """Draw the age blend and its raw and per-SD coefficient scaling."""
    del context
    _white_axes(ax)
    formula(ax, 0, r"$x_w = (1-w)\,z_s + w\,z_a,\quad 0 \leq w < 1$")
    # A single subscript keeps the raw coefficient legible where stacked sub- and
    # superscripts would not.
    formula(ax, 1, r"$\beta_{x{,}\mathrm{raw}} = \beta_s/(1-w)$")
    formula(ax, 2, r"$\mathrm{HR}_{\mathrm{SD}} = \exp\{\beta_s\,\mathrm{SD}(x_w)/(1-w)\}$")
    _accent_rule(ax, 2, color=color, gid="mechanism:method-accent:coefficient")


_CONTENT_TOP_MM = 7.5
"""Top of the diagram area. The band above it holds the panel letter and title."""
_MARGIN_MM = 2.0
_CONSEQUENCE_HEIGHT_MM = 8.2
_CONSEQUENCE_GAP_MM = 1.4
_FLOW_GAP_MM = 0.7
"""Clearance between a flow arrow and the boxes it joins."""
_ORIGINAL_DOT = "#666666"
_PERSON_MM = 3.1
"""Width and height of one participant icon on a rail of the monotone diagram."""
_VECTOR_LENGTH_MM = 8.8
_AGE_ARROW_DASHES = (0, (2.0, 1.2))
_AGE_ANGLE_DEG = 60.0
_SCORE_ANGLES_DEG = (135.0, 69.0)
"""Schematic score directions, apart from age at w = 0 and close to age at the fixed weight."""


def _consequence_top(ax: Axes) -> float:
    """Return the top of the two stacked consequence boxes at the foot of the canvas."""
    _, height_mm = canvas_mm(ax)
    return height_mm - _MARGIN_MM - 2 * _CONSEQUENCE_HEIGHT_MM - _CONSEQUENCE_GAP_MM


def _consequences(
    ax: Axes,
    *,
    color: str,
    unchanged: tuple[str, str],
    inflated: tuple[str, str],
    source_bottom: float,
    inflated_detail_size: float = TICK_LABEL_PT,
    accent_unchanged: bool = False,
) -> None:
    """Draw the unchanged and inflated quantities below the transformation."""
    width_mm, _ = canvas_mm(ax)
    left, width = _MARGIN_MM, width_mm - 2 * _MARGIN_MM
    top = _consequence_top(ax)
    headline_box(
        ax,
        left,
        top,
        width,
        _CONSEQUENCE_HEIGHT_MM,
        *unchanged,
        face=tint(color, 0.07) if accent_unchanged else NEUTRAL_TINT,
        edge=color if accent_unchanged else BOX_EDGE_COLOR,
        gid="mechanism:unchanged",
    )
    headline_box(
        ax,
        left,
        top + _CONSEQUENCE_HEIGHT_MM + _CONSEQUENCE_GAP_MM,
        width,
        _CONSEQUENCE_HEIGHT_MM,
        *inflated,
        face=tint(color),
        edge=color,
        gid="mechanism:method-accent:inflated",
        detail_size=inflated_detail_size,
    )
    centre = 0.5 * width_mm
    arrow(
        ax,
        (centre, source_bottom + _FLOW_GAP_MM),
        (centre, top - _FLOW_GAP_MM),
        gid="mechanism:flow:consequences",
    )


def render_monotone_combined(ax: Axes, *, color: str, context: Mapping[str, object]) -> None:
    """Draw the monotone hack: scores keep their order while their spacing changes.

    Two rails carry the same five participants before and after a strictly increasing
    transform. The connectors never cross, so the order and the C-index stay the same.
    The gaps between participants change, which gives a new spacing and a higher HR per SD.
    """
    del context
    width_mm, height_mm = canvas_mm(ax)
    millimetre_axes(ax, width_mm, height_mm)
    left, right = _MARGIN_MM, width_mm - _MARGIN_MM
    frame_bottom = _consequence_top(ax) - 4.2
    box(
        ax,
        left,
        _CONTENT_TOP_MM,
        right - left,
        frame_bottom - _CONTENT_TOP_MM,
        face="#F8FAFB",
        edge="#D3DBE2",
        gid="mechanism:rails-frame",
        zorder=0.5,
    )
    rail_left, rail_right = left + 4.5, right - 4.5
    # Participants stand on their rail, so each rail sits one icon below its label.
    rails = (_CONTENT_TOP_MM + 8.2, frame_bottom - 5.2)
    base = np.array([0.06, 0.28, 0.50, 0.72, 0.94])
    warped = np.array([0.06, 0.50, 0.70, 0.85, 0.94])
    span = rail_right - rail_left
    for y, gid in zip(
        rails, ("mechanism:original-row", "mechanism:method-accent:transformed-row"), strict=True
    ):
        ax.plot(
            [rail_left - 1.5, rail_right + 1.5],
            [y, y],
            color=LINE_COLOR,
            lw=STROKE_PT,
            solid_capstyle="round",
            zorder=2,
            gid=gid,
        )
    for start, end in zip(rail_left + span * base, rail_left + span * warped, strict=True):
        ax.plot(
            [start, end],
            [rails[0] + 0.7, rails[1] - _PERSON_MM - 0.3],
            color=FAINT_LINE_COLOR,
            lw=0.5,
            solid_capstyle="round",
            zorder=2,
            gid="mechanism:participant-connector",
        )
    for positions, y, person_color in (
        (base, rails[0], _ORIGINAL_DOT),
        (warped, rails[1], color),
    ):
        for x in rail_left + span * positions:
            draw_icon(
                ax,
                "user",
                (x - 0.5 * _PERSON_MM, y - _PERSON_MM + 0.35, _PERSON_MM, _PERSON_MM),
                color=person_color,
                linewidth=0.7,
            )
    label(ax, rail_left - 1.5, _CONTENT_TOP_MM + 2.5, "Original score, $z_s$", ha="left")
    label(
        ax,
        rail_left - 1.5,
        rails[1] + 2.7,
        r"Hacked score, $f(z_s)$, with $\mathrm{d}f/\mathrm{d}z_s > 0$",
        ha="left",
    )
    _consequences(
        ax,
        color=color,
        unchanged=("Same C-index", "Order of scores preserved"),
        inflated=(f"Higher {HR_SHORT_AXIS_LABEL}", "Spacing of scores changed"),
        source_bottom=frame_bottom,
    )


def _direction(
    ax: Axes,
    origin: tuple[float, float],
    angle_deg: float,
    text: str,
    *,
    color: str,
    gid: str,
    side: str,
    linestyle: object = "-",
) -> None:
    """Draw one fixed-length direction arrow from ``origin`` and name it beside its tip."""
    angle = math.radians(angle_deg)
    tip = (
        origin[0] + _VECTOR_LENGTH_MM * math.cos(angle),
        origin[1] - _VECTOR_LENGTH_MM * math.sin(angle),
    )
    arrow(ax, origin, tip, color=color, linewidth=1.0, linestyle=linestyle, gid=gid)
    label(
        ax,
        tip[0] + (-1.5 if side == "left" else 1.0),
        tip[1] + 0.8,
        text,
        size=TICK_LABEL_PT,
        color=MUTED_INK,
        ha="right" if side == "left" else "left",
    )


def render_age_blend_combined(ax: Axes, *, color: str, context: Mapping[str, object]) -> None:
    """Draw the age-blend hack: mixing age into the score turns it towards age.

    The blended score is written at the top. Below it, two cards show the score and age
    directions, which are distinct for the original score (w = 0) and almost collinear at
    the fixed weight. Age is already a covariate, so the model fit and P value do not
    change, but the per-SD coefficient is rescaled by SD(x_w)/(1 - w).
    """
    weight = context.get("age_blend_weight", 0.99)
    width_mm, height_mm = canvas_mm(ax)
    millimetre_axes(ax, width_mm, height_mm)
    left, right = _MARGIN_MM, width_mm - _MARGIN_MM
    blend_height = 6.4
    box(
        ax,
        left,
        _CONTENT_TOP_MM,
        right - left,
        blend_height,
        face=tint(color),
        edge=color,
        gid="mechanism:method-accent:blend",
    )
    label(
        ax,
        0.5 * width_mm,
        _CONTENT_TOP_MM + 0.5 * blend_height,
        r"Blended score, $x_w = (1-w)\,z_s + w\,z_a$",
    )
    cards_top = _CONTENT_TOP_MM + blend_height + 1.4
    cards_bottom = _consequence_top(ax) - 4.2
    gap = 1.6
    card_width = 0.5 * (right - left - gap)
    headers = ("$w = 0$", f"$w = {weight:g}$")
    for index, (header, score_angle) in enumerate(zip(headers, _SCORE_ANGLES_DEG, strict=True)):
        card_left = left + index * (card_width + gap)
        blended = index == 1
        box(
            ax,
            card_left,
            cards_top,
            card_width,
            cards_bottom - cards_top,
            face=tint(color, 0.07),
            edge=color,
            gid="mechanism:method-accent:blended-card" if blended else "mechanism:original-card",
            zorder=0.5,
        )
        label(ax, card_left + 2.0, cards_top + 2.4, header, size=TICK_LABEL_PT, ha="left")
        origin = (card_left + 0.5 * card_width + (2.2 if not blended else -1.2), cards_bottom - 1.8)
        # Age is the reference direction the score turns onto, so it is the dashed arrow.
        _direction(
            ax,
            origin,
            _AGE_ANGLE_DEG,
            "Age",
            color=_ORIGINAL_DOT,
            gid="mechanism:age-direction",
            side="right",
            linestyle=_AGE_ARROW_DASHES,
        )
        _direction(
            ax,
            origin,
            score_angle,
            "Score",
            color=color,
            gid="mechanism:method-accent:score-arrow" if blended else "mechanism:score-direction",
            side="left",
        )
        ax.scatter([origin[0]], [origin[1]], s=6, color=_ORIGINAL_DOT, zorder=4)
    _consequences(
        ax,
        color=color,
        unchanged=("Same $P$ value", "Model fit unchanged"),
        inflated=(
            f"Higher {HR_SHORT_AXIS_LABEL}",
            r"$\ln\mathrm{HR}_{\mathrm{SD}} \times \mathrm{SD}(x_w)/(1-w)$",
        ),
        source_bottom=cards_bottom,
        inflated_detail_size=MATH_SCRIPT_PARENT_PT,
        accent_unchanged=True,
    )
