"""Tinted boxes, rules and arrows shared by the conceptual diagrams.

Every schematic in the main figures is built from these few marks, so stroke weights,
corner radii, arrowheads and tints are the same wherever a diagram appears. Positions
are data coordinates of a card axes whose data units are millimetres (see
:func:`millimetre_axes`), so a diagram is laid out in print units.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import ScaledTranslation

from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.text import Text

INK = "#222222"
"""Colour of primary diagram text."""
MUTED_INK = "#555555"
"""Colour of secondary diagram text, such as the line under a box headline."""
SUBTLE_INK = "#6A6A6A"
"""Colour of muted metadata and annotation text."""
RULE_COLOR = "#999999"
"""Colour of null-reference and divider lines."""
GRID_COLOR = "#E6E6E6"
"""Colour of faint guide lines."""
LINE_COLOR = "#5F7386"
"""Blue-grey colour of flow arrows, rails and connectors."""
FAINT_LINE_COLOR = "#B4C0CB"
"""Colour of connectors that show structure without emphasis."""
BOX_EDGE_COLOR = "#9FAEBB"
"""Outline of a neutral box."""
NEUTRAL_TINT = "#F1F4F7"
"""Fill of a neutral box."""
PALE_FILL = "#E9EDF1"
"""Pale blue-grey fill for schematic containers."""
PALE_EDGE = "#C3CCD6"
"""Pale blue-grey border for schematic containers and cards."""
MID_NEUTRAL = "#9FB3C0"
"""Mid-tone neutral for schematic links and secondary points."""
DARK_NEUTRAL = "#6A6F7B"
"""Dark neutral for card outlines and secondary axes."""
BADGE_COLOR = "#33475B"
"""Fill of a numbered step badge."""
STROKE_PT = 0.6
"""Weight of every diagram outline and arrow, in points."""
CORNER_RADIUS_MM = 1.0
ARROW_STYLE = "-|>,head_length=0.36,head_width=0.2"
ARROW_MUTATION_SCALE = 6.0
HEADING_LEFT_MM = 4.6
"""Left edge of a regular-weight panel heading, clearing the 8 pt bold letter slot."""
HEADING_TOP_MM = 1.45
"""Top edge of a regular-weight panel heading, sharing the baseline of the 8 pt letter."""


def tint(color: str, amount: float = 0.12) -> tuple[float, float, float]:
    """Return ``color`` mixed onto white, with ``amount`` as the share of the colour."""
    red, green, blue = to_rgb(color)
    return (
        1.0 - amount * (1.0 - red),
        1.0 - amount * (1.0 - green),
        1.0 - amount * (1.0 - blue),
    )


def millimetre_axes(ax: Axes, width_mm: float, height_mm: float) -> None:
    """Set a full-canvas card axes to millimetre data units, origin at the top-left corner."""
    ax.set_xlim(0.0, width_mm)
    ax.set_ylim(height_mm, 0.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)


def box(
    ax: Axes,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    face: object = NEUTRAL_TINT,
    edge: object = BOX_EDGE_COLOR,
    linewidth: float = STROKE_PT,
    radius: float = CORNER_RADIUS_MM,
    gid: str | None = None,
    zorder: float = 1.0,
) -> FancyBboxPatch:
    """Draw one rounded, softly tinted box with a thin outline."""
    patch = FancyBboxPatch(
        (left, top),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
        gid=gid,
    )
    ax.add_patch(patch)
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = LINE_COLOR,
    linewidth: float = STROKE_PT,
    gid: str | None = None,
    zorder: float = 3.0,
    transform: object | None = None,
    linestyle: object = "-",
) -> FancyArrowPatch:
    """Draw one thin flow arrow with the shared small solid head."""
    placement: dict[str, Any] = {} if transform is None else {"transform": transform}
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=ARROW_STYLE,
        mutation_scale=ARROW_MUTATION_SCALE,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
        gid=gid,
        joinstyle="miter",
        capstyle="butt",
        **placement,
    )
    ax.add_patch(patch)
    return patch


def label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    *,
    size: float = TEXT_PT,
    color: str = INK,
    ha: str = "center",
    va: str = "center",
    gid: str | None = None,
    weight: str = "normal",
) -> Text:
    """Write one diagram label at a millimetre position."""
    return ax.text(
        x, y, text, fontsize=size, color=color, ha=ha, va=va, gid=gid, fontweight=weight, zorder=4
    )


def headline_box(
    ax: Axes,
    left: float,
    top: float,
    width: float,
    height: float,
    headline: str,
    detail: str,
    *,
    face: object = NEUTRAL_TINT,
    edge: object = BOX_EDGE_COLOR,
    gid: str,
    detail_size: float = TICK_LABEL_PT,
) -> None:
    """Draw a box that states one consequence as a headline over one muted line of detail."""
    box(ax, left, top, width, height, face=face, edge=edge, gid=f"{gid}:box")
    centre = left + 0.5 * width
    middle = top + 0.5 * height
    label(ax, centre, middle - 1.6, headline, gid=f"{gid}:headline")
    label(ax, centre, middle + 1.8, detail, size=detail_size, color=MUTED_INK, gid=f"{gid}:detail")


def figure_size_mm(fig: Figure) -> tuple[float, float]:
    """Return a figure's physical ``(width, height)`` in millimetres."""
    width, height = fig.get_size_inches()
    return float(width) * 25.4, float(height) * 25.4


def add_axes_mm(fig: Figure, x: float, y: float, w: float, h: float, **kwargs: Any) -> Axes:
    """Add an axes at a top-left-origin millimetre rectangle."""
    width, height = figure_size_mm(fig)
    return fig.add_axes((x / width, 1.0 - (y + h) / height, w / width, h / height), **kwargs)


def add_canvas_mm(fig: Figure, x: float, y: float, w: float, h: float) -> Axes:
    """Add an invisible axes in millimetre data units (y grows downwards)."""
    ax = add_axes_mm(fig, x, y, w, h)
    ax.set_xlim(0.0, w)
    ax.set_ylim(h, 0.0)
    ax.set_axis_off()
    return ax


def figure_note(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Text:
    """Write figure-level text at a millimetre position (top-left origin)."""
    width, height = figure_size_mm(fig)
    kwargs.setdefault("fontsize", TEXT_PT)
    kwargs.setdefault("ha", "left")
    kwargs.setdefault("va", "top")
    kwargs.setdefault("color", INK)
    return fig.text(x / width, 1.0 - y / height, text, **kwargs)


def panel_heading(
    fig: Figure, text: str, *, x_mm: float = HEADING_LEFT_MM, y_mm: float = HEADING_TOP_MM
) -> Text:
    """Set a regular-weight heading beside the top-left panel-letter slot."""
    return figure_note(fig, x_mm, y_mm, text, fontsize=TEXT_PT, color=INK, gid="title:panel")


def trim_spines(ax: Axes, *, x: bool = True, y: bool = True) -> None:
    """Bound visible spines to their outermost in-limit ticks and detach by 2 pt."""
    for axis, spine, enabled in (("x", "bottom", x), ("y", "left", y)):
        if not enabled or not ax.spines[spine].get_visible():
            continue
        low, high = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
        ticks = np.asarray(ax.get_xticks() if axis == "x" else ax.get_yticks(), dtype=float)
        span = high - low
        ticks = ticks[(ticks >= low - 1e-9 * span) & (ticks <= high + 1e-9 * span)]
        if ticks.size >= 2:
            ax.spines[spine].set_bounds(float(ticks.min()), float(ticks.max()))
        ax.spines[spine].set_position(("outward", 2.0))


def hide_axis(ax: Axes, which: str) -> None:
    """Remove one axis line together with its ticks and labels."""
    if which == "x":
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", which="both", length=0, labelbottom=False)
    else:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", which="both", length=0, labelleft=False)


def power_label(exponent: int) -> str:
    """Return a power-of-ten tick label, with 1, 10, 100 and 1,000 written out."""
    if 0 <= exponent <= 3:
        return f"{10**exponent:,}"
    return rf"$10^{{{exponent}}}$"


class BrokenLog:
    """Map log10 values with full spacing up to ``break_at`` and compressed spacing above it."""

    def __init__(self, break_at: float, compression: float) -> None:
        """Configure the piecewise log10 transform."""
        self.break_at = float(break_at)
        self.compression = float(compression)

    def __call__(self, log10_value: Any) -> np.ndarray:
        """Map log10 values into display coordinates."""
        value = np.asarray(log10_value, dtype=float)
        return np.where(
            value <= self.break_at,
            value,
            self.break_at + (value - self.break_at) * self.compression,
        )


def draw_axis_break(ax: Axes, position: float, *, axis: str = "y", size_pt: float = 2.2) -> None:
    """Draw a two-stroke break mark across the left or bottom spine at ``position``."""
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("axis break requires an axes attached to a figure")
    offset = ScaledTranslation(
        -2.0 / 72.0 if axis == "y" else 0.0,
        -2.0 / 72.0 if axis == "x" else 0.0,
        fig.dpi_scale_trans,
    )
    base = (ax.get_yaxis_transform() if axis == "y" else ax.get_xaxis_transform()) + offset
    gap = size_pt / 72.0
    if axis == "y":
        xs, ys, angle = [0, 0], [position, position], -62
    else:
        xs, ys, angle = [position, position], [0, 0], -28
    for shift in (-0.45, 0.45):
        dx, dy = (0.0, shift * gap) if axis == "y" else (shift * gap, 0.0)
        move = ScaledTranslation(dx, dy, fig.dpi_scale_trans)
        ax.plot(
            xs,
            ys,
            transform=base + move,
            marker=(2, 0, angle),
            ms=size_pt * 2.2,
            mew=0.5,
            color="black",
            clip_on=False,
            zorder=6,
            ls="none",
        )


def card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fold: float = 2.0,
    edge: str = DARK_NEUTRAL,
    face: str = "white",
    lw: float = STROKE_PT,
    zorder: float = 2.0,
) -> None:
    """Draw a white record card with a folded top-right corner on a millimetre canvas."""
    outline = [(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)]
    ax.add_patch(
        Polygon(outline, closed=True, fc=face, ec=edge, lw=lw, zorder=zorder, joinstyle="miter")
    )
    ax.plot(
        [x + w - fold, x + w - fold, x + w],
        [y, y + fold, y + fold],
        color=edge,
        lw=lw,
        zorder=zorder + 0.1,
        solid_capstyle="butt",
    )


def swatch(
    ax: Axes,
    x: float,
    y: float,
    color: str,
    *,
    marker: str = "o",
    size: float = 3.6,
    filled: bool = True,
    **kwargs: Any,
) -> None:
    """Draw one key marker at a millimetre data position."""
    ax.plot(
        [x],
        [y],
        marker=marker,
        ms=size,
        mfc=color if filled else "white",
        mec=color,
        mew=0.7,
        ls="none",
        clip_on=False,
        **kwargs,
    )


def badge(
    ax: Axes,
    x: float,
    y: float,
    number: int,
    *,
    radius: float = 1.4,
    zorder: float = 6.0,
) -> None:
    """Draw a dark-slate circle carrying a white step number on a millimetre canvas."""
    ax.add_patch(Circle((x, y), radius, fc=BADGE_COLOR, ec="none", zorder=zorder))
    ax.text(
        x,
        y + 0.05,
        str(number),
        ha="center",
        va="center",
        fontsize=TICK_LABEL_PT,
        color="white",
        zorder=zorder + 1,
    )


def step_heading(fig: Figure, x: float, y: float, number: int, text: str) -> None:
    """Set a numbered badge and its step name at a millimetre position on the figure."""
    width, _ = figure_size_mm(fig)
    span = min(48.0, max(12.0, width - x - 0.5))
    ax = add_canvas_mm(fig, x, y, span, 3.6)
    badge(ax, 1.5, 1.8, number)
    ax.text(3.8, 1.85, text, ha="left", va="center", fontsize=TEXT_PT, color=INK)
