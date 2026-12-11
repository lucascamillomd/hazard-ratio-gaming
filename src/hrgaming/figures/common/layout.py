"""Millimetre page grid and plot-area placement for atomic figure assets.

Canvas widths come from one catalogue that tiles Nature's 183 mm page. Margins and plot
areas are set in millimetres, never in figure fractions, so a canvas change cannot
rescale a margin unnoticed, and the plot areas of one family share their edges and height.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from matplotlib.transforms import Affine2D, blended_transform_factory

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

GOLDEN_RATIO = (1 + 5**0.5) / 2
"""Width-to-height ratio of the plot area of a continuous x-y panel."""

PAGE_WIDTH_MM = 183.0
"""Full page width (Nature double column)."""
ED4_WIDTH_MM = PAGE_WIDTH_MM
"""Width of the Extended Data 4 matrices, whose height follows from their cells."""
TWO_THIRDS_WIDTH_MM = 122.0
"""Two thirds of the page width."""
HALF_WIDTH_MM = 91.5
"""Two butted quarters, half the page width with the gutter inside the margins."""
COLUMN_WIDTH_MM = 89.0
"""Nature single column; two of them leave a 5 mm gutter on the page."""
THIRD_WIDTH_MM = 61.0
"""One third of the page width, for butted panels."""
QUARTER_WIDTH_MM = 45.75
"""One quarter of the page width, for butted panels."""

CANVAS_WIDTHS_MM = frozenset(
    {
        40.5,
        43.0,
        49.5,
        50.0,
        53.0,
        55.0,
        56.5,
        60.0,
        63.0,
        73.0,
        73.5,
        77.0,
        83.0,
        106.0,
        110.0,
        111.0,
        126.5,
        137.25,
        PAGE_WIDTH_MM,
        ED4_WIDTH_MM,
        TWO_THIRDS_WIDTH_MM,
        HALF_WIDTH_MM,
        COLUMN_WIDTH_MM,
        THIRD_WIDTH_MM,
        QUARTER_WIDTH_MM,
    }
)
"""Every permitted canvas width, in millimetres."""

MM_PER_INCH = 25.4
"""Millimetres per inch, the unit Matplotlib sizes canvases in."""
_FIT_TOLERANCE_MM = 1e-9


def _finite(value: float, name: str) -> float:
    """Return a finite length as a float, or raise naming the argument."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, not {value!r}")
    return number


def golden_height_mm(width_mm: float) -> float:
    """Return the plot-area height that gives a plot width the golden ratio.

    Args:
        width_mm: Plot-area width in millimetres.

    Returns:
        ``width_mm / GOLDEN_RATIO``, in millimetres.

    Raises:
        ValueError: If the width is not a positive finite length.
    """
    width = _finite(width_mm, "width_mm")
    if width <= 0.0:
        raise ValueError(f"width_mm must be positive, not {width_mm!r}")
    return width / GOLDEN_RATIO


def axes_rect_mm(
    canvas_mm: tuple[float, float],
    *,
    left: float,
    bottom: float,
    width: float,
    height: float,
) -> tuple[float, float, float, float]:
    """Convert a plot area in millimetres to Matplotlib's figure-fraction rectangle.

    Args:
        canvas_mm: Canvas ``(width, height)`` in millimetres.
        left: Distance from the canvas's left edge to the plot area.
        bottom: Distance from the canvas's bottom edge to the plot area.
        width: Plot-area width.
        height: Plot-area height.

    Returns:
        ``(left, bottom, width, height)`` as fractions of the canvas.

    Raises:
        ValueError: If the canvas is not positive and finite, or the plot area is not a
            positive finite box inside it.
    """
    canvas_width, canvas_height = (_finite(value, "canvas_mm") for value in canvas_mm)
    if canvas_width <= 0.0 or canvas_height <= 0.0:
        raise ValueError(f"canvas_mm must be positive, not {canvas_mm!r}")
    sides = (("left", left), ("bottom", bottom), ("width", width), ("height", height))
    box = {name: _finite(value, name) for name, value in sides}
    if box["left"] < 0.0 or box["bottom"] < 0.0:
        raise ValueError(f"plot-area margins must be non-negative, not {box!r}")
    if box["width"] <= 0.0 or box["height"] <= 0.0:
        raise ValueError(f"plot-area width and height must be positive, not {box!r}")
    if (
        box["left"] + box["width"] > canvas_width + _FIT_TOLERANCE_MM
        or box["bottom"] + box["height"] > canvas_height + _FIT_TOLERANCE_MM
    ):
        raise ValueError(f"plot area {box!r} leaves the {canvas_width} x {canvas_height} mm canvas")
    return (
        box["left"] / canvas_width,
        box["bottom"] / canvas_height,
        box["width"] / canvas_width,
        box["height"] / canvas_height,
    )


def _canvas_mm(fig: Figure, ax: Axes) -> tuple[float, float]:
    """Return the canvas size in millimetres after checking that ``ax`` is drawn on it."""
    if ax.get_figure(root=True) is not fig:
        raise ValueError("axes must belong to the given figure")
    width_in, height_in = fig.get_size_inches()
    return float(width_in) * MM_PER_INCH, float(height_in) * MM_PER_INCH


def place_axes_mm(
    fig: Figure,
    ax: Axes,
    *,
    left: float,
    bottom: float,
    width: float,
    height: float,
) -> None:
    """Place a plot area at margins and a size given in millimetres.

    Args:
        fig: Canvas holding the axes.
        ax: Axes to place.
        left: Distance from the canvas's left edge to the plot area.
        bottom: Distance from the canvas's bottom edge to the plot area.
        width: Plot-area width.
        height: Plot-area height.

    Raises:
        ValueError: If ``ax`` is not on ``fig`` or the plot area leaves the canvas.
    """
    rect = axes_rect_mm(_canvas_mm(fig, ax), left=left, bottom=bottom, width=width, height=height)
    ax.set_position(rect)


def pin_ylabel_mm(fig: Figure, ax: Axes, x_mm: float) -> None:
    """Pin the centre line of a left-hand y label ``x_mm`` from the canvas's left edge.

    The label position does not depend on the tick-label width, so the y labels of one
    family line up on an assembled page. The label stays vertically centred on the plot
    area and keeps its position when the label text or the plot area changes later.

    Args:
        fig: Canvas holding the axes.
        ax: Axes whose y label is pinned.
        x_mm: Distance from the canvas's left edge to the label's centre line.

    Raises:
        ValueError: If ``ax`` is not on ``fig``, its y label is on the right, or
            ``x_mm`` is not on the canvas.
    """
    canvas_width, _ = _canvas_mm(fig, ax)
    x = _finite(x_mm, "x_mm")
    if not 0.0 <= x <= canvas_width:
        raise ValueError(f"x_mm must lie on the {canvas_width} mm canvas, not {x_mm!r}")
    if ax.yaxis.get_label_position() != "left":
        raise ValueError("pin_ylabel_mm pins a left-hand y label")
    millimetres = Affine2D().scale(1.0 / MM_PER_INCH) + fig.dpi_scale_trans
    transform = blended_transform_factory(millimetres, ax.transAxes)
    ax.yaxis.set_label_coords(x, 0.5, transform=transform)
    # Matplotlib anchors the rotated label at its inner edge; centre it on the pinned line.
    ax.yaxis.label.set_verticalalignment("center")
