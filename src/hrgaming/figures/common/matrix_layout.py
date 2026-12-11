"""The physical cell grid and cell display rules shared by the Extended Data 4 and 8 matrices.

Every matrix row is ``MATRIX_ROW_HEIGHT_MM`` tall, and the columns widen to fill the canvas.
The row labels sit in one shared ``MATRIX_LABEL_COLUMN_MM`` column, so the matrices of one
figure share their left edge when stacked on a page. A label wider than the column raises an
error instead of shifting the matrix. :func:`matrix_canvas_mm` sets the canvas width to the
full page for a span of more than three cells and to two thirds of the page otherwise, and
the height to the header band plus the rows plus the bottom margin.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from hrgaming.figures.common.formatting import PANEL_TITLE_INSET_MM
from hrgaming.figures.common.layout import PAGE_WIDTH_MM, TWO_THIRDS_WIDTH_MM, place_axes_mm
from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from matplotlib.transforms import Transform

MATRIX_ROW_HEIGHT_MM = 3.5
"""Row height, sized for the 6 and 5.5 pt type tiers and for two-line statuses."""
MATRIX_LABEL_COLUMN_MM = 56.0
"""Width of the row-label column (cohort name, bracket and clock name) left of every matrix.

The widest row at 5.5 pt sets it, so every modality can name its cohort beside a bracket,
even when the modality has a single cohort.
"""
MATRIX_MARGIN_MM = 1.5
"""Canvas margin below the matrix, left of the label column and right of the matrix."""
MATRIX_HEADER_BAND_MM = 7.5
"""Canvas band above the matrix holding the state headers, group headers and title."""
MATRIX_MARKED_VALUE_SHIFT_MM = 0.8
"""Leftward shift of a value whose cell carries a significance marker."""

MATRIX_HEADER_FONTSIZE = TEXT_PT
"""Size, in points, of the corner title and the group (estimator or quantity) headers."""
MATRIX_LABEL_FONTSIZE = TICK_LABEL_PT
"""Size, in points, of the state headers and the clock and cohort labels."""
MATRIX_STATUS_FONTSIZE = TICK_LABEL_PT
"""Size of a plain-text non-estimable status, which carries no script."""
MATRIX_HEADER_BASELINE_PT = 13.5
"""Height of the group-header and corner-title baseline above the matrix, in display points."""
MATRIX_STATE_TICK_PAD_PT = 4.0
"""Gap between the matrix top and the state headers, in points."""

MATRIX_DARK_TEXT = "#000000"
"""Colour of cell text on light fills. Cells where white contrasts better use white."""
MATRIX_LABEL_COLOR = "#222222"
"""Colour of the state headers, clock and cohort labels and group headers."""
MATRIX_TITLE_COLOR = "#000000"
"""Colour of the corner title."""
MATRIX_HATCH_LINEWIDTH = 0.5
"""Line width of the weak-fit hatch, in points."""

_HATCH_DARK_BLEND = ("#000000", 0.45)
_HATCH_LIGHT_BLEND = ("#333333", 0.60)
_STATUS_WRAP_CHARACTERS = 16
_STATUS_LINESPACING = 0.65
_GRID_TOLERANCE_MM = 1e-6


def _figure(ax: Axes) -> Figure:
    """Return the canvas an axes is drawn on, or raise if it has none."""
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("matrix axes must belong to a figure")
    return fig


def _relative_luminance(color) -> float:
    channels = np.asarray(to_rgb(color), dtype=float)
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    return float(linear @ np.array([0.2126, 0.7152, 0.0722]))


def matrix_text_color(facecolor) -> str:
    """Return black or white, whichever has the higher WCAG contrast with a cell fill."""
    fill = _relative_luminance(facecolor)
    white_contrast = 1.05 / (fill + 0.05)
    dark_contrast = (fill + 0.05) / (_relative_luminance(MATRIX_DARK_TEXT) + 0.05)
    return "white" if white_contrast > dark_contrast else MATRIX_DARK_TEXT


def matrix_marker_color(text_color: str) -> str:
    """Return the significance-marker colour, which matches the colour of its cell's value."""
    return "white" if text_color == "white" else MATRIX_DARK_TEXT


def matrix_hatch_color(facecolor) -> tuple[float, float, float]:
    """Return a weak-fit hatch colour that stays visible on its cell fill.

    The hatch follows the cell's text colour. On a white-text (saturated) cell the hatch is
    the fill blended 45% toward black, and on a dark-text (pale) cell 60% toward ``#333333``.
    """
    target, fraction = (
        _HATCH_DARK_BLEND if matrix_text_color(facecolor) == "white" else _HATCH_LIGHT_BLEND
    )
    face, toward = to_rgb(facecolor), to_rgb(target)
    red, green, blue = (
        (1.0 - fraction) * a + fraction * b for a, b in zip(face, toward, strict=True)
    )
    return red, green, blue


def matrix_cell_label(label: str, *, numeric: bool) -> Mapping[str, object]:
    """Return a cell's ``Axes.text`` arguments, for a numeric value or a wrapped status.

    Both use the 5.5 pt tick size. A status longer than 16 characters breaks onto two
    tightly spaced lines, which fit one ``MATRIX_ROW_HEIGHT_MM`` row.
    """
    if numeric:
        return MappingProxyType({"s": label, "fontsize": TICK_LABEL_PT})
    return MappingProxyType(
        {
            "s": textwrap.fill(label, _STATUS_WRAP_CHARACTERS),
            "fontsize": MATRIX_STATUS_FONTSIZE,
            "linespacing": _STATUS_LINESPACING,
        }
    )


def matrix_value_transform(ax: Axes, *, marked: bool) -> Transform:
    """Return a cell value's transform, shifted ``MATRIX_MARKED_VALUE_SHIFT_MM`` left if marked.

    The shift is physical, so the value clears its corner marker at every export dpi.
    """
    if not marked:
        return ax.transData
    shift = ScaledTranslation(
        -MATRIX_MARKED_VALUE_SHIFT_MM / 25.4, 0.0, _figure(ax).dpi_scale_trans
    )
    return ax.transData + shift


def matrix_canvas_mm(column_span: float, n_rows: float) -> tuple[float, float]:
    """Return the canvas ``(width, height)`` in millimetres that one cell grid needs.

    Args:
        column_span: Matrix width in cell units, gutters included.
        n_rows: Number of matrix rows.

    Raises:
        ValueError: If the span or row count is not positive and finite.
    """
    span, rows = float(column_span), float(n_rows)
    if not (math.isfinite(span) and math.isfinite(rows) and span > 0.0 and rows > 0.0):
        raise ValueError(f"matrix span and rows must be positive, not {column_span}, {n_rows}")
    width = PAGE_WIDTH_MM if span > 3.0 else TWO_THIRDS_WIDTH_MM
    height = MATRIX_HEADER_BAND_MM + MATRIX_ROW_HEIGHT_MM * rows + MATRIX_MARGIN_MM
    return width, height


def place_matrix_axes(fig: Figure, ax: Axes, *, label_width_mm: float) -> None:
    """Place a drawn matrix on the shared physical cell grid.

    The matrix starts ``MATRIX_MARGIN_MM + MATRIX_LABEL_COLUMN_MM`` from the canvas's left
    edge and ``MATRIX_MARGIN_MM`` above its bottom; each data unit is one cell. The span
    and row count are read from the axes limits, so call this after the matrix is drawn.

    Args:
        fig: Canvas holding the matrix.
        ax: Matrix axes whose limits span the cells.
        label_width_mm: Measured width of the row labels left of the matrix.

    Raises:
        ValueError: If the row labels are wider than the shared label column, or the
            canvas does not match the declared page-grid dimensions.
    """
    if label_width_mm > MATRIX_LABEL_COLUMN_MM:
        raise ValueError(
            f"row labels are {label_width_mm:.2f} mm wide, wider than the shared "
            f"{MATRIX_LABEL_COLUMN_MM} mm label column"
        )
    rows = float(np.ptp(ax.get_ylim()))
    canvas_width, canvas_height = (float(v) * 25.4 for v in fig.get_size_inches())
    needed_width, needed_height = matrix_canvas_mm(float(np.ptp(ax.get_xlim())), rows)
    if (
        abs(canvas_width - needed_width) > _GRID_TOLERANCE_MM
        or abs(canvas_height - needed_height) > _GRID_TOLERANCE_MM
    ):
        raise ValueError(f"matrix canvas must be {needed_width:g} x {needed_height:g} mm")
    place_axes_mm(
        fig,
        ax,
        left=MATRIX_MARGIN_MM + MATRIX_LABEL_COLUMN_MM,
        bottom=MATRIX_MARGIN_MM,
        width=canvas_width - MATRIX_LABEL_COLUMN_MM - 2 * MATRIX_MARGIN_MM,
        height=MATRIX_ROW_HEIGHT_MM * rows,
    )


def _header_baseline_transform(ax: Axes, x_transform) -> Transform:
    return blended_transform_factory(x_transform, ax.transAxes) + ScaledTranslation(
        0.0, MATRIX_HEADER_BASELINE_PT / 72.0, _figure(ax).dpi_scale_trans
    )


def draw_matrix_group_header(ax: Axes, *, x: float, text: str, gid: str) -> Text:
    """Centre one header over a group of state columns at a fixed offset above the matrix.

    The header is set in regular weight so its mathtext symbols, which mathtext draws
    in the regular italic face, match the surrounding words.
    """
    header = ax.text(
        x,
        1.0,
        text,
        transform=_header_baseline_transform(ax, ax.transData),
        ha="center",
        va="baseline",
        fontsize=MATRIX_HEADER_FONTSIZE,
        color=MATRIX_LABEL_COLOR,
        clip_on=False,
    )
    header.set_gid(gid)
    return header


def draw_matrix_corner_title(ax: Axes, *, text: str, gid: str) -> Text:
    """Name the matrix top left, at the start of the label column, on the group-header baseline.

    The title is left-aligned rather than centred, because a centred title would collide
    with the group header on the same baseline. Call it after :func:`place_matrix_axes`.
    The title keeps its physical distance from the matrix at any dpi.
    """
    fig = _figure(ax)
    # x is the panel-title inset from the canvas's left edge, and y is the group-header baseline.
    inset = ScaledTranslation(PANEL_TITLE_INSET_MM / 25.4, 0.0, fig.dpi_scale_trans)
    title = ax.text(
        0.0,
        1.0,
        text,
        transform=blended_transform_factory(
            fig.transFigure + inset, _header_baseline_transform(ax, ax.transAxes)
        ),
        ha="left",
        va="baseline",
        fontsize=MATRIX_HEADER_FONTSIZE,
        fontweight="bold",
        color=MATRIX_TITLE_COLOR,
        clip_on=False,
    )
    title.set_gid(gid)
    return title


__all__ = [
    "MATRIX_DARK_TEXT",
    "MATRIX_HATCH_LINEWIDTH",
    "MATRIX_HEADER_BAND_MM",
    "MATRIX_HEADER_BASELINE_PT",
    "MATRIX_HEADER_FONTSIZE",
    "MATRIX_LABEL_COLOR",
    "MATRIX_LABEL_COLUMN_MM",
    "MATRIX_LABEL_FONTSIZE",
    "MATRIX_MARGIN_MM",
    "MATRIX_MARKED_VALUE_SHIFT_MM",
    "MATRIX_ROW_HEIGHT_MM",
    "MATRIX_STATE_TICK_PAD_PT",
    "MATRIX_STATUS_FONTSIZE",
    "MATRIX_TITLE_COLOR",
    "draw_matrix_corner_title",
    "draw_matrix_group_header",
    "matrix_canvas_mm",
    "matrix_cell_label",
    "matrix_hatch_color",
    "matrix_marker_color",
    "matrix_text_color",
    "matrix_value_transform",
    "place_matrix_axes",
]
