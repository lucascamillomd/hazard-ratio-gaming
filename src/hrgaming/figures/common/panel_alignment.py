"""Render-time alignment gate for atomic assets that hold several comparable axes."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PANEL_ALIGNMENT_TOLERANCE_PT = 1.5
"""Largest allowed spread, in points, of a shared edge or size across comparable axes."""

_EDGES = ("left", "right", "top", "bottom", "width", "height")


def require_matplotlib_panel_alignment(
    axes: Sequence[Axes],
    *,
    share: Collection[str],
    tolerance_pt: float = PANEL_ALIGNMENT_TOLERANCE_PT,
) -> None:
    """Raise unless comparable axes share the declared edges and sizes on the final canvas.

    The function measures each axes' final position in physical points, so call it after
    the drawer has placed every axes. It compares the declared edges ("left", "right",
    "top", "bottom") and sizes ("width", "height") across the group.

    Args:
        axes: The comparable axes of one asset, at least two.
        share: The edges and sizes the group must share.
        tolerance_pt: Largest allowed spread of each shared quantity, in points.

    Raises:
        ValueError: If fewer than two axes are given, an edge name is unknown, or any
            shared quantity spreads by more than ``tolerance_pt``.
    """
    if len(axes) < 2:
        raise ValueError("panel alignment needs at least two comparable axes")
    unknown = sorted(set(share) - set(_EDGES))
    if unknown or not share:
        raise ValueError(f"unknown or empty panel alignment edges: {unknown or list(share)}")
    figure = axes[0].get_figure(root=True)
    if figure is None:
        raise ValueError("panel alignment needs axes placed on a figure")
    width_in, height_in = figure.get_size_inches()
    measured: dict[str, list[float]] = {edge: [] for edge in share}
    for ax in axes:
        box = ax.get_position()
        values = {
            "left": box.x0 * width_in * 72.0,
            "right": box.x1 * width_in * 72.0,
            "bottom": box.y0 * height_in * 72.0,
            "top": box.y1 * height_in * 72.0,
            "width": box.width * width_in * 72.0,
            "height": box.height * height_in * 72.0,
        }
        for edge in share:
            measured[edge].append(values[edge])
    failures = [
        f"{edge} spreads by {max(values) - min(values):.1f} pt"
        for edge, values in measured.items()
        if max(values) - min(values) > tolerance_pt
    ]
    if failures:
        raise ValueError(f"panel alignment exceeds {tolerance_pt} pt: " + "; ".join(failures))
