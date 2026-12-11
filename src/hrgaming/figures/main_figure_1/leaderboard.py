"""Vector redrawing of the Biomarkers of Aging Challenge leaderboard table on Synapse.

The panel reproduces the layout of the public Synapse table view (project bar, tab row,
breadcrumb, title card, item bar and table) from shapes and live text; it is not a
screenshot. Its four rows are the top entries by ``hr`` of table ``syn61832897``, read
verbatim from the package data file beside the icons.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from hrgaming.figures.common.diagram import figure_size_mm, millimetre_axes
from hrgaming.figures.common.style import SCRIPT_GLYPH_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes

LEADERBOARD_ROWS_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "leaderboard" / "mf1_challenge_leaderboard.csv"
)
AUTHOR_ENTRIES_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "leaderboard"
    / "mf1_challenge_author_entries.csv"
)
LEADERBOARD_COLUMNS = ("id", "name", "createdOn", "createdBy", "hr", "pval")
AUTHOR_ENTRIES_COLUMNS = (
    "author",
    "submission_id",
    "created_on_utc",
    "hr",
    "pval",
    "status",
    "submission_status",
)
PROJECT_NAME = "biomarkers-of-aging-challenge-2024"
TABLE_NAME = "Mortality Prediction Methylation"
TABLE_SYN_ID = "syn61832897"
TABLE_ITEM_COUNT = 282
UI_TEXT_PT = SCRIPT_GLYPH_PT
"""Interface text size, at the 5 pt floor so that the six columns fit the narrow panel."""

_GREY = "#666666"
_LINK = "#395979"
_HEADER_BAR = "#395979"
_RAIL = "#223A52"
_CARD = "#E9EDF3"
_ITEM_BAR = "#F1F3F5"
_STRIPE = "#F9F9F9"
_RULE = "#DDE1E6"
_NAME_CHARACTERS = 11
"""Characters of a file name shown before the ellipsis, as in the narrow Synapse column."""

_FRAME_LEFT_MM = 5.2
"""Left edge of the interface frame, clearing the 8 pt bold panel-letter slot."""
_FRAME_TOP_MM = 1.5
"""Top edge of the interface frame, aligned with panel letter ``a``."""
_FRAME_WIDTH_MM = 70.0
"""Width of the interface frame, matching the six Synapse columns."""
_RAIL_MM = 3.0
_COLUMN_X_MM = (1.2, 9.2, 22.2, 32.4, 49.2, 58.6)
"""Left edge of each column's text, from the left edge of the content area."""


def read_leaderboard_rows(path: Path = LEADERBOARD_ROWS_PATH) -> tuple[dict[str, str], ...]:
    """Return the leaderboard rows as written, after checking their columns and order."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != LEADERBOARD_COLUMNS:
            raise ValueError("leaderboard rows must have exactly the Synapse table columns")
        rows = tuple(reader)
    if not rows:
        raise ValueError("leaderboard panel requires at least one row")
    ratios = [float(row["hr"]) for row in rows]
    if ratios != sorted(ratios, reverse=True):
        raise ValueError("leaderboard rows must be sorted by hr, descending")
    return rows


def read_leaderboard_author_entries(path: Path = AUTHOR_ENTRIES_PATH) -> pd.DataFrame:
    """Return the frozen Synapse author-entry table after checking its schema and counts."""
    frame = pd.read_csv(path)
    if tuple(frame.columns) != AUTHOR_ENTRIES_COLUMNS:
        raise ValueError("leaderboard author entries must have the exact Synapse columns")
    if frame.empty or frame["submission_id"].duplicated().any():
        raise ValueError("leaderboard author entries must be nonempty with unique submission_id")
    if set(frame["author"]) != {"J.R.", "L.P.D.L.C."}:
        raise ValueError("leaderboard author entries must contain exactly J.R. and L.P.D.L.C.")
    scored = frame.dropna(subset=["hr"])
    hrs = scored["hr"].to_numpy(dtype=float)
    if scored.empty or not np.isfinite(hrs).all() or (hrs <= 0.0).any():
        raise ValueError("scored leaderboard author entries must have positive finite HRs")
    return frame


def _truncate(name: str) -> str:
    return (
        name
        if len(name) <= _NAME_CHARACTERS
        else name[:_NAME_CHARACTERS] + "\N{HORIZONTAL ELLIPSIS}"
    )


def draw_challenge_leaderboard(ax: Axes, rows: tuple[dict[str, str], ...]) -> None:
    """Draw the Synapse table view of the challenge leaderboard on a full-canvas axes."""
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("axes must belong to a figure")
    width_mm, height_mm = figure_size_mm(fig)
    millimetre_axes(ax, width_mm, height_mm)
    ax.set_axis_off()

    def rect(left, top, width, height, color, gid, zorder=1.0, edge="none", lw=0.0):
        ax.add_patch(
            Rectangle(
                (left, top),
                width,
                height,
                facecolor=color,
                edgecolor=edge,
                linewidth=lw,
                zorder=zorder,
                gid=gid,
            )
        )

    def text(x, y, string, *, color=_GREY, weight="normal", size=UI_TEXT_PT, ha="left", gid):
        return ax.text(
            x,
            y,
            string,
            color=color,
            fontweight=weight,
            fontsize=size,
            ha=ha,
            va="center_baseline",
            zorder=4,
            gid=gid,
            parse_math=False,
        )

    left, top = _FRAME_LEFT_MM, _FRAME_TOP_MM
    frame_width = _FRAME_WIDTH_MM
    row_height = 3.7
    header_height, tabs_height, crumb_height, card_height, bar_height = 4.4, 3.8, 3.4, 6.8, 4.0
    content_left = left + _RAIL_MM
    content_width = frame_width - _RAIL_MM
    inner_left = content_left + 1.0
    inner_width = content_width - 2.0
    table_top = (
        top + header_height + tabs_height + crumb_height + card_height + 1.2 + bar_height + 0.8
    )
    frame_height = table_top + row_height * (len(rows) + 1) + 1.2 - top

    # Left rail and project bar.
    rect(left, top, _RAIL_MM, frame_height, _RAIL, "ui:rail", zorder=2)
    for index, offset in enumerate((2.3, 8.2)):
        ax.plot(
            [left + 0.5 * _RAIL_MM],
            [top + offset],
            ls="none",
            marker=("o", "s")[index],
            markersize=2.2,
            markerfacecolor="none",
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=3,
            gid="ui:rail-icon",
        )
    rect(content_left, top, content_width, header_height, _HEADER_BAR, "ui:project-bar")
    text(
        inner_left,
        top + 0.5 * header_height,
        PROJECT_NAME,
        color="white",
        weight="bold",
        size=UI_TEXT_PT + 0.5,
        gid="ui:project",
    )

    # Tab row, with the active tab underlined.
    tabs_y = top + header_height + 0.5 * tabs_height
    cursor = inner_left
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # ty: ignore[unresolved-attribute]
    to_mm = 25.4 / fig.dpi
    for tab in ("Wiki", "Files", "Tables", "Discussion"):
        active = tab == "Tables"
        label = text(cursor, tabs_y, tab, color="#222222" if active else _GREY, gid=f"ui:tab:{tab}")
        tab_width = label.get_window_extent(renderer).width * to_mm
        if active:
            ax.plot(
                [cursor - 0.4, cursor + tab_width + 0.4],
                [tabs_y + 1.5] * 2,
                color=_LINK,
                lw=0.8,
                solid_capstyle="butt",
                zorder=3,
                gid="ui:tab-active",
            )
        cursor += tab_width + 3.0
    ax.plot(
        [content_left, content_left + content_width],
        [top + header_height + tabs_height] * 2,
        color=_RULE,
        lw=0.4,
        zorder=2,
        gid="ui:tab-rule",
    )

    # Breadcrumb and title card.
    crumb_y = top + header_height + tabs_height + 0.5 * crumb_height + 0.2
    text(inner_left, crumb_y, f"Tables  /  {TABLE_NAME}", gid="ui:breadcrumb")
    card_top = top + header_height + tabs_height + crumb_height
    rect(inner_left, card_top, inner_width, card_height, _CARD, "ui:title-card")
    icon = 4.2
    icon_left, icon_top = inner_left + 1.2, card_top + 0.5 * (card_height - icon)
    rect(icon_left, icon_top, icon, icon, _LINK, "ui:table-icon", zorder=2)
    for fraction in (0.34, 0.5, 0.66):
        ax.plot(
            [icon_left + 1.0, icon_left + icon - 1.0],
            [icon_top + fraction * icon] * 2,
            color="white",
            lw=0.5,
            zorder=3,
            gid="ui:table-icon-line",
        )
    text(
        icon_left + icon + 1.4,
        card_top + 2.6,
        TABLE_NAME,
        color="#222222",
        weight="bold",
        size=UI_TEXT_PT + 1.0,
        gid="ui:table-name",
    )
    text(icon_left + icon + 1.4, card_top + 5.2, TABLE_SYN_ID, gid="ui:syn-id")

    # Item bar with the row count and a few toolbar glyphs.
    bar_top = card_top + card_height + 1.2
    rect(inner_left, bar_top, inner_width, bar_height, _ITEM_BAR, "ui:item-bar")
    text(
        inner_left + 1.2,
        bar_top + 0.5 * bar_height,
        f"ITEMS ({TABLE_ITEM_COUNT})",
        color=_LINK,
        weight="bold",
        size=UI_TEXT_PT + 0.5,
        gid="ui:item-count",
    )
    for index in range(4):
        ax.plot(
            [inner_left + inner_width - 1.8 - 2.6 * index],
            [bar_top + 0.5 * bar_height],
            ls="none",
            marker=("s", "v", "o", "s")[index],
            markersize=2.0,
            markerfacecolor="none",
            markeredgecolor=_LINK,
            markeredgewidth=0.5,
            zorder=3,
            gid="ui:toolbar-icon",
        )

    # Table with bold grey headers, striped rows and bold underlined user links.
    header_y = table_top + 0.5 * row_height
    for column, x in zip(LEADERBOARD_COLUMNS, _COLUMN_X_MM, strict=True):
        text(inner_left + x - 1.2, header_y, column, weight="bold", gid=f"ui:column:{column}")
    # hr is the sort column, so a small descending-sort mark follows its header.
    ax.plot(
        [inner_left + _COLUMN_X_MM[4] + 2.0],
        [header_y],
        ls="none",
        marker="v",
        markersize=2.0,
        color=_GREY,
        zorder=3,
        gid="ui:sort-descending",
    )
    ax.plot(
        [inner_left, inner_left + inner_width],
        [table_top + row_height] * 2,
        color=_RULE,
        lw=0.4,
        zorder=2,
        gid="ui:header-rule",
    )
    fig.canvas.draw()
    for index, row in enumerate(rows):
        row_top = table_top + row_height * (index + 1)
        if index % 2 == 0:
            rect(inner_left, row_top, inner_width, row_height, _STRIPE, "ui:row-stripe", zorder=0.8)
        y = row_top + 0.5 * row_height
        for column, x in zip(LEADERBOARD_COLUMNS, _COLUMN_X_MM, strict=True):
            value = _truncate(row[column]) if column == "name" else row[column]
            link = column == "createdBy"
            cell = text(
                inner_left + x - 1.2,
                y,
                value,
                color=_LINK if link else _GREY,
                weight="bold" if link else "normal",
                gid=f"ui:cell:{column}",
            )
            if link:
                extent = cell.get_window_extent(renderer)
                x0 = inner_left + x - 1.2
                ax.plot(
                    [x0, x0 + extent.width * to_mm],
                    [y + 0.85] * 2,
                    color=_LINK,
                    lw=0.4,
                    solid_capstyle="butt",
                    zorder=4,
                    gid="ui:link-underline",
                )
    rect(left, top, frame_width, frame_height, "none", "ui:frame", zorder=5, edge="#C9D0D8", lw=0.5)
    fig.__dict__["_hrgaming_min_text_pt"] = UI_TEXT_PT
    fig.__dict__["_hrgaming_leaderboard_rows"] = rows
