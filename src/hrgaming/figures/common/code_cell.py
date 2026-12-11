"""Fixed-size pseudocode cells with editable text, shared by the robust-HR illustrations."""

from __future__ import annotations

import re
from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextToPath

from hrgaming.figures.common.style import TICK_LABEL_PT

CODE_FONT = "DejaVu Sans Mono"
"""Monospace TrueType face bundled with Matplotlib, which the PDF exporter embeds."""
CODE_COLORS = {
    "ink": "#263642",
    "keyword": "#70449A",
    "function": "#006D8F",
    "number": "#955500",
    "comment": "#666666",
    "string": "#16745B",
}
_TOKEN = re.compile(r"#.*$|\"[^\"]*\"|\b(?:for|in)\b|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*(?=\()")
_FUNCTIONS = frozenset(("arange", "quantreg", "interp", "sort", "clip", "sqrt", "cox", "exp", "Q"))


def draw_code_cell(
    ax: Axes,
    lines: Sequence[str],
    *,
    bounds: tuple[float, float, float, float] = (0.02, 0.02, 0.96, 0.96),
    padding_mm: float = 1.5,
    pitch_mm: float = 3.5,
    gid: str = "code",
) -> None:
    """Draw a notebook-style code cell in axes fractions, each token as editable 5.5 pt text."""
    x, y, width, height = bounds
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("code cell requires a root figure")
    box = ax.get_position()
    width_mm = fig.get_figwidth() * 25.4 * box.width
    height_mm = fig.get_figheight() * 25.4 * box.height
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=0.025",
            transform=ax.transAxes,
            facecolor="#F2F4F6",
            edgecolor="#D7DEE3",
            linewidth=0.6,
            gid=f"{gid}:cell",
        )
    )
    prop = FontProperties(family=[CODE_FONT, "Menlo", "monospace"], size=TICK_LABEL_PT)
    char_mm = TextToPath().get_text_width_height_descent("M", prop, False)[0] * 25.4 / 72
    for index, line in enumerate(lines):
        top = y + height - (padding_mm + index * pitch_mm) / height_mm
        cursor = 0
        spans = []
        for match in _TOKEN.finditer(line):
            if match.start() > cursor:
                spans.append((cursor, line[cursor : match.start()], "ink"))
            token = match.group()
            kind = (
                "comment"
                if token.startswith("#")
                else "string"
                if token.startswith('"')
                else "keyword"
                if token in ("for", "in")
                else "function"
                if token in _FUNCTIONS
                else "number"
            )
            spans.append((match.start(), token, kind))
            cursor = match.end()
        if cursor < len(line):
            spans.append((cursor, line[cursor:], "ink"))
        for start, text, kind in spans:
            if text.strip():
                ax.text(
                    x + (padding_mm + start * char_mm) / width_mm,
                    top,
                    text,
                    transform=ax.transAxes,
                    fontproperties=prop,
                    color=CODE_COLORS[kind],
                    va="top",
                    ha="left",
                    parse_math=False,
                    gid=f"{gid}:line:{index}:{start}",
                )
    ax.figure.__dict__["_hrgaming_code_lines"] = tuple(lines)
