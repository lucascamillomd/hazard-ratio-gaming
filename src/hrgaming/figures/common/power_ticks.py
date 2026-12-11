"""Editable power-of-ten labels with a 5.5 pt base and a separately sized 5 pt exponent."""

from __future__ import annotations

import re

from matplotlib.text import Text
from matplotlib.transforms import Bbox, IdentityTransform

from hrgaming.figures.common.style import SCRIPT_GLYPH_PT, TICK_LABEL_PT

_POWER = re.compile(
    r"^\$(?P<prefix>(?:P\s*[=<]\s*|<)?(?:[0-9.]+\s*\\times\s*)?)"
    r"10\^\{(?P<exponent>[+\-\u2212]?\d+)\}\$$"
)


class PowerTickText(Text):
    """Keep the formatter's label text but draw it as two ordinary, selectable text runs.

    Mathtext sets scripts at :data:`~hrgaming.figures.common.style.MATH_SCRIPT_SHRINK`
    (0.84) of the parent size, which would put the exponent of a 5.5 pt label at 4.62 pt,
    below the 5 pt floor. Two native Text runs avoid that shrink without changing
    equations or other mathtext in the figure. The bounds include the raised exponent,
    so axis layout and the collision QA account for it.
    """

    @property
    def native_power(self) -> bool:
        """Return whether the label is drawn as a base run and a separately sized exponent run."""
        return _POWER.fullmatch(self.get_text()) is not None

    def _power_parts(self, renderer):
        figure = self.get_figure()
        if figure is None:
            return None
        match = _POWER.fullmatch(self.get_text())
        if match is None:
            return None
        if self.get_rotation() != 0:
            raise ValueError("power tick labels require zero rotation")
        base = match["prefix"].replace(r"\times", "\N{MULTIPLICATION SIGN}") + "10"
        # A leading P is the P-value symbol, set in italic like any statistical symbol.
        symbol = "P" if base.startswith("P") else ""
        base = base[len(symbol) :]
        exponent = match["exponent"].replace("-", "\N{MINUS SIGN}")
        base_font = self.get_fontproperties().copy()
        base_font.set_size(TICK_LABEL_PT)
        symbol_font = base_font.copy()
        symbol_font.set_style("italic")
        exponent_font = base_font.copy()
        exponent_font.set_size(SCRIPT_GLYPH_PT)
        sw = renderer.get_text_width_height_descent(symbol, symbol_font, False)[0] if symbol else 0
        bw, bh, bd = renderer.get_text_width_height_descent(base, base_font, False)
        ew, eh, ed = renderer.get_text_width_height_descent(exponent, exponent_font, False)
        gap, rise = renderer.points_to_pixels(0.25), renderer.points_to_pixels(2.15)
        width = sw + bw + gap + ew
        bottom, top = min(-bd, rise - ed), max(bh - bd, rise + eh - ed)
        x, y = self.get_transform().transform(self.get_position())
        x -= {"left": 0, "center": width / 2, "right": width}[self.get_horizontalalignment()]
        va = self.get_verticalalignment()
        y -= {
            "baseline": 0,
            "bottom": bottom,
            "top": top,
            "center": (top + bottom) / 2,
            "center_baseline": (top + bottom) / 2,
        }[va]
        children = []
        for text, px, py, font in (
            (symbol, x, y, symbol_font),
            (base, x + sw, y, base_font),
            (exponent, x + sw + bw + gap, y + rise, exponent_font),
        ):
            if not text:
                continue
            child = Text(
                px,
                py,
                text,
                transform=IdentityTransform(),
                ha="left",
                va="baseline",
                fontproperties=font,
                color=self.get_color(),
                alpha=self.get_alpha(),
            )
            child.set_figure(figure)
            children.append(child)
        return children, Bbox.from_extents(x, y + bottom, x + width, y + top)

    def draw(self, renderer):
        """Draw a power label as two native text runs and any other label unchanged."""
        if not self.get_visible():
            return
        parts = self._power_parts(renderer)
        if parts is None:
            super().draw(renderer)
        else:
            gid = self.get_gid()
            if gid is not None:
                renderer.open_group("text", gid=gid)
            try:
                for child in parts[0]:
                    child.draw(renderer)
            finally:
                if gid is not None:
                    renderer.close_group("text")
        self.stale = False

    def get_window_extent(self, renderer=None, dpi=None):
        """Return the complete base-plus-exponent bounds for layout and QA."""
        if renderer is None:
            figure = self.get_figure(root=True)
            get_renderer = (
                getattr(figure.canvas, "get_renderer", None) if figure is not None else None
            )
            renderer = get_renderer() if callable(get_renderer) else None
        if renderer is not None:
            parts = self._power_parts(renderer)
            if parts is not None:
                return parts[1]
        return super().get_window_extent(renderer, dpi)


def install_power_ticks(fig) -> None:
    """Replace every tick label and power-valued text in the figure with :class:`PowerTickText`."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                for name in ("label1", "label2"):
                    original = getattr(tick, name)
                    if isinstance(original, PowerTickText):
                        continue
                    label = PowerTickText(*original.get_position(), original.get_text())
                    label.update_from(original)
                    label.set_gid(original.get_gid())
                    label.set_figure(original.get_figure())
                    label.axes = original.axes
                    label.set_fontsize(TICK_LABEL_PT)
                    setattr(tick, name, label)

    # Scientific values in other text use the same 5.5/5 pt runs as power ticks. The
    # replacement keeps the original label text and gid for the editable exports.
    for original in list(fig.findobj(Text)):
        if type(original) is not Text or not _POWER.fullmatch(original.get_text()):
            continue
        label = PowerTickText(*original.get_position(), original.get_text())
        label.update_from(original)
        label.set_gid(original.get_gid())
        label.set_fontsize(TICK_LABEL_PT)
        label.set_figure(fig)
        ax = original.axes
        original.remove()
        if ax is None:
            fig.add_artist(label)
        else:
            ax.add_artist(label)
