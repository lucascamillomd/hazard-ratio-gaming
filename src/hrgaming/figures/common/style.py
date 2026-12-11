"""Matplotlib type sizes, fonts and style defaults for publication figures."""

from __future__ import annotations

import re
from collections.abc import MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import matplotlib as mpl
from matplotlib import _mathtext, font_manager

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.text import Text

FONT_FAMILY = "sans-serif"
"""Declared font family for every exported figure asset."""

FONT_DIR = Path(__file__).resolve().parent / "fonts"
"""Directory of the vendored fonts, which this module registers with Matplotlib on import."""


_VENDORED_FACES: dict[str, tuple[str, str]] = {
    "LiberationSans-Regular.ttf": ("normal", "normal"),
    "LiberationSans-Bold.ttf": ("bold", "normal"),
    "LiberationSans-Italic.ttf": ("normal", "italic"),
    "LiberationSans-BoldItalic.ttf": ("bold", "italic"),
}
"""The four vendored faces and the weight/style each one serves."""


def _register_vendored_fonts() -> str | None:
    """Register the vendored faces so they win resolution over any system copy.

    The function builds each entry and inserts it at the front of Matplotlib's font list
    instead of appending it with ``addfont``. ``findfont`` keeps the first best-scoring
    entry (a test checks this in both directions), so an appended entry would lose to a
    system font of the same name. Most Linux and CI images ship ``fonts-liberation``, and
    using that copy of Liberation Sans would change the rendered bytes when the repository
    fallback is in use.

    The family keeps its real name. The vendored files are unmodified and the licence
    carries a Reserved Font Name clause for "Liberation", so aliasing them to a private
    family would mislead readers of the exported SVG and fall outside what the licence
    permits for a renamed distribution.

    Returns:
        str | None: The registered family name, or ``None`` if no face was found.
    """
    family: str | None = None
    for filename, (weight, style) in _VENDORED_FACES.items():
        path = FONT_DIR / filename
        if not path.is_file():
            continue
        name = font_manager.FontProperties(fname=str(path)).get_name()
        font_manager.fontManager.ttflist.insert(
            0,
            # size="scalable" changes the font score. FontEntry defaults to "medium",
            # which findfont penalises by 1.0, while entries parsed by addfont record
            # "scalable" and score 0.0. Without it a system copy would outrank this entry
            # wherever it is inserted, and only on the Linux images the vendored fonts are for.
            font_manager.FontEntry(
                fname=str(path),
                name=name,
                size="scalable",
                weight=weight,
                style=style,
            ),
        )
        family = family or name
    # addfont() clears this cache, but a direct change to ttflist does not. Without the
    # call, a lookup made before this module was imported (by Matplotlib's own start-up
    # or by any library that used the family first) stays cached and keeps pointing at
    # the system copy, which undoes the front insertion.
    font_manager.fontManager._findfont_cached.cache_clear()  # ty: ignore[unresolved-attribute]
    return family


VENDORED_FAMILY = _register_vendored_fonts()
"""Family name of the vendored faces, or ``None`` when the directory is empty."""

FONT_STACK = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
"""Declared sans-serif preference order, most preferred first.

The manuscript figures are set in Arial, so Arial comes first. Helvetica and the vendored
Liberation Sans are explicit fallbacks, but neither is byte-equivalent to Arial, so an
exact rebuild of the committed figures needs a compatible Arial installation. The output
verifier calls :func:`arial_font_substitution` and stops before a rebuild or comparison
when another face would be used. ``docs/FIGURE_CONTRACT.md`` records this dependency.

The stack is a constant because two places apply it, :func:`apply_publication_style` when
the figure is drawn and ``common/export.py`` at ``savefig`` time. ``finalize_part``
releases the drawing-time ``rc_context`` before ``export_part`` runs, so a stack applied
only at draw time would not reach the writer, and every asset would be written in
Matplotlib's default DejaVu Sans. Both places must read this one tuple.
"""

MATHTEXT_RC: dict[str, Any] = {
    "text.usetex": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial:italic",
    "mathtext.fallback": "stixsans",
    "mathtext.default": "normal",
}
"""Mathtext settings that typeset formulas TeX-style in the figure face.

The custom fontset draws mathematics in Arial, so formulas match the surrounding labels.
STIX Sans supplies only the glyphs Arial lacks, such as radicals. The calligraphic slot is
Arial italic only so that the fontset never searches for an absent cursive face. Setting
``mathtext.default`` to ``normal`` follows the TeX convention, in which letters are italic
and digits, punctuation and Greek capitals are upright. External LaTeX is off because it
adds an unpinned system dependency and turns formula text into non-editable SVG paths.
The drawing and saving contexts both apply these settings together with
:data:`FONT_STACK`.
"""

TEXT_PT = 6.0
"""Upper type tier, in points, for panel titles, axis labels and diagram labels."""

TICK_LABEL_PT = 5.5
"""Lower type tier, in points, for plain tick labels, keys, direct labels and annotations.

The publication rcParams and
:func:`~hrgaming.figures.common.axis_contract.tick_label_size` both read the plain tick
size from here. Nature asks for 5-7 pt lettering at final size, and the 6 and 5.5 pt tiers
keep dense composites compact.
"""

PANEL_LETTER_PT = 8.0
"""Bold lower-case panel letter, added at page composition (Nature: 8 pt bold)."""

TITLE_PAD_PT = 2.5
"""Gap, in points, between a standalone title and the top of its plot area."""

SCRIPT_GLYPH_PT = 5.0
"""Minimum exponent and subscript size, in points, set by Nature's 5 pt floor."""

MATH_SCRIPT_SHRINK = 0.84
"""Size of a mathtext sub- or superscript relative to its parent.

Setting scripts at 0.84 of the 6 pt upper tier gives 5.04 pt, above Nature's 5 pt floor.
This module writes the value into Matplotlib's mathtext layout once, on import.
"""
_mathtext.SHRINK_FACTOR = MATH_SCRIPT_SHRINK

MATH_SCRIPT_PARENT_PT = TEXT_PT
"""Smallest font size, in points, of text that contains a mathtext sub- or superscript.

Mathtext renders scripts at :data:`MATH_SCRIPT_SHRINK` times their parent size, so the 6 pt
upper tier gives 5.04 pt scripts, above :data:`SCRIPT_GLYPH_PT`. :func:`audit_part_figure`
enforces this floor. Power tick labels are exempt because they draw separate 5.5 pt base
and 5 pt exponent text runs.
"""
SCRIPTED_MATHTEXT = re.compile(r"\$[^$]*[\^_][^$]*\$")
"""Pattern of a mathtext span with a sub- or superscript, held to :data:`MATH_SCRIPT_PARENT_PT`."""


def arial_font_substitution() -> str | None:
    """Report whether Matplotlib will render with something other than Arial.

    Arial comes from the operating system, and its releases differ in outlines and
    metrics. The check therefore confirms the requested family before committed outputs
    are overwritten, and it treats any fallback as a result that cannot be compared with
    them. A metrically compatible Liberation Sans face stays available for interactive
    rendering.

    The function lives in this package, not in the verification script, because this
    package holds every Matplotlib dependency in the repository.
    ``tests/test_figure_repository_contract.py`` enforces that rule.

    Returns:
        str | None: A message naming what resolved instead, or ``None`` when Arial is what
        Matplotlib will use.
    """
    resolved = Path(font_manager.findfont(font_manager.FontProperties(family=list(FONT_STACK))))
    resolved_family = font_manager.FontProperties(fname=str(resolved)).get_name()
    if resolved_family == "Arial":
        return None
    return (
        "the requested Arial figure font is unavailable "
        f"(Matplotlib resolved {resolved_family!r} at {resolved}), so the committed "
        "vector and raster goldens cannot be compared: a substituted family changes text "
        "coordinates and glyph pixels. Install a compatible Arial build or render only "
        "for inspection."
    )


def apply_publication_style() -> None:
    """Apply compact typography and clean, open-axis publication defaults.

    The defaults are two regular type tiers (:data:`TEXT_PT` for titles and axis labels,
    :data:`TICK_LABEL_PT` for ticks and keys), 0.5 pt open spines, short outward ticks
    and compact frameless keys. The value grid is not set here, because only
    :func:`~hrgaming.figures.common.encodings.value_grid` draws it.
    """
    settings: dict[str, Any] = {
        "font.family": FONT_FAMILY,
        "font.sans-serif": list(FONT_STACK),
        **MATHTEXT_RC,
        "font.size": TICK_LABEL_PT,
        "text.color": "black",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "axes.labelsize": TEXT_PT,
        "axes.titlesize": TEXT_PT,
        "axes.titleweight": "normal",
        "axes.titlepad": TITLE_PAD_PT,
        "axes.labelpad": 1.5,
        "axes.linewidth": 0.5,
        "axes.grid": False,
        "xtick.color": "black",
        "xtick.labelsize": TICK_LABEL_PT,
        "ytick.color": "black",
        "ytick.labelsize": TICK_LABEL_PT,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "xtick.minor.size": 1.0,
        "ytick.minor.size": 1.0,
        "xtick.minor.width": 0.3,
        "ytick.minor.width": 0.3,
        "legend.fontsize": TICK_LABEL_PT,
        "legend.title_fontsize": TICK_LABEL_PT,
        "legend.labelcolor": "black",
        "legend.facecolor": "white",
        "legend.edgecolor": "black",
        "legend.handlelength": 0.8,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "hrgaming-v1",
        "pdf.fonttype": 42,
        "pdf.compression": 0,
    }
    parameters = cast(MutableMapping[str, Any], mpl.rcParams)
    parameters.update(settings)


def panel_letter(ax: Axes, label: str, *, x: float = -0.12, y: float = 1.05) -> Text:
    """Add and return an 8 pt bold panel letter in axes coordinates.

    Args:
        ax: Axes receiving the panel letter.
        label: Letter or short label to display.
        x: Horizontal location in axes coordinates.
        y: Vertical location in axes coordinates.

    Returns:
        The created Matplotlib text artist.
    """
    return ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LETTER_PT,
        fontweight="bold",
        ha="left",
        va="top",
    )
