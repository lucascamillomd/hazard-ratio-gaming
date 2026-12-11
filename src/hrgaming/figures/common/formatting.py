"""Shared formatting helpers for manuscript figures."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

import numpy as np
from matplotlib.textpath import text_to_path
from matplotlib.transforms import (
    Affine2D,
    BboxTransformTo,
    ScaledTranslation,
    blended_transform_factory,
)

from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from hrgaming.configuration import RobustHrConfig

PANEL_TITLE_INSET_MM = 4.2
"""Distance of a panel title from the left edge of its canvas, leaving room for the letter."""
PANEL_TITLE_BASELINE_MM = 2.6
"""Distance of a panel title's first baseline below the top edge of its canvas."""
PANEL_TITLE_BAND_MM = 5.0
"""Canvas band reserved under the top edge for the panel letter and title."""
CARD_TITLE_INSET_MM = 3.0
"""Left inset of schematic content on a full-canvas card."""
CARD_TITLE_TOP_MM = 1.2
"""Default ``top_mm`` of :func:`card_title`, which checks it but does not place by it."""

SIGNIFICANCE_MARKER_COLOR = "#000000"
"""Marker colour on a cell with dark text, the same colour as the value beside it."""
SIGNIFICANCE_MARKER_FONTSIZE = TICK_LABEL_PT
"""Marker size, in points, equal to the 5.5 pt cell value it sits beside (regular weight)."""
SIGNIFICANCE_P_MARKER = "*"
SIGNIFICANCE_Q_MARKER = "\N{DAGGER}"

_DATASET_LABELS = {
    "NHANES_DNAM": "NHANES DNAm",
    "NHANES_III": "NHANES III",
    "NHANES_IV": "NHANES IV",
    "MGH_COVID19": "MGH COVID-19",
    "TCGA-NORMAL": "TCGA normal",
    "MESA_PROTEOME_T2D": "MESA proteomics, T2D",
    "MESA_PROTEOME_AF": "MESA proteomics, AF",
    "MESA_RNA_T2D": "MESA RNA-seq, T2D",
}
_CLOCK_LABELS = {
    "altumage": "AltumAge",
    "pchorvath2013": "PCHorvath2013",
    "pcphenoage": "PCPhenoAge",
    "grimage2": "GrimAge2",
    "systemsage": "SystemsAge",
    "dunedinpace": "DunedinPACE",
    "cpgptgrimage3": "CpGPTGrimAge3",
    "horvath2013": "Horvath2013",
    "dnamphenoage": "DNAmPhenoAge",
    "dunedinpoam": "DunedinPoAm",
    "tage_mortality": "tAge mortality",
    "tage_chronoage": "tAge chronological",
    "pasta_reg": "Pasta-REG",
    "pasta": "Pasta",
    "phenoage": "PhenoAge",
    "kdm": "KDM",
    "hd": "HD",
    "linage2": "LinAge2",
    "organage_conventional": "OrganAge (conventional)",
    "organage_conventional_mortality": "OrganAge mortality (conventional)",
    "organage_organismal": "OrganAge (organismal)",
    "organage_organismal_mortality": "OrganAge mortality (organismal)",
}


def panel_title(ax: Axes, title: str, *, baseline_mm: float | None = None) -> Text:
    """Draw a bold sentence-case panel title in the canvas's top-left corner.

    The title starts ``PANEL_TITLE_INSET_MM`` from the left edge of the canvas, leaving
    the slot before it for the bold panel letter that page composition adds on the same
    baseline, which it reads from the exported PDF. With
    ``baseline_mm`` unset the baseline is ``PANEL_TITLE_BASELINE_MM`` below the canvas
    top, and a value moves it. A multi-line title keeps its first line on that baseline.

    Raises:
        ValueError: If ``ax`` belongs to no figure.
    """
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("panel title axes must belong to a figure")
    baseline = PANEL_TITLE_BASELINE_MM if baseline_mm is None else float(baseline_mm)
    # Matplotlib anchors a multi-line text's "baseline" at its last line, so a multi-line
    # title is anchored at its top instead, one ascent above the first baseline.
    multiline = "\n" in title
    drop = baseline - (0.74 * TEXT_PT / 72.0 * 25.4 if multiline else 0.0)
    corner = ScaledTranslation(PANEL_TITLE_INSET_MM / 25.4, -drop / 25.4, fig.dpi_scale_trans)
    return fig.text(
        0.0,
        1.0,
        title,
        transform=fig.transFigure + corner,
        ha="left",
        va="top" if multiline else "baseline",
        fontsize=TEXT_PT,
        fontweight="bold",
        linespacing=1.15,
        gid="title:panel",
    )


def quantitative_title(ax: Axes, title: str, show_title: bool) -> None:
    """Draw the bold panel title of a quantitative asset in the canvas's top-left corner.

    Every panel follows one convention: a bold lower-case letter, added at page
    composition, followed on the same line by this bold sentence-case title.
    """
    if show_title:
        panel_title(ax, title)


def card_title(
    ax: Axes,
    title: str,
    show_title: bool,
    *,
    inset_mm: float = CARD_TITLE_INSET_MM,
    top_mm: float = CARD_TITLE_TOP_MM,
) -> Text | None:
    """Draw the bold panel title of a text card or schematic with :func:`panel_title`.

    ``inset_mm`` and ``top_mm`` must be finite and non-negative, but they do not move the
    title, which always sits at the shared panel-title position.

    Returns:
        The title text, or ``None`` when the title is hidden.

    Raises:
        ValueError: If ``ax`` belongs to no figure or an offset is negative or not finite.
    """
    offsets = np.asarray((inset_mm, top_mm), dtype=float)
    if not np.isfinite(offsets).all() or (offsets < 0.0).any():
        raise ValueError(f"card title offsets must be finite and non-negative, not {offsets}")
    if not show_title:
        return None
    return panel_title(ax, title)


def dataset_label(dataset: str) -> str:
    """Return the publication label for a canonical dataset identifier."""
    return _DATASET_LABELS.get(dataset, dataset)


def clock_label(clock: str) -> str:
    """Return the publication label for a canonical clock identifier."""
    return _CLOCK_LABELS.get(clock, clock)


def draw_significance_marker(
    ax: Axes,
    *,
    x: float,
    y: float,
    kind: Literal["p", "q"],
    gid: str,
    color: str = SIGNIFICANCE_MARKER_COLOR,
    inset_mm: float = 0.6,
) -> Text:
    """Draw a small regular-weight significance marker inset from a cell's upper-right corner.

    The inset is physical, so the marker keeps the same distance from the corner on
    every matrix whatever its cell size. Bold is reserved for panel letters.

    Args:
        ax: Matrix axis receiving the marker; its y axis runs downward.
        x: Left edge of the unit-width cell in data coordinates.
        y: Upper edge of the unit-height cell in data coordinates.
        kind: ``"p"`` for a star at nominal significance or ``"q"`` for
            a dagger at multiplicity-adjusted significance.
        gid: Stable artist identifier for audit tests and editable exports.
        color: Marker colour; white keeps contrast on a saturated cell.
        inset_mm: Distance of the marker's right and top edges from the corner.

    Returns:
        The added text marker.
    """
    inset_in = inset_mm / 25.4
    transform = ax.transData + ScaledTranslation(-inset_in, -inset_in, ax.figure.dpi_scale_trans)
    marker = ax.text(
        x + 1.0,
        y,
        SIGNIFICANCE_Q_MARKER if kind == "q" else SIGNIFICANCE_P_MARKER,
        transform=transform,
        ha="right",
        va="top",
        fontsize=SIGNIFICANCE_MARKER_FONTSIZE,
        weight="normal",
        color=color,
        zorder=4,
    )
    marker.set_gid(gid)
    return marker


def draw_state_header_rule(
    ax: Axes,
    *,
    x: float,
    color: str,
    gid: str,
) -> Line2D:
    """Draw the shared 1.2 pt rule beneath one matrix state header.

    The rule carries the state colour, so the header text above it stays neutral.
    """
    transform = ax.get_xaxis_transform() + ScaledTranslation(
        0.0, 2.0 / 72.0, ax.figure.dpi_scale_trans
    )
    rule = ax.plot(
        [x - 0.32, x + 0.32],
        [1.0, 1.0],
        transform=transform,
        color=color,
        lw=1.2,
        clip_on=False,
        gid=gid,
    )[0]
    rule.set_solid_capstyle("round")
    return rule


def draw_grouped_frame_labels(
    ax: Axes,
    frames: Iterable[tuple[str, str]],
    *,
    gid_prefix: str,
    fontsize: float = TICK_LABEL_PT,
    color: str = "#222222",
    gap_mm: float = 1.0,
    cap_mm: float = 0.8,
    tick_pad_pt: float = 2.5,
    single_group: Literal["bracket", "omit"] = "bracket",
) -> tuple[tuple[str, int, int], ...]:
    """Label clocks by row and each contiguous dataset group once, at measured gaps.

    Clock names are right-aligned y tick labels. Each dataset bracket sits ``gap_mm``
    left of the widest clock label, and the dataset names end ``gap_mm`` left of the
    bracket. Every column is placed in physical units from text widths measured with
    unhinted font metrics, which match the vector exports and do not depend on the
    canvas dpi, so the layout never depends on the axes width or on a per-modality
    constant. The full label width left of the axes, in millimetres, is stored as
    ``ax._hrgaming_frame_label_width_mm`` so the caller can size its left margin.
    Clock and dataset labels are regular weight; the bracket carries the grouping.

    Args:
        ax: Matrix axis whose integer y coordinates correspond to ``frames``.
        frames: Ordered ``(dataset, clock)`` row identities.
        gid_prefix: Stable artist identifier prefix for audit tests.
        fontsize: Size of the clock and dataset labels, in points.
        color: Colour of the clock and dataset labels.
        gap_mm: Clearance between the dataset names, the bracket and the clocks.
        cap_mm: Length of the bracket caps, which point toward the clock labels.
        tick_pad_pt: Gap between the clock labels and the matrix, in points.
        single_group: ``"omit"`` draws no dataset name and no bracket when every frame
            belongs to one dataset (the caller names it elsewhere, e.g. in the title);
            ``"bracket"`` always draws them. The groups are recorded either way.

    Returns:
        Contiguous dataset groups as ``(dataset, first_row, last_row)`` tuples.

    Raises:
        ValueError: If no frames are supplied, a dataset occurs in multiple
            noncontiguous groups, or a gap or cap length is not positive.
    """
    ordered = tuple(frames)
    if not ordered:
        raise ValueError("grouped frame labels require at least one frame")
    if not (gap_mm > 0.0 and cap_mm > 0.0 and tick_pad_pt >= 0.0):
        raise ValueError("label gaps and bracket caps must be positive")
    if single_group not in {"bracket", "omit"}:
        raise ValueError(f"single_group must be 'bracket' or 'omit', not {single_group!r}")
    groups: list[tuple[str, int, int]] = []
    start = 0
    for index in range(1, len(ordered) + 1):
        if index == len(ordered) or ordered[index][0] != ordered[start][0]:
            groups.append((ordered[start][0], start, index - 1))
            start = index
    datasets = [dataset for dataset, _, _ in groups]
    if len(datasets) != len(set(datasets)):
        raise ValueError("dataset rows must form one contiguous group")

    fig = ax.figure
    ax.set_yticks(range(len(ordered)), [clock_label(clock) for _, clock in ordered])
    ax.tick_params(axis="y", length=0, pad=tick_pad_pt, labelsize=fontsize, labelcolor=color)
    clock_ticks = ax.get_yticklabels()
    for tick, (dataset, clock) in zip(clock_ticks, ordered, strict=True):
        tick.set_gid(f"{gid_prefix}:clock:{dataset}:{clock}")
        tick.set_color(color)

    def width_pt(text: Text) -> float:
        width, _, _ = text_to_path.get_text_width_height_descent(
            text.get_text(), text.get_fontproperties(), ismath=False
        )
        return width

    clock_width = max(width_pt(tick) for tick in clock_ticks)
    if single_group == "omit" and len(groups) == 1:
        label_width_pt = tick_pad_pt + clock_width
        ax._hrgaming_frame_label_width_mm = label_width_pt / 72.0 * 25.4  # ty: ignore[unresolved-attribute]
        ax._hrgaming_dataset_groups = tuple(groups)  # ty: ignore[unresolved-attribute]
        return tuple(groups)
    # x is in points from the axes' left edge and y in data rows, so the label columns
    # keep their physical size and follow the axes when the margins or export dpi change.
    points_from_axes_left = (
        Affine2D().scale(1.0 / 72.0)
        + fig.dpi_scale_trans
        + ScaledTranslation(0.0, 0.0, BboxTransformTo(ax.bbox))
    )
    transform = blended_transform_factory(points_from_axes_left, ax.transData)
    dataset_labels = []
    for dataset, first, last in groups:
        label = ax.text(
            0.0,
            0.5 * (first + last),
            dataset_label(dataset),
            transform=transform,
            ha="right",
            va="center",
            fontsize=fontsize,
            weight="normal",
            color=color,
            clip_on=False,
        )
        label.set_gid(f"{gid_prefix}:dataset:{dataset}")
        dataset_labels.append(label)

    dataset_width = max(width_pt(label) for label in dataset_labels)
    gap = gap_mm / 25.4 * 72.0
    cap_right = -(tick_pad_pt + clock_width + gap - 0.1 / 25.4 * 72.0)
    spine = cap_right - cap_mm / 25.4 * 72.0
    dataset_right = spine - gap
    for label in dataset_labels:
        label.set_x(dataset_right)
    for dataset, first, last in groups:
        for xs, ys, suffix in (
            ((spine, spine), (first - 0.38, last + 0.38), "spine"),
            ((spine, cap_right), (first - 0.38, first - 0.38), "top"),
            ((spine, cap_right), (last + 0.38, last + 0.38), "bottom"),
        ):
            rule = ax.plot(
                xs,
                ys,
                transform=transform,
                color="#777777",
                linewidth=0.5,
                clip_on=False,
                zorder=5,
            )[0]
            rule.set_gid(f"{gid_prefix}:dataset_bracket:{dataset}:{suffix}")
    label_width_pt = dataset_width - dataset_right
    ax._hrgaming_frame_label_width_mm = label_width_pt / 72.0 * 25.4  # ty: ignore[unresolved-attribute]
    ax._hrgaming_dataset_groups = tuple(groups)  # ty: ignore[unresolved-attribute]
    return tuple(groups)


# The smallest P value printed as a number. Below it the display is the bound
# P < 10^-300, well above the subnormal range where lifelines and scipy underflow.
_P_DISPLAY_FLOOR_EXPONENT = -300
_P_DISPLAY_FLOOR = 10.0**_P_DISPLAY_FLOOR_EXPONENT


def math_scientific(mantissa: str, exponent: int) -> str:
    """Write ``mantissa x 10^exponent`` as mathtext, omitting a unit mantissa."""
    power = f"10^{{{exponent}}}"
    return f"${power}$" if mantissa == "1" else rf"${mantissa} \times {power}$"


def math_p_value(value: float, *, label: bool = True) -> str:
    """Write one raw P value as mathtext with a true times sign and a display floor.

    Every P value below 1e-300 is shown as the single bound ``P < 10^-300``, so the
    displayed value is monotone in P. That includes 0.0, which means the fit or test
    underflowed double precision; it is never shown as a zero probability. Values from
    0.001 upward keep three decimals with a leading zero.
    """
    prefix = "P = " if label else ""
    if value < _P_DISPLAY_FLOOR:
        bound = f"10^{{{_P_DISPLAY_FLOOR_EXPONENT}}}"
        return f"$P < {bound}$" if label else f"$<{bound}$"
    if value < 0.001:
        log_value = float(np.log10(value))
        exponent = int(np.floor(log_value))
        mantissa = round(10.0 ** (log_value - exponent), 1)
        if mantissa >= 10.0:
            mantissa = 1.0
            exponent += 1
        # Keep a mantissa of 1.0, because a bare power would read as an exact value.
        return rf"${prefix}{mantissa:.1f} \times 10^{{{exponent}}}$"
    return f"${prefix}{value:.3f}$"


def quantile_grid_label(config: RobustHrConfig) -> str:
    """State the configured quantile levels as ``tau = min, min + step, ..., max``."""
    levels = (config.quantile_min, config.quantile_min + config.quantile_step, config.quantile_max)
    first, second, last = (f"{level:.3f}" for level in levels)
    return rf"$\tau = {first}, {second}, \ldots, {last}$"
