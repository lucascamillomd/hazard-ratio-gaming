"""Publication-wide encodings shared by every atomic figure asset.

The module holds the modality, score-state and estimator colours, markers and labels.
It also sets the display order of modalities, cohorts and clocks, the null-reference,
region-band and secondary-text styles, and the faint value grid with its breaks around
in-plot text.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from hrgaming.analysis_frames import (
    declared_biological_cohorts,
    declared_dataset_modalities,
    declared_dataset_order,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.figures.common.axis_contract import HR_SHORT_AXIS_LABEL
from hrgaming.figures.common.export import PNG_DELIVERY_DPI, TIFF_DELIVERY_DPI
from hrgaming.figures.common.layout import MM_PER_INCH
from hrgaming.figures.common.part_contract import ValueGridAxis
from hrgaming.figures.common.registry import METHODS

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

MODALITY_ORDER = ("dnam", "transcriptomic", "proteomic", "bloodchem")
"""Figure display order of the modalities; every modality mapping below iterates in it.

The order applies to the figure layer only. Analysis frames, results tables and stage
envelopes keep their declared order; registries and renderers sort with
:func:`display_sort_key`.
"""

MODALITY_LABELS = MappingProxyType(
    {
        "dnam": "DNAm",
        "transcriptomic": "Transcriptomics",
        "proteomic": "Proteomics",
        "bloodchem": "Blood chemistry",
    }
)
COMPACT_MODALITY_LABELS = MappingProxyType(
    {
        "dnam": "DNAm",
        "transcriptomic": "Transcriptomics",
        "proteomic": "Prot.",
        "bloodchem": "Blood chem.",
    }
)
MODALITY_COLORS = MappingProxyType(
    {
        "dnam": "#6A51A3",
        "transcriptomic": "#238B45",
        # Okabe-Ito reddish purple, from the colour-blind-safe palette of the method colours.
        "proteomic": "#CC79A7",
        "bloodchem": "#B8860B",
    }
)
MODALITY_MARKERS = MappingProxyType(
    {"dnam": "o", "transcriptomic": "^", "proteomic": "D", "bloodchem": "s"}
)
MODALITY_LINESTYLES = MappingProxyType(
    {"dnam": "-", "transcriptomic": "--", "proteomic": "-.", "bloodchem": ":"}
)

ORIGINAL_COLOR = "#666666"
REFERENCE_COLOR = "#777777"
ZERO_REFERENCE_STYLE: Mapping[str, Any] = MappingProxyType(
    {"color": "#999999", "linewidth": 0.5, "linestyle": "-"}
)
"""Thin, solid, mid-grey style of every null reference line (HR 1, HR ratio 1, zero).

The figures use dashes only for truth and identity references, so a null reference is
solid. It is darker and heavier than :data:`VALUE_GRID_STYLE`, so it stands out from the grid.
"""
NULL_BAND_COLOR = "#ECECEC"
"""Fill of a region band, such as a null floor or a dose region, drawn without edge or text."""
SECONDARY_TEXT_COLOR = "#6A6A6A"
"""Grey of a secondary statistic line, about 5.4:1 contrast on white."""

VALUE_GRID_STYLE: Mapping[str, Any] = MappingProxyType(
    {"color": "#E6E6E6", "linewidth": 0.4, "linestyle": "-"}
)
"""Faint, thin, solid style of the value grid, lighter than every null reference."""
GRID_ENABLED = True
"""Switch for the value grid. Setting it to ``False`` removes the grid from every asset."""

_VALUE_GRID_GID = "grid:value"
_VALUE_GRID_ZORDER = 0.5
_VALUE_GRID_AXES = get_args(ValueGridAxis)
_SAME_TICK_SPAN = 1e-9
"""Fraction of the axis span within which a tick counts as equal to a reference (float noise)."""
_EDGE_TOLERANCE_MM = 1e-9
_GRID_TEXT_GAP_MM = MM_PER_INCH / 72.0
"""Default clearance, one point in millimetres, between in-plot text and an interrupted grid."""
_MIN_GRID_RUN_MM = 1.5
"""Shortest drawn run of an interrupted grid line. A shorter stub would look like a stray tick."""
_DELIVERY_DPIS = (PNG_DELIVERY_DPI, TIFF_DELIVERY_DPI)

SCORE_STATE_LABELS = MappingProxyType(
    {"original": "Original", "monotone": "Monotone", "age_blend": "Age blend"}
)
SCORE_STATE_COLORS = MappingProxyType(
    {
        "original": ORIGINAL_COLOR,
        "monotone": METHODS["monotone"].color,
        "age_blend": METHODS["age_blend"].color,
    }
)


ESTIMATOR_ORDER = ("standard", "residualized", "robust")
"""Display order of the three HR estimators."""
ESTIMATOR_LABELS = MappingProxyType(
    {"standard": "Standard", "residualized": "Residualized", "robust": "Robust"}
)
ESTIMATOR_COLORS = MappingProxyType(
    {"standard": "#222222", "residualized": "#8C8C8C", "robust": "#009E73"}
)
"""Estimator colours, disjoint from the score-state and modality colours.

Standard is near-black, Residualized mid-grey and Robust Okabe-Ito green. Residualized is
grey because Okabe-Ito reddish purple already marks Proteomics.
"""
ESTIMATOR_MARKERS = MappingProxyType({"standard": "o", "residualized": "D", "robust": "s"})
ESTIMATOR_FILLED = MappingProxyType({"standard": True, "residualized": True, "robust": False})
ESTIMATOR_UNITS = MappingProxyType(
    {
        "standard": HR_SHORT_AXIS_LABEL,
        "residualized": "HR per residual SD",
        "robust": HR_SHORT_AXIS_LABEL,
    }
)
WEAKLY_IDENTIFIED_LABEL = "Weakly identified"


def hr_ratio_axis_label(state: str, *, log: bool = False) -> str:
    """Name the fold change in HR (hacked/original) for one hacked score state.

    The manuscript calls the hacked-to-original HR ratio a fold change, so every axis
    does too. The panel title names the hack; the label names the quantity.
    """
    if state not in SCORE_STATE_LABELS or state == "original":
        raise ValueError(f"fold change needs an attacked score state, not {state!r}")
    return "ln fold change in HR" if log else "Fold change in HR"


def display_sort_key(
    modality: str, *, dataset_index: int = 0, clock_index: int = 0
) -> tuple[int, int, int]:
    """Return the figure display rank of one modality, cohort and clock.

    Figures show the modality first, in :data:`MODALITY_ORDER`, then the cohort by its
    declared dataset index, then the clock by its declared clock index. TCGA-SKCM
    DNAm clocks therefore precede TCGA normal Transcriptomics clocks. Only figure
    registries and renderers sort with this key. The analysis declarations keep their order.

    Args:
        modality: Canonical modality key.
        dataset_index: Declared position of the cohort.
        clock_index: Declared position of the clock.

    Returns:
        The ``(modality rank, dataset index, clock index)`` sort key.

    Raises:
        ValueError: If ``modality`` is not a declared modality key.
    """
    if not isinstance(modality, str) or modality not in MODALITY_ORDER:
        raise ValueError(f"unknown modality: {modality!r}")
    return (MODALITY_ORDER.index(modality), dataset_index, clock_index)


def display_frame_keys() -> tuple[tuple[str, str], ...]:
    """Return the declared frames in figure display order, by modality, cohort and then clock.

    TCGA-SKCM DNAm clocks precede TCGA normal Transcriptomics clocks, and
    MGH COVID-19 (Proteomics) precedes NHANES (Blood chemistry). The declared frame
    order, which the analysis and its tables keep, is untouched.
    """
    frames = declared_frame_keys()
    datasets = declared_dataset_order()
    modalities = declared_frame_modalities()
    clock_index = {frame: index for index, frame in enumerate(frames)}
    return tuple(
        sorted(
            frames,
            key=lambda frame: display_sort_key(
                modalities[frame],
                dataset_index=datasets.index(frame[0]),
                clock_index=clock_index[frame],
            ),
        )
    )


def biological_cohort_count(datasets: Iterable[str]) -> int:
    """Return how many registry biological cohorts the given datasets come from.

    Datasets drawn from another registered cohort (NHANES_DNAM from NHANES_IV, the MESA
    frames from one MESA cohort) count once with it.

    Raises:
        ValueError: If a dataset is not a declared publication cohort.
    """
    cohorts = declared_biological_cohorts()
    names = set(datasets)  # Read the input once, since an iterator can be consumed only once.
    unknown = sorted(names - set(cohorts))
    if unknown:
        raise ValueError(f"undeclared publication cohorts: {unknown}")
    return len({cohorts[dataset] for dataset in names})


def declared_biological_cohort_count() -> int:
    """Return the number of biological cohorts behind the declared cohorts.

    A cohort whose registry ``dependence`` names another cohort (NHANES DNAm, drawn
    from NHANES IV) counts as that cohort, so this can be smaller than the cohort count.
    """
    return len(set(declared_biological_cohorts().values()))


def declared_cohort_modality_arm_count() -> int:
    """Return the number of declared cohort-modality analysis arms."""
    return sum(len(arms) for arms in declared_dataset_modalities().values())


def declared_dependence_groups() -> tuple[str, ...]:
    """Return the biological cohorts that hold more than one arm, in declared order.

    Arms of one biological cohort share participants, so they are dependent.
    """
    cohorts = declared_biological_cohorts()
    arms: dict[str, int] = {}
    for dataset, modalities in declared_dataset_modalities().items():
        arms[cohorts[dataset]] = arms.get(cohorts[dataset], 0) + len(modalities)
    return tuple(cohort for cohort, count in arms.items() if count > 1)


def modality_label(modality: str, *, compact: bool = False) -> str:
    """Return the full modality label, or its explicitly requested compact form."""
    labels = COMPACT_MODALITY_LABELS if compact else MODALITY_LABELS
    try:
        return labels[modality]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown modality: {modality!r}") from error


def modality_cmap(modality: str) -> LinearSegmentedColormap:
    """Return a white-to-modality sequential colour map.

    Args:
        modality: Canonical modality key.

    Returns:
        A colour map whose high endpoint is the modality's exact assigned hue.

    Raises:
        ValueError: If ``modality`` is not a declared modality key.
    """
    if not isinstance(modality, str) or modality not in MODALITY_COLORS:
        raise ValueError(f"unknown modality: {modality!r}")
    return LinearSegmentedColormap.from_list(
        f"hrgaming_{modality}",
        ("#FFFFFF", MODALITY_COLORS[modality]),
    )


def value_grid(
    ax: Axes,
    axis: ValueGridAxis,
    *,
    skip: Sequence[float] = (),
    edge_mm: float = 1.5,
) -> list[Line2D]:
    """Draw the faint value grid at the located major ticks of one or both axes.

    Call it once the limits, the ticks and the plot area are final. It draws one line per
    major tick located at the time of the call, and the lines do not follow later changes.
    It skips a tick that lies outside the view, closer than ``edge_mm`` to either limit
    (so no line doubles a spine), or at a ``skip`` value (so no line hides a drawn null
    or identity reference). Minor ticks never get a line. The lines sit at zorder 0.5,
    below every data artist and reference, carry gid ``grid:value`` and do not change
    the data limits.

    Args:
        ax: Axes whose value axis receives the grid.
        axis: ``"y"`` for horizontal lines, ``"x"`` for vertical lines, ``"both"`` for
            both (vertical lines first), ``"none"`` for no grid, so a part can pass its
            :attr:`FigurePartSpec.value_grid` declaration straight through.
        skip: Data values of drawn references. They apply to every gridded axis, so
            call once per axis when the two axes have different references.
        edge_mm: Clearance from an axis limit, in millimetres. A tick closer to the limit
            gets no line.

    Returns:
        The drawn lines, or an empty list for ``"none"`` or when :data:`GRID_ENABLED`
        is false.

    Raises:
        ValueError: If ``axis`` is not ``"x"``, ``"y"``, ``"both"`` or ``"none"``, ``edge_mm`` is
            negative or not finite, or a ``skip`` value is not finite.
    """
    if not isinstance(axis, str) or axis not in _VALUE_GRID_AXES:
        raise ValueError(f"value grid axis must be 'x', 'y', 'both' or 'none', not {axis!r}")
    edge = float(edge_mm)
    if not math.isfinite(edge) or edge < 0.0:
        raise ValueError(f"edge_mm must be a finite non-negative length, not {edge_mm!r}")
    references = np.asarray([float(value) for value in skip], dtype=float)
    if not np.isfinite(references).all():
        raise ValueError(f"skip values must be finite, not {tuple(skip)!r}")
    if axis == "none" or not GRID_ENABLED:
        return []

    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("value grid axes must belong to a figure")
    # The active position applies any aspect constraint, which may still move the limits.
    position = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    lines: list[Line2D] = []
    for index in (0, 1) if axis == "both" else (0 if axis == "x" else 1,):
        span_in = position.width * width_in if index == 0 else position.height * height_in
        located = np.asarray(
            (ax.xaxis if index == 0 else ax.yaxis).get_majorticklocs(), dtype=float
        )
        located = located[np.isfinite(located)]
        ticks = _axes_fractions(ax, located, index)
        clearance_mm = np.minimum(ticks, 1.0 - ticks) * span_in * MM_PER_INCH
        keep = np.isfinite(ticks) & (clearance_mm >= edge - _EDGE_TOLERANCE_MM)
        if references.size:
            drawn = _axes_fractions(ax, references, index)
            keep &= ~np.any(np.abs(ticks[:, None] - drawn[None, :]) <= _SAME_TICK_SPAN, axis=1)
        transform = ax.get_xaxis_transform() if index == 0 else ax.get_yaxis_transform()
        for value in located[keep]:
            ends = ([value, value], [0.0, 1.0]) if index == 0 else ([0.0, 1.0], [value, value])
            line = Line2D(
                *ends,
                transform=transform,
                zorder=_VALUE_GRID_ZORDER,
                gid=_VALUE_GRID_GID,
                **VALUE_GRID_STYLE,
            )
            # add_artist, not add_line: grid lines must not widen the data limits.
            ax.add_artist(line)
            lines.append(line)
    return lines


def interrupt_value_grid(
    ax: Axes,
    artists: Iterable[Artist],
    *,
    gap_mm: float = _GRID_TEXT_GAP_MM,
    min_segment_mm: float = _MIN_GRID_RUN_MM,
) -> None:
    """Break each value-grid line where it would cross in-plot text or a frameless key.

    No grid line may cross in-plot text such as a key, a statistic or a direct label. The
    grid is only a reading aid, so this function breaks each :func:`value_grid` line of
    ``ax`` with NaN gaps across every artist's extent, padded by ``gap_mm`` on each side.
    Text is hinted to the device pixel grid, so the extent is the union over the current
    and the delivered resolutions. The function drops any visible run shorter than
    ``min_segment_mm`` (such as the stub between a corner key and the spine), so a line
    that meets a corner key ends before it. It removes a line left with no run. Lines that
    miss every artist keep their data, and every line keeps its gid, zorder, style and
    transform.

    Call it once the grid, the artists and the axes position are final.

    Args:
        ax: Axes whose value grid, text and position are final.
        artists: In-plot artists (legends, texts, annotations) to keep clear.
        gap_mm: Clearance kept on each side of each artist, in millimetres.
        min_segment_mm: Shortest visible run kept, in millimetres.

    Raises:
        ValueError: If ``gap_mm`` or ``min_segment_mm`` is negative or not finite, or the
            axes do not belong to a figure.
    """
    gap = float(gap_mm)
    if not math.isfinite(gap) or gap < 0.0:
        raise ValueError(f"gap_mm must be a finite non-negative length, not {gap_mm!r}")
    shortest = float(min_segment_mm)
    if not math.isfinite(shortest) or shortest < 0.0:
        raise ValueError(
            f"min_segment_mm must be a finite non-negative length, not {min_segment_mm!r}"
        )
    artists = list(artists)
    lines = [
        artist
        for artist in ax.get_children()
        if isinstance(artist, Line2D) and artist.get_gid() == _VALUE_GRID_GID
    ]
    if not lines or not artists:
        return
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("value grid axes must belong to a figure")
    boxes = _padded_boxes_in_axes(fig, ax, artists, gap)
    position = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    to_axes = ax.transAxes.inverted()
    for line in lines:
        xdata, ydata = (np.asarray(values, dtype=float) for values in line.get_data())
        vertical = line.get_transform() == ax.get_xaxis_transform()
        across = 0 if vertical else 1
        fixed_values = xdata if vertical else ydata
        along_values = ydata if vertical else xdata
        value = float(fixed_values[np.isfinite(fixed_values)][0])
        # The line's position across the axes, in axes units.
        point = (value, 0.0) if vertical else (0.0, value)
        position_across = to_axes.transform(line.get_transform().transform(point))[across]
        cuts = [
            (float(box[0, 1 - across]), float(box[1, 1 - across]))
            for box in boxes
            if box[0, across] <= position_across <= box[1, across]
        ]
        visible = _visible_runs(along_values)
        runs = visible
        for low, high in cuts:
            runs = [
                piece
                for start, end in runs
                for piece in ((start, min(end, low)), (max(start, high), end))
                if piece[1] > piece[0]
            ]
        span_mm = (position.height * height_in if vertical else position.width * width_in) * (
            MM_PER_INCH
        )
        runs = [(start, end) for start, end in runs if (end - start) * span_mm >= shortest]
        if runs == visible:
            continue
        if not runs:
            line.remove()
            continue
        along: list[float] = []
        for start, end in runs:
            along += [start, end, np.nan]
        along_array = np.asarray(along[:-1])
        fixed = np.where(np.isnan(along_array), np.nan, value)
        if vertical:
            line.set_data(fixed, along_array)
        else:
            line.set_data(along_array, fixed)


def _visible_runs(along: np.ndarray) -> list[tuple[float, float]]:
    """Split a grid line's along-axis axes fractions at its NaN breaks into ``(start, end)``."""
    runs = []
    for chunk in np.split(along, np.flatnonzero(np.isnan(along))):
        finite = chunk[np.isfinite(chunk)]
        if finite.size > 1:
            runs.append((float(finite.min()), float(finite.max())))
    return runs


def _padded_boxes_in_axes(
    fig: Figure, ax: Axes, artists: list[Artist], gap_mm: float
) -> list[np.ndarray]:
    """Return each artist's padded extent, in axes units, united over the delivered DPIs.

    Text is hinted to the device pixel grid, so its extent differs slightly between
    resolutions. The union keeps the grid clear of the text at every delivered resolution.
    Each box is ``[[x0, y0], [x1, y1]]``.
    """
    original_dpi = fig.dpi
    boxes = [np.array([[np.inf, np.inf], [-np.inf, -np.inf]]) for _ in artists]
    try:
        for dpi in (original_dpi, *_DELIVERY_DPIS):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()  # ty: ignore[unresolved-attribute]
            to_axes = ax.transAxes.inverted()
            for box, artist in zip(boxes, artists, strict=True):
                extent = artist.get_window_extent(renderer).padded(gap_mm / MM_PER_INCH * dpi)
                corners = to_axes.transform(extent.get_points())
                box[0] = np.minimum(box[0], corners.min(axis=0))
                box[1] = np.maximum(box[1], corners.max(axis=0))
    finally:
        fig.set_dpi(original_dpi)
    return boxes


def _axes_fractions(ax: Axes, values: np.ndarray, index: int) -> np.ndarray:
    """Map data values on the x (0) or y (1) axis to axes fractions, 0 and 1 at the limits.

    The fractions follow the axis scale, so they are linear in log10 on a log axis. They
    run from the first limit to the second, so an inverted axis needs no special case.
    """
    view = ax.viewLim  # Reading viewLim applies any pending autoscale first.
    points = np.empty((len(values), 2))
    points[:, index] = values
    # Any in-view value works for the other coordinate, because each scale maps only its own axis.
    points[:, 1 - index] = view.x0 if index == 1 else view.y0
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ax.transScale + ax.transLimits).transform(points)[:, index]
