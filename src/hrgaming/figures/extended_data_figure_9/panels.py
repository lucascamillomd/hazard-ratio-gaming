"""Atomic martingale diagnostic assets for Extended Data Figure 9."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from hrgaming.analysis_frames import (
    declared_dataset_modalities,
    declared_frame_keys,
)
from hrgaming.configuration import MartingaleConfig
from hrgaming.figures.common.axis_contract import plain_tick_formatter
from hrgaming.figures.common.encodings import (
    MODALITY_COLORS,
    ZERO_REFERENCE_STYLE,
    declared_biological_cohort_count,
    declared_dependence_groups,
    display_frame_keys,
    value_grid,
)
from hrgaming.figures.common.formatting import clock_label, dataset_label, panel_title
from hrgaming.figures.common.layout import pin_ylabel_mm, place_axes_mm
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    ValueGridAxis,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.style import TICK_LABEL_PT
from hrgaming.figures.extended_data_figure_9.data import (
    ED9_BIN_COLUMNS,
    ED9_FIT_STATUSES,
    ED9_SMOOTH_COLUMNS,
    validate_martingale_sources,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

BIN_SOURCE = "extended_data_figure_9/extended_data_figure_9_martingale_bins.csv"
SMOOTH_SOURCE = "extended_data_figure_9/extended_data_figure_9_martingale_smooths.csv"
_STATUS_LABELS = {
    "fit_failed": "Fit failed; diagnostic not estimable",
    "not_identifiable": "Diagnostic not identifiable",
    "nonfinite_estimate": "Diagnostic estimate nonfinite",
}


def _safe_slug(value: str) -> str:
    """Return a deterministic lowercase asset slug for one declared identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("diagnostic asset identifiers must be nonblank strings")
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    if not slug:
        raise ValueError("diagnostic asset identifier has no safe slug characters")
    return slug


def diagnostic_asset_name(dataset: str, clock: str) -> str:
    """Return the martingale asset name for one frame, without a panel letter."""
    return f"edf9_{_safe_slug(dataset)}_{_safe_slug(clock)}_martingale"


@lru_cache(maxsize=1)
def extended_data_9_part_specs() -> Mapping[str, FigurePartSpec]:
    """Return one immutable declaration per frame in display order, on first use.

    DNAm frames use the compact 61 x 24 mm canvas and every other frame uses 45.75 x 26.5 mm.
    """
    specs = (
        FigurePartSpec(
            key=diagnostic_asset_name(dataset, clock),
            group="extended_data_figure_9",
            width_mm=(_DNAM_CANVAS_MM if dataset in _dnam_cohorts() else _CANVAS_MM)[0],
            height_mm=(_DNAM_CANVAS_MM if dataset in _dnam_cohorts() else _CANVAS_MM)[1],
            title=f"{dataset_label(dataset)} {clock_label(clock)} martingale check",
            sources=(f"extended_data_figure_9/{diagnostic_asset_name(dataset, clock)}.csv",),
            value_grid="y",
        )
        for dataset, clock in display_frame_keys()
    )
    declared = tuple(specs)
    registry = {spec.key: spec for spec in declared}
    if len(registry) != len(declared):
        raise RuntimeError("declared ED9 frame identifiers collide after safe slugging")
    return MappingProxyType(registry)


@lru_cache(maxsize=1)
def _frame_by_key() -> Mapping[str, tuple[str, str]]:
    """Map each ED9 asset key to its declared dataset-clock frame."""
    return MappingProxyType(
        {
            diagnostic_asset_name(dataset, clock): (dataset, clock)
            for dataset, clock in declared_frame_keys()
        }
    )


def _one_frame(rows: pd.DataFrame, role: str) -> tuple[str, str]:
    if not isinstance(rows, pd.DataFrame) or rows.empty:
        raise ValueError(f"{role} rows must contain one dataset-clock frame")
    keys = tuple(rows[["dataset", "clock"]].drop_duplicates().itertuples(index=False, name=None))
    if len(keys) != 1:
        raise ValueError(f"{role} rows must contain one dataset-clock frame")
    return keys[0]


def _status_label(status: str) -> str:
    return _STATUS_LABELS.get(status, status.replace("_", " ").capitalize())


_STATUS_FONTSIZE = TICK_LABEL_PT
_STATUS_COLOR = "#222222"
_PLOT_AREA_MM = {"left": 12.5, "bottom": 7.2, "width": 31.25, "height": 12.5}
"""Plot area of a non-DNAm frame, 31.25 x 12.5 mm on the 45.75 x 26.5 mm canvas.

It sits 12.5 mm from the left and 7.2 mm from the bottom. With this height the 26
non-DNAm frames fit one page, one cohort per row.
"""
_Y_LABEL_CENTRE_MM = 3.0
_TWO_LINE_Y_LABEL_CENTRE_MM = 4.3
"""Centre line of the y label from the canvas's left edge, so assembled panels align."""
_X_LABEL = "Clock score, $z$ (SD units)"
_Y_LABEL = "Martingale residual"
_BAND_ALPHA = 0.18
_POINT_SIZE = 7.0
_SE_LINEWIDTH = 0.55
_SMOOTH_LINEWIDTH = 1.1
_BAND_ZORDER = 1.0
_ZERO_ZORDER = 1.5
"""Draw order of the zero line, above the band and below the SE lines and the smooth."""
_SE_ZORDER = 2.0
_SMOOTH_ZORDER = 3.0
_POINT_ZORDER = 4.0
_X_LIMITS = (-2.75, 3.25)
"""Shared z-axis limits of every frame, wide enough for every bin mean and grid point."""
_X_TICKS = (-2.0, 0.0, 2.0)
_ARM_RESIDUAL_EXTENTS: Mapping[tuple[str, str], tuple[float, float]] = MappingProxyType(
    {
        ("GSE224218", "dnam"): (-0.599, 0.771),
        ("NHANES_DNAM", "dnam"): (-0.336, 0.502),
        ("TCGA-SKCM", "dnam"): (-0.387, 0.531),
        ("TCGA-NORMAL", "transcriptomic"): (-0.411, 0.398),
        ("MGH_COVID19", "proteomic"): (-0.272, 0.532),
        ("NHANES_III", "bloodchem"): (-0.172, 0.36),
        ("NHANES_IV", "bloodchem"): (-0.115, 0.385),
        ("MESA_PROTEOME_T2D", "proteomic"): (-0.084, 0.14),
        ("MESA_PROTEOME_AF", "proteomic"): (-0.024, 0.058),
        ("MESA_RNA_T2D", "transcriptomic"): (-0.109, 0.169),
    }
)
"""Residual extent shared by the clocks of one cohort and modality arm.

Each extent is the union of bin mean +/- SE, smooth band, smooth centre and 0 over the
arm's committed figure data, rounded outward to 0.001. Each renderer opens only its own
frame's CSV, so the arm's extent is declared here. A test recomputes it from the committed
sources, and a frame whose evidence falls outside its arm's extent raises an error. The
extent sets axis limits only and never changes a plotted value.
"""
_Y_PADDING = 0.06
_TICK_END_MARGIN = 0.03
"""No tick lies within this fraction of the axis span from a spine end."""
_Y_TICK_STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5)
_MAX_Y_TICKS = 5
_CANVAS_MM = (45.75, 26.5)
_DNAM_CANVAS_MM = (61.0, 24.0)
_DNAM_PLOT_AREA_MM = {"left": 12.5, "bottom": 7.2, "width": 46.5, "height": 12.0}
"""Plot area of a DNAm frame. Extended Data Fig. 10 sets one column per DNAm cohort."""


@lru_cache(maxsize=1)
def _dnam_cohorts() -> tuple[str, ...]:
    """Return the declared DNAm cohorts in declared order, one assembled column each."""
    return tuple(
        dataset
        for dataset, modalities in declared_dataset_modalities().items()
        if "dnam" in modalities
    )


@lru_cache(maxsize=1)
def _first_clocks() -> Mapping[str, str]:
    """Return each cohort's first clock in display order, the left panel of its row."""
    first: dict[str, str] = {}
    for dataset, clock in display_frame_keys():
        first.setdefault(dataset, clock)
    return MappingProxyType(first)


@lru_cache(maxsize=1)
def _last_clocks() -> Mapping[str, str]:
    """Return each cohort's last declared clock, the bottom panel of its DNAm column."""
    return MappingProxyType({dataset: clock for dataset, clock in declared_frame_keys()})


def _frame_title(fig: Figure, ax: Axes, text: str) -> None:
    """Draw the bold frame title in the canvas's top-left corner, after the letter slot.

    A long title breaks before its parenthesis, so the MGH OrganAge titles stay whole on
    the narrow canvas.
    """
    if len(text) > 25:
        text = text.replace(" (", "\n(", 1)
    panel_title(ax, text).set_gid("title:frame")


def _inner_multiples(limits: tuple[float, float], step: float) -> np.ndarray:
    """Return multiples of ``step`` kept clear of both spine ends."""
    low, high = limits
    margin = _TICK_END_MARGIN * (high - low)
    ticks = np.arange(np.floor(low / step), np.ceil(high / step) + 1) * step
    return ticks[(ticks >= low + margin) & (ticks <= high - margin)]


def _arm_y_limits(dataset: str, modality: str) -> tuple[float, float]:
    """Return the padded y limits shared by one cohort and modality arm."""
    try:
        low, high = _ARM_RESIDUAL_EXTENTS[(dataset, modality)]
    except KeyError as error:
        raise ValueError(f"no declared residual ruler for {dataset} {modality}") from error
    pad = _Y_PADDING * (high - low)
    return low - pad, high + pad


def _set_round_ticks(ax: Axes) -> None:
    """Tick z on the integers -2 to 2 and residuals on one 0.1, 0.2 or 0.5 step."""
    step, y_ticks = next(
        (
            (step, ticks)
            for step in _Y_TICK_STEPS
            if 2 <= len(ticks := _inner_multiples(ax.get_ylim(), step)) <= _MAX_Y_TICKS
        ),
        (0.5, _inner_multiples(ax.get_ylim(), 0.5)),
    )
    ax.xaxis.set_major_locator(FixedLocator(_X_TICKS))
    ax.xaxis.set_major_formatter(plain_tick_formatter(decimals=0))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(
        plain_tick_formatter(decimals=2 if step < 0.1 or step == 0.25 else 1)
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


def draw_martingale_check(
    ax: Axes,
    bins: pd.DataFrame,
    smooths: pd.DataFrame,
    *,
    grid: ValueGridAxis = "y",
) -> int:
    """Draw one source-exact aggregate martingale functional-form diagnostic.

    The x ruler is shared by every frame and the y ruler by the clocks of one cohort and
    modality arm. ``grid`` is the part's value-grid declaration; the grid skips the
    drawn residual-0 reference.
    """
    bin_key = _one_frame(bins, "bin")
    smooth_key = _one_frame(smooths, "smooth")
    if bin_key != smooth_key:
        raise ValueError("bin and smooth rows must describe the same dataset-clock frame")
    bin_statuses = tuple(pd.unique(bins["status"]))
    smooth_statuses = tuple(pd.unique(smooths["status"]))
    if len(bin_statuses) != 1 or len(smooth_statuses) != 1 or bin_statuses != smooth_statuses:
        raise ValueError("bin and smooth rows must share one fit status")
    status = bin_statuses[0]
    dataset, clock = bin_key
    modality = str(bins["modality"].iloc[0])
    try:
        series_color = MODALITY_COLORS[modality]
    except KeyError as error:
        raise ValueError(f"unknown martingale clock modality: {modality!r}") from error
    fig = ax.get_figure(root=True)
    _frame_title(fig, ax, clock_label(clock))
    dnam = dataset in _dnam_cohorts()
    # In the assembled DNAm grid only the bottom panel of each cohort column labels x and
    # only the first cohort column labels y.
    ax.set_xlabel(_X_LABEL if not dnam or clock == _last_clocks()[dataset] else "")
    # Both compact plot areas are shorter than the one-line label, which would run into
    # the title band, so the label is broken over two lines. The assembled grids draw it
    # once per row, in the first DNAm cohort column and on the first clock of every other
    # cohort (each of which fills one row).
    labelled = dataset == _dnam_cohorts()[0] if dnam else clock == _first_clocks()[dataset]
    ax.set_ylabel(_Y_LABEL.replace(" ", "\n") if labelled else "")
    ax.yaxis.label.set_linespacing(1.05)
    # The two-line label is wider, so its centre line moves right to keep the 1.5 mm margin.
    two_line = "\n" in ax.get_ylabel()
    pin_ylabel_mm(fig, ax, _TWO_LINE_Y_LABEL_CENTRE_MM if two_line else _Y_LABEL_CENTRE_MM)
    ax.yaxis.label.set_y(5.0 / 13.0)
    if status != "ok":
        ax.text(
            0.5,
            0.52,
            _status_label(str(status)),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=_STATUS_FONTSIZE,
            color=_STATUS_COLOR,
            wrap=True,
            gid="status:nonestimable",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return 0

    bin_x = bins["z_mean"].to_numpy(float)
    bin_y = bins["residual_mean"].to_numpy(float)
    bin_se = bins["residual_se"].to_numpy(float)
    smooth_x = smooths["x_grid"].to_numpy(float)
    center = smooths["center"].to_numpy(float)
    low = smooths["low"].to_numpy(float)
    high = smooths["high"].to_numpy(float)

    y_values = np.concatenate((bin_y - bin_se, bin_y + bin_se, low, high, center, [0.0]))
    arm_low, arm_high = _ARM_RESIDUAL_EXTENTS.get((dataset, modality), (np.nan, np.nan))
    x_values = np.concatenate((bin_x, smooth_x))
    if not (_X_LIMITS[0] <= x_values.min() and x_values.max() <= _X_LIMITS[1]):
        raise ValueError(f"{dataset} {clock} z values leave the shared ED9 x ruler")
    if not (arm_low <= y_values.min() and y_values.max() <= arm_high):
        raise ValueError(
            f"{dataset} {clock} residual evidence leaves the declared {modality} arm ruler"
        )

    band = ax.fill_between(
        smooth_x,
        low,
        high,
        color=series_color,
        alpha=_BAND_ALPHA,
        linewidth=0.0,
        zorder=_BAND_ZORDER,
    )
    band.set_gid("martingale:smooth_band")
    center_line = ax.plot(
        smooth_x,
        center,
        color=series_color,
        lw=_SMOOTH_LINEWIDTH,
        zorder=_SMOOTH_ZORDER,
        gid="martingale:smooth_center",
    )[0]
    center_line.set_solid_capstyle("round")
    errors = ax.vlines(
        bin_x,
        bin_y - bin_se,
        bin_y + bin_se,
        color=series_color,
        lw=_SE_LINEWIDTH,
        alpha=0.65,
        zorder=_SE_ZORDER,
    )
    errors.set_gid("martingale:bin_se")
    points = ax.scatter(
        bin_x,
        bin_y,
        s=_POINT_SIZE,
        marker="o",
        facecolor=series_color,
        edgecolor=series_color,
        linewidth=0.7,
        zorder=_POINT_ZORDER,
    )
    points.set_gid("martingale:bin_means")
    reference = ax.axhline(0.0, **ZERO_REFERENCE_STYLE, zorder=_ZERO_ZORDER)
    reference.set_gid("reference:zero")

    ax.set_xlim(*_X_LIMITS)
    ax.set_ylim(*_arm_y_limits(dataset, modality))
    _set_round_ticks(ax)
    value_grid(ax, grid, skip=(0.0,))
    return len(bins) + len(smooths)


def build_extended_data_9_part(
    key: str,
    *,
    bins: pd.DataFrame | None = None,
    smooths: pd.DataFrame | None = None,
    config: MartingaleConfig,
    atomic: bool = False,
):
    """Validate paired sources once and build one unexported atomic ED9 asset."""
    if key not in extended_data_9_part_specs():
        raise KeyError(f"unknown Extended Data 9 part: {key!r}")
    if bins is None or smooths is None:
        raise ValueError(f"part {key!r} requires both martingale sources")
    validated_bins, validated_smooths = (
        (bins.copy(), smooths.copy())
        if atomic
        else validate_martingale_sources(bins, smooths, config)
    )
    spec = extended_data_9_part_specs()[key]
    dataset, clock = _frame_by_key()[key]
    frame_bins = validated_bins.loc[
        validated_bins["dataset"].eq(dataset) & validated_bins["clock"].eq(clock)
    ].copy()
    frame_smooths = validated_smooths.loc[
        validated_smooths["dataset"].eq(dataset) & validated_smooths["clock"].eq(clock)
    ].copy()
    fig, ax = new_part_figure(spec)
    try:
        place_axes_mm(
            fig, ax, **(_DNAM_PLOT_AREA_MM if dataset in _dnam_cohorts() else _PLOT_AREA_MM)
        )
        draw_martingale_check(ax, frame_bins, frame_smooths, grid=spec.value_grid)
        metadata = frame_bins.iloc[0]
        frame_status = str(metadata["status"])
        estimable = frame_status == "ok"
        fig._hrgaming_frame_key = (dataset, clock)
        fig._hrgaming_total_frame_count = len(declared_frame_keys())
        fig._hrgaming_biological_cohort_count = declared_biological_cohort_count()
        fig._hrgaming_cohort_modality_arm_count = sum(
            len(modalities) for modalities in declared_dataset_modalities().values()
        )
        fig._hrgaming_dependence_groups = declared_dependence_groups()
        fig._hrgaming_independent_replications = False
        fig._hrgaming_diagnostic_only = True
        fig._hrgaming_compares_attacked_states = False
        fig._hrgaming_supports_unchanged_diagnostics_claim = False
        fig._hrgaming_modalities = (str(metadata["modality"]),)
        fig._hrgaming_series_color = MODALITY_COLORS[str(metadata["modality"])]
        fig._hrgaming_statuses = (frame_status,)
        status_counts = {status: int(frame_status == status) for status in ED9_FIT_STATUSES}
        fig._hrgaming_status_counts = MappingProxyType(status_counts)
        fig._hrgaming_exceptional_status_counts = MappingProxyType(
            {status: count for status, count in status_counts.items() if status != "ok"}
        )
        fig._hrgaming_frame_contract = MappingProxyType(
            {
                "endpoint": str(metadata["endpoint"]),
                "orientation": float(metadata["orientation"]),
                "n": int(metadata["n"]),
                "n_events": int(metadata["n_events"]),
                "n_boot": int(metadata["n_boot"]),
                "seed": int(metadata["seed"]),
            }
        )
        fig._hrgaming_displayed_evidence = MappingProxyType(
            {
                "bin_means": len(frame_bins) if estimable else 0,
                "bin_standard_errors": len(frame_bins) if estimable else 0,
                "smooth_centres": len(frame_smooths) if estimable else 0,
                "band_bounds": 2 * len(frame_smooths) if estimable else 0,
            }
        )
        fig._hrgaming_displayed_source_count = len(frame_bins) + len(frame_smooths)
        fig._hrgaming_smooth_band_low = (
            tuple(frame_smooths["low"].to_numpy(float)) if estimable else ()
        )
        fig._hrgaming_smooth_band_high = (
            tuple(frame_smooths["high"].to_numpy(float)) if estimable else ()
        )
        source = spec.sources[0]
        columns = (
            "record_kind",
            *ED9_BIN_COLUMNS,
            *(column for column in ED9_SMOOTH_COLUMNS if column not in ED9_BIN_COLUMNS),
        )
        return finalize_part(
            fig,
            spec,
            source_counts={source: len(frame_bins) + len(frame_smooths)},
            source_fields={source: columns},
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "build_extended_data_9_part",
    "diagnostic_asset_name",
    "draw_martingale_check",
    "extended_data_9_part_specs",
]
