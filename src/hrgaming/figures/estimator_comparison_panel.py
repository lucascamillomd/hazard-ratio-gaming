"""Shared display for fixed-attack HR ratios, one column per estimator."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, get_args

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.core.hr_metrics import (
    REPORTABLE_FINITE_FIT_STATUSES,
    CoxFitStatus,
    CoxLegacyStatus,
)
from hrgaming.figures.common.axis_contract import (
    decade_tick_formatter,
    decade_ticks,
    tick_label_size,
)
from hrgaming.figures.common.encodings import (
    ESTIMATOR_COLORS,
    ESTIMATOR_LABELS,
    ESTIMATOR_ORDER,
    MODALITY_MARKERS,
    MODALITY_ORDER,
    ZERO_REFERENCE_STYLE,
    display_frame_keys,
    hr_ratio_axis_label,
    interrupt_value_grid,
    value_grid,
)
from hrgaming.figures.common.formatting import quantitative_title
from hrgaming.figures.common.layout import pin_ylabel_mm, place_axes_mm
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.registry import FAMILIES, METHODS
from hrgaming.figures.estimator_comparison import (
    ATTACKS,
    COMPARISON_COLUMNS,
    ESTIMATORS,
    comparison_frame_keys,
)
from hrgaming.frame_grid import table_fixed_states

_KEY_HANDLE_COLOR = "#555555"
_POINT_AREA_PT2 = 10.0
_KEY_CLEARANCE_PT = 1.0
"""Clearance, in points, that every marker keeps from the in-axes modality key."""
_KEY_GRID_GAP_MM = 1.0
"""Space, in millimetres, kept between the modality key and an interrupted grid line."""
_LOG_PAD_FRACTION = 0.05
_MIN_LOG_PAD = 0.2
"""Smallest padding, in decades, added beyond the drawn ratios so that no marker is clipped."""
_FRAME_OFFSET = 0.27
"""Half-width of the fixed per-frame horizontal offsets within one estimator column."""
_MODALITY_GAP_SLOTS = 2
"""Empty offset slots between two modality groups within one estimator column."""
_CANVAS_HEIGHT_MM = 42.0
_PLOT_AREA_MM = {"left": 13.0, "bottom": 4.6, "width": 44.0, "height": 29.0}
"""Plot area, 44 x 29 mm at left 13 mm and bottom 4.6 mm, on the 61 x 42 mm canvas.

The 13 mm left margin holds a plain ``10,000`` tick label and the pinned y label.
"""
_Y_LABEL_X_MM = 3.0
"""Centre line of the y label from the canvas's left edge, shared by ED6a and ED6b."""
_KEY_ROW_OFFSET_MM = 2.6
"""Distance of the key row's centre line above the plot area."""
_X_TICK_LENGTH_PT = 2.0
_X_TICK_WIDTH_PT = 0.5

if tuple(ESTIMATORS) != tuple(ESTIMATOR_ORDER):
    raise RuntimeError("comparison estimators must follow the shared estimator display order")


def validate_comparison_source(source: pd.DataFrame) -> pd.DataFrame:
    """Require one row per comparison frame, attack and estimator, keeping unavailable results."""
    if not isinstance(source, pd.DataFrame) or tuple(source.columns) != COMPARISON_COLUMNS:
        raise ValueError("estimator comparison requires exact source columns")
    expected = {
        (dataset, clock, attack, estimator)
        for dataset, clock in comparison_frame_keys()
        for attack in ATTACKS
        for estimator in ESTIMATORS
    }
    observed = set(
        source[["dataset", "clock", "score_state", "estimator"]].itertuples(index=False, name=None)
    )
    if len(source) != len(expected) or observed != expected:
        raise ValueError("estimator comparison requires every frame, attack and estimator once")
    if not source["status"].isin(("ok", "weakly_identified", "unavailable")).all():
        raise ValueError("estimator comparison status is invalid")
    table_fixed_states(
        source, method_column="attack_method", message="comparison attack metadata differs"
    )
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    for row in source.to_dict(orient="records"):
        if (
            row["modality"] != modalities[(row["dataset"], row["clock"])]
            or row["endpoint"] != endpoints[row["dataset"]]
        ):
            raise ValueError("comparison frame metadata differs from declaration")
        if (
            type(row["n"]) not in (int, np.int64)
            or type(row["n_events"]) not in (int, np.int64)
            or row["n"] <= 0
            or not 0 <= row["n_events"] <= row["n"]
        ):
            raise ValueError("comparison sample/event count is invalid")
        if row["estimator"] == "robust":
            unit, age = "per fixed Z unit", "quadratic age"
        elif row["estimator"] == "residualized":
            unit, age = "per residual-score population SD", "linear age"
        else:
            unit, age = "per score-state population SD", "linear age"
        if (row["hr_unit"], row["age_covariates"]) != (unit, age):
            raise ValueError("comparison estimator unit or age covariates differ")
        if row["estimator"] == "standard":
            expected_algorithm = (
                "analytic_age_blend_reparameterization"
                if row["score_state"] == "age_blend"
                else "cox_newton_raphson"
            )
            if (
                row["original_fit_algorithm"] != "cox_newton_raphson"
                or row["attacked_fit_algorithm"] != expected_algorithm
            ):
                raise ValueError("standard comparison fit provenance differs")
        else:
            algorithm = (
                "linear_age_OLS_then_Cox"
                if row["estimator"] == "residualized"
                else "conditional_percentile_quadratic_age_Cox"
            )
            if (row["original_fit_algorithm"], row["attacked_fit_algorithm"]) != (
                algorithm,
                algorithm,
            ):
                raise ValueError("comparison fit provenance differs")
    if source.groupby(["dataset", "clock"])[["n", "n_events"]].nunique().max().max() != 1:
        raise ValueError("comparison population differs within a frame")
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        tcga = source.loc[source.dataset.eq(dataset)]
        expected = {clock for cohort, clock in declared_frame_keys() if cohort == dataset}
        if set(tcga.clock) != expected or tcga[["n", "n_events"]].drop_duplicates().shape[0] != 1:
            raise ValueError(f"comparison {dataset} clocks must share the patient mask")
    fit_statuses = source[["original_fit_status", "attacked_fit_status"]]
    allowed_statuses = {*get_args(CoxFitStatus), *get_args(CoxLegacyStatus)}
    if not fit_statuses.isin(allowed_statuses).all(axis=None):
        raise ValueError("comparison fit status is invalid")
    ok = fit_statuses.isin(REPORTABLE_FINITE_FIT_STATUSES).all(axis=1)
    if source.loc[ok, "hr_ratio"].isna().any() or not np.isfinite(source.loc[ok, "hr_ratio"]).all():
        raise ValueError("available comparisons require finite ratios")
    if source.loc[~ok, "hr_ratio"].notna().any():
        raise ValueError("unavailable comparisons cannot have ratios")
    for side in ("original", "attacked"):
        hr = source[f"{side}_hr"]
        low = source[f"{side}_ci_low"]
        high = source[f"{side}_ci_high"]
        valid = source[f"{side}_fit_status"].isin(("ok", "weakly_identified"))
        if not (
            np.isfinite(hr[valid]).all()
            and np.isfinite(low[valid]).all()
            and np.isfinite(high[valid]).all()
        ):
            raise ValueError("successful comparison fits require finite uncertainty")
        if not ((low[valid] > 0) & (low[valid] <= hr[valid]) & (hr[valid] <= high[valid])).all():
            raise ValueError("comparison HR intervals must contain positive estimates")
        if (
            source.loc[~valid, [f"{side}_hr", f"{side}_ci_low", f"{side}_ci_high"]]
            .notna()
            .any(axis=None)
        ):
            raise ValueError("failed comparison fit must have missing estimates")
    if not np.allclose(
        source.loc[ok, "hr_ratio"],
        source.loc[ok, "attacked_hr"] / source.loc[ok, "original_hr"],
        rtol=1e-12,
        atol=0,
    ):
        raise ValueError("comparison ratio differs from within-estimator HRs")
    expected_status = np.where(
        ~ok,
        "unavailable",
        np.where(
            source.original_fit_status.eq("weakly_identified")
            | source.attacked_fit_status.eq("weakly_identified"),
            "weakly_identified",
            "ok",
        ),
    )
    if not np.array_equal(source.status.to_numpy(), expected_status):
        raise ValueError("comparison available/unavailable status differs from fitted states")
    return source.copy()


def comparison_spec(figure_number: int) -> Mapping[str, FigurePartSpec]:
    """Declare one atomic comparison asset for the selected attack."""
    if figure_number not in (4, 5):
        raise ValueError("comparison panel must be ED6a or ED6b")
    attack = ATTACKS[figure_number - 4]
    key = f"edf6_{attack}_estimator_comparison"
    spec = FigurePartSpec(
        key=key,
        group="extended_data_figure_6",
        width_mm=61.0,
        height_mm=_CANVAS_HEIGHT_MM,
        title=f"{FAMILIES[METHODS[attack].family].title}: fold change in HR by estimator",
        sources=(f"extended_data_figure_6/{key}.csv",),
        value_grid="y",
    )
    return MappingProxyType({key: spec})


def _log_ratio_limits(ratios: pd.Series) -> tuple[float, float]:
    """Return log10 limits covering every drawn ratio and the ratio-one reference."""
    logs = np.log10(ratios.to_numpy(dtype=float))
    lower = min(float(logs.min()), 0.0) if len(logs) else 0.0
    upper = max(float(logs.max()), 0.0) if len(logs) else 0.0
    pad = max((upper - lower) * _LOG_PAD_FRACTION, _MIN_LOG_PAD)
    return lower - pad, upper + pad


def frame_offsets() -> Mapping[tuple[str, str], float]:
    """Return each declared frame's fixed horizontal offset within an estimator column.

    Frames run in figure display order (modality, then declared dataset, then declared
    clock) across ``[-0.27, 0.27]``, with two empty slots between modality groups so the
    marker shapes read as groups. Both Extended Data Figure 6 panels use the same offsets
    in every estimator column.
    """
    modalities = declared_frame_modalities()
    covered = set(comparison_frame_keys())
    order = tuple(frame for frame in display_frame_keys() if frame in covered)
    groups = [
        modality
        for modality in MODALITY_ORDER
        if modality in {modalities[frame] for frame in order}
    ]
    slots = np.asarray(
        [
            index + _MODALITY_GAP_SLOTS * groups.index(modalities[frame])
            for index, frame in enumerate(order)
        ],
        dtype=float,
    )
    span = float(slots.max() - slots.min()) or 1.0
    positions = -_FRAME_OFFSET + (slots - slots.min()) / span * 2 * _FRAME_OFFSET
    return MappingProxyType(
        {frame: float(position) for frame, position in zip(order, positions, strict=True)}
    )


def _set_decade_ratio_axis(ax: Axes, lower: float, upper: float) -> None:
    """Draw a log ratio axis with nice-step decades in one notation per axis.

    Decades inside the plain window read 1, 10, 100 and 1,000. An axis with a decade outside
    the window writes every decade as a power instead. Both use the 5.5 pt tick size.
    One-decade steps get no minor ticks, because the faint grid marks every labelled
    decade. Wider even steps get one unlabelled minor tick midway.
    """
    ax.set_yscale("log")
    ax.set_ylim(10.0**lower, 10.0**upper)
    majors = decade_ticks(lower, upper)
    ax.yaxis.set_major_locator(FixedLocator((10.0**majors).tolist()))
    formatter = decade_tick_formatter()
    ax.yaxis.set_major_formatter(formatter)
    formatter.set_locs(ax.yaxis.get_majorticklocs())
    step = float(majors[1] - majors[0]) if len(majors) > 1 else 1.0
    if step > 1.0 and step % 2 == 0:
        # Unlabelled minors halfway between the labelled decades.
        half = step / 2
        between = np.arange(math.ceil(lower / half), math.floor(upper / half) + 1) * half
        minors = 10.0 ** between[~np.isin(between, majors)]
        ax.yaxis.set_minor_locator(FixedLocator(minors.tolist()))
    else:
        ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="major", labelsize=tick_label_size(formatter.powers))


def _require_clear_key(fig: Figure, ax: Axes, legend: Legend) -> None:
    """Fail the render if a plotted marker would sit under the modality key above the plot area."""
    fig.canvas.draw()
    key = legend.get_window_extent()
    clearance = _KEY_CLEARANCE_PT * fig.dpi / 72
    for collection in ax.collections:
        offsets = np.asarray(collection.get_offsets(), dtype=float)
        if not isinstance(collection, PathCollection) or not len(offsets):
            continue
        centres = collection.get_offset_transform().transform(offsets)
        radius = float(np.sqrt(np.max(collection.get_sizes()))) / 2 * fig.dpi / 72 + clearance
        covered = (
            (centres[:, 0] + radius >= key.x0)
            & (centres[:, 0] - radius <= key.x1)
            & (centres[:, 1] + radius >= key.y0)
            & (centres[:, 1] - radius <= key.y1)
        )
        if covered.any():
            raise ValueError(
                f"modality key would cover {int(covered.sum())} plotted point(s) of "
                f"{collection.get_gid()}; the upper-right key region must stay empty"
            )


def build_comparison_part(
    key: str, source: pd.DataFrame, *, figure_number: int, atomic: bool = False
):
    """Render one attack's paired ratios without pooling frames."""
    specs = comparison_spec(figure_number)
    if key not in specs:
        raise ValueError(f"unknown Extended Data {figure_number} part: {key!r}")
    source = source.copy() if atomic else validate_comparison_source(source)
    attack = ATTACKS[figure_number - 4]
    displayed = source.loc[source.score_state.eq(attack)]
    fig, ax = new_part_figure(specs[key])
    try:
        place_axes_mm(fig, ax, **_PLOT_AREA_MM)
        offsets = frame_offsets()
        present = set(displayed.modality)
        for position, estimator in enumerate(ESTIMATORS):
            method = displayed.loc[displayed.estimator.eq(estimator)]
            # Draw in modality order, so z-order and gids follow the display order.
            for modality in (m for m in MODALITY_ORDER if m in present):
                group = method.loc[method.modality.eq(modality)]
                if group.empty:
                    continue
                available = group.loc[group.status.ne("unavailable")]
                x = [position + offsets[(row.dataset, row.clock)] for row in available.itertuples()]
                artist = ax.scatter(
                    x,
                    available.hr_ratio,
                    marker=MODALITY_MARKERS[modality],
                    facecolors=ESTIMATOR_COLORS[estimator],
                    edgecolors="white",
                    s=_POINT_AREA_PT2,
                    alpha=0.8,
                    linewidths=0.25,
                    zorder=3,
                )
                artist.set_gid(f"comparison:{attack}:{estimator}:{modality}")
        ax.axhline(1.0, **ZERO_REFERENCE_STYLE, zorder=1).set_gid("reference:ratio_one")
        drawn = displayed.loc[displayed.status.ne("unavailable"), "hr_ratio"]
        _set_decade_ratio_axis(ax, *_log_ratio_limits(drawn))
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylabel(hr_ratio_axis_label(attack))
        pin_ylabel_mm(fig, ax, _Y_LABEL_X_MM)
        # The estimator labels stay black because the points already carry the estimator colour.
        ax.set_xticks(range(len(ESTIMATORS)), [ESTIMATOR_LABELS[name] for name in ESTIMATORS])
        ax.tick_params(axis="x", direction="out", length=_X_TICK_LENGTH_PT, width=_X_TICK_WIDTH_PT)
        value_grid(ax, specs[key].value_grid, skip=(1.0,))
        legend = ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker=MODALITY_MARKERS[modality],
                    linestyle="none",
                    color=_KEY_HANDLE_COLOR,
                    markeredgecolor="white",
                    markeredgewidth=0.25,
                    label={
                        "dnam": "DNAm",
                        "transcriptomic": "RNA",
                        "proteomic": "Protein",
                        "bloodchem": "Blood",
                    }[modality],
                    markersize=math.sqrt(_POINT_AREA_PT2) + 0.4,
                )
                for modality in MODALITY_ORDER
                if modality in present
            ],
            loc="center left",
            bbox_to_anchor=(0.0, 1.0 + _KEY_ROW_OFFSET_MM / _PLOT_AREA_MM["height"]),
            ncol=4,
            columnspacing=1.0,
            handletextpad=0.25,
            handlelength=0.9,
            borderaxespad=0.0,
            borderpad=0.0,
        )
        quantitative_title(ax, FAMILIES[METHODS[attack].family].title, True)
        legend.set_gid("legend:modality")
        _require_clear_key(fig, ax, legend)
        # The key has no frame, so a grid line that meets it stops short and leaves no stub beyond.
        interrupt_value_grid(ax, [legend], gap_mm=_KEY_GRID_GAP_MM)
        audit_fig: Any = fig
        audit_fig._hrgaming_frame_keys = tuple(offsets)
        audit_fig._hrgaming_modalities = tuple(m for m in MODALITY_ORDER if m in present)
        audit_fig._hrgaming_status_counts = MappingProxyType(
            displayed.status.value_counts().to_dict()
        )
        audit_fig._hrgaming_summary_unit = "dataset_clock_frame"
        audit_fig._hrgaming_independent_replications = False
        audit_fig._hrgaming_displayed_source_count = len(displayed)
        return finalize_part(
            fig,
            specs[key],
            source_counts={specs[key].sources[0]: len(displayed)},
            source_fields={specs[key].sources[0]: COMPARISON_COLUMNS},
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise
