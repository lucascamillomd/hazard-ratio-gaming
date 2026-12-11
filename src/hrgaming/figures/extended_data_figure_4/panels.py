"""Atomic HR and HR P-value matrices for Extended Data Figure 4.

The physical cell grid and the cell display rules (text contrast, hatch, marker shift,
header tier and corner title) live in :mod:`hrgaming.figures.common.matrix_layout` and
are shared with the Extended Data Figure 8 matrices.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from hrgaming.analysis_frames import (
    declared_dataset_modalities,
)
from hrgaming.core.hr_metrics import REPORTABLE_FINITE_FIT_STATUSES
from hrgaming.figures.common.axis_contract import plain_number
from hrgaming.figures.common.encodings import (
    ESTIMATOR_LABELS,
    ESTIMATOR_UNITS,
    MODALITY_LABELS,
    SCORE_STATE_COLORS,
    SCORE_STATE_LABELS,
    declared_biological_cohort_count,
    declared_dependence_groups,
    value_grid,
)
from hrgaming.figures.common.formatting import (
    draw_grouped_frame_labels,
    draw_significance_marker,
    draw_state_header_rule,
    math_p_value,
    math_scientific,
)
from hrgaming.figures.common.layout import ED4_WIDTH_MM
from hrgaming.figures.common.matrix_layout import (
    MATRIX_HATCH_LINEWIDTH,
    MATRIX_LABEL_COLOR,
    MATRIX_LABEL_FONTSIZE,
    MATRIX_STATE_TICK_PAD_PT,
    draw_matrix_corner_title,
    draw_matrix_group_header,
    matrix_cell_label,
    matrix_hatch_color,
    matrix_marker_color,
    matrix_text_color,
    matrix_value_transform,
    place_matrix_axes,
)
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.power_ticks import install_power_ticks
from hrgaming.figures.extended_data_figure_4.data import (
    ED4_ADJUSTMENT_POLICY,
    ED4_COLUMNS,
    ED4_ESTIMATOR_ORDER,
    ED4_STATE_ORDER,
    ed3_planned_family_n,
    validate_hr_pvalue_sources,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_STATUS_LABELS = MappingProxyType(
    {
        "invalid_analysis_frame": "Invalid frame",
        "not_identifiable": "Not identifiable",
        "no_within_age_variation": "No within-age variation",
        "constant_score": "Constant score",
        "fit_failed": "Fit failed",
        "nonfinite_estimate": "Nonfinite",
        "invalid_result": "Invalid result",
    }
)
_P_COLOR_MAX = 3.0
_HR_COLOR_MAX = float(np.log10(5.0))
_ESTIMATOR_GUTTER = 0.16
_PLAIN_HR_MAX = 100_000.0
"""Rounded HRs below this value print as plain numerals with thousands separators."""
_KEY_MODALITY = MappingProxyType(
    {
        "edf4_dnam_hr_matrix": "dnam",
        "edf4_transcriptomic_hr_matrix": "transcriptomic",
        "edf4_proteomic_hr_matrix": "proteomic",
        "edf4_bloodchem_hr_matrix": "bloodchem",
        "edf4_dnam_hr_pvalue_matrix": "dnam",
        "edf4_transcriptomic_hr_pvalue_matrix": "transcriptomic",
        "edf4_proteomic_hr_pvalue_matrix": "proteomic",
        "edf4_bloodchem_hr_pvalue_matrix": "bloodchem",
    }
)


def _estimator_header(estimator: str, value_kind: str) -> str:
    """Name an estimator with its HR unit, adding the quantity when the cells hold P values."""
    header = f"{ESTIMATOR_LABELS[estimator]} {ESTIMATOR_UNITS[estimator]}"
    return f"{header}, $P$" if value_kind == "pvalue" else header


def _column_position(estimator_index: int, state_index: int) -> float:
    """Return one matrix-column centre with a gutter between estimators."""
    return (
        estimator_index * len(ED4_STATE_ORDER) + state_index + estimator_index * _ESTIMATOR_GUTTER
    )


def extended_data_4_part_specs() -> Mapping[str, FigurePartSpec]:
    """Return the immutable eight-asset ED4 registry.

    The hazard-ratio matrices come first and the P-value matrices second, each in the
    figure modality order (DNAm, Transcriptomics, Proteomics, Blood chemistry). Heights
    follow the shared cell grid, 9.0 + 3.5 mm per frame row (18, 8, 12 and 6 rows).
    """
    declarations = (
        ("edf4_dnam_hr_matrix", ED4_WIDTH_MM, 72.0),
        ("edf4_transcriptomic_hr_matrix", ED4_WIDTH_MM, 37.0),
        ("edf4_proteomic_hr_matrix", ED4_WIDTH_MM, 51.0),
        ("edf4_bloodchem_hr_matrix", ED4_WIDTH_MM, 30.0),
        ("edf4_dnam_hr_pvalue_matrix", ED4_WIDTH_MM, 72.0),
        ("edf4_transcriptomic_hr_pvalue_matrix", ED4_WIDTH_MM, 37.0),
        ("edf4_proteomic_hr_pvalue_matrix", ED4_WIDTH_MM, 51.0),
        ("edf4_bloodchem_hr_pvalue_matrix", ED4_WIDTH_MM, 30.0),
    )
    specs = (
        FigurePartSpec(
            key=key,
            group="extended_data_figure_4",
            width_mm=width,
            height_mm=height,
            title=(
                f"{MODALITY_LABELS[_KEY_MODALITY[key]]} hazard-ratio P values"
                if "pvalue" in key
                else f"{MODALITY_LABELS[_KEY_MODALITY[key]]} hazard ratios"
            ),
            sources=(f"extended_data_figure_4/{key}.csv",),
            value_grid="none",
        )
        for key, width, height in declarations
    )
    return MappingProxyType({spec.key: spec for spec in specs})


EXTENDED_DATA_4_PART_SPECS = extended_data_4_part_specs()


def _bounded_cell_hatching(fig, ax) -> None:
    """Draw diagonal weak-fit strokes inside cells, with clearance around text.

    Explicit line segments replace the hatch pattern, whose PDF tiles can extend beyond
    the page. The strokes stop short of each value, so the values stay editable text and
    the weak-fit marking stays visible.
    """
    install_power_ticks(fig)
    cells = [cell for cell in ax.patches if cell.get_hatch()]
    for cell in cells:
        cell.set_hatch(None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    padding = 2.0 * fig.dpi / 72.0
    boxes = [text.get_window_extent(renderer).padded(padding) for text in ax.texts]
    pitch = 4.0 * fig.dpi / 72.0
    for cell in cells:
        box = cell.get_window_extent(renderer)
        segments = []
        for start in np.arange(box.x0 - box.height, box.x1, pitch):
            x0, x1 = max(start, box.x0), min(start + box.height, box.x1)
            first = np.array([x0, box.y0 + x0 - start])
            last = np.array([x1, box.y0 + x1 - start])
            delta = last - first
            if np.any(delta <= 0):
                continue
            intervals = [(0.0, 1.0)]
            for text_box in boxes:
                lower = (np.array([text_box.x0, text_box.y0]) - first) / delta
                upper = (np.array([text_box.x1, text_box.y1]) - first) / delta
                lo, hi = max(0.0, float(lower.max())), min(1.0, float(upper.min()))
                if lo >= hi:
                    continue
                intervals = [
                    piece
                    for a, b in intervals
                    for piece in ((a, min(b, lo)), (max(a, hi), b))
                    if piece[1] > piece[0]
                ]
            segments.extend(
                ax.transData.inverted().transform([first + a * delta, first + b * delta])
                for a, b in intervals
            )
        strokes = LineCollection(
            segments,
            colors=matrix_hatch_color(cell.get_facecolor()),
            linewidths=MATRIX_HATCH_LINEWIDTH,
            zorder=2,
        )
        strokes.set_gid(cell.get_gid().replace(":cell:", ":hatch:"))
        ax.add_collection(strokes)


def _p_normalization(rows: pd.DataFrame) -> Mapping[str, float]:
    finite = rows.loc[rows.raw_p.notna(), "raw_p"].to_numpy(float)
    positive = finite[finite > 0.0]
    floor = max(float(positive.min()) / 10.0, np.nextafter(0.0, 1.0)) if len(positive) else 1e-300
    return MappingProxyType({"vmin": 0.0, "vmax": _P_COLOR_MAX, "zero_floor": floor})


def _hr_normalization(rows: pd.DataFrame) -> Mapping[str, float]:
    finite = rows.loc[rows.hr.notna(), "hr"].to_numpy(float)
    if len(finite) == 0 or not np.isfinite(finite).all() or np.any(finite <= 0.0):
        raise ValueError("estimable HR values must be finite and positive")
    return MappingProxyType({"vmin": 0.0, "vmax": _HR_COLOR_MAX})


def _compact_hr(value: float) -> str:
    """Write one positive HR as mathtext.

    From 0.001 to below 100,000 (after rounding) the HR keeps three significant figures,
    trailing zeros included, and from 1,000 a thousands separator (``$37{,}200$``, which
    mathtext sets without punctuation spacing); outside that range it is a
    two-significant-figure power of ten. A rounded mantissa of 1.0 is kept, because a
    bare power would read as exact.
    """
    rounded = float(f"{value:.3g}")
    if 1000.0 <= rounded < _PLAIN_HR_MAX:
        return f"${plain_number(rounded, decimals=0).replace(',', '{,}')}$"
    if 0.001 <= rounded < 1000.0:
        decimals = max(0, 2 - math.floor(math.log10(rounded)))
        return f"${rounded:.{decimals}f}$"
    exponent = math.floor(math.log10(value))
    mantissa = round(value / 10.0**exponent, 1)
    if mantissa >= 10.0:
        mantissa = 1.0
        exponent += 1
    return math_scientific(f"{mantissa:.1f}", exponent)


def _state_cmaps() -> Mapping[str, LinearSegmentedColormap]:
    return MappingProxyType(
        {
            state: LinearSegmentedColormap.from_list(f"hrgaming_ed3_{state}", ("#FFFFFF", color))
            for state, color in SCORE_STATE_COLORS.items()
        }
    )


def _draw_matrix(
    ax: Axes,
    rows: pd.DataFrame,
    *,
    modality: str,
    normalization: Mapping[str, float],
    value_kind: str,
) -> None:
    """Draw one modality's two-estimator by three-state matrix."""
    if value_kind not in {"pvalue", "hr"}:
        raise ValueError("matrix value kind must be pvalue or hr")
    if set(rows.modality) != {modality}:
        raise ValueError("HR matrix rows must match one requested modality")
    prefix = "hr_p" if value_kind == "pvalue" else "hr_value"
    cmaps = _state_cmaps()
    frame_rows = rows.drop_duplicates(["dataset", "clock"], keep="first")
    audit: dict[str, Mapping[str, object]] = {}
    floor = normalization.get("zero_floor", np.nan)
    vmax = normalization["vmax"]
    for row_index, frame in enumerate(frame_rows.itertuples(index=False)):
        frame_mask = rows.dataset.eq(frame.dataset) & rows.clock.eq(frame.clock)
        lookup = rows.loc[frame_mask].set_index(["estimator", "score_state"], drop=False)
        for estimator_index, estimator in enumerate(ED4_ESTIMATOR_ORDER):
            for state_index, state in enumerate(ED4_STATE_ORDER):
                column = _column_position(estimator_index, state_index)
                row = lookup.loc[(estimator, state)]
                raw_p, q_p = float(row.raw_p), float(row.q_p)
                hr = float(row.hr)
                status, error = str(row.fit_status), str(row.fit_error)
                gid = f"{prefix}:cell:{estimator}:{row.dataset}:{row.clock}:{state}"
                numeric = status in REPORTABLE_FINITE_FIT_STATUSES
                if numeric:
                    if value_kind == "pvalue":
                        intensity = -np.log10(max(raw_p, floor))
                        label = math_p_value(raw_p, label=False)
                    else:
                        intensity = abs(np.log10(hr))
                        label = _compact_hr(hr)
                    facecolor = cmaps[state](np.clip(intensity / vmax, 0.0, 1.0))
                else:
                    intensity, facecolor = float("nan"), "#E8E8E8"
                    label = _STATUS_LABELS[status]
                text_color = matrix_text_color(facecolor)
                cell = Rectangle(
                    (column - 0.5, row_index - 0.5),
                    1.0,
                    1.0,
                    facecolor=facecolor,
                    edgecolor="white",
                    linewidth=0.55,
                    zorder=1,
                )
                if status == "weakly_identified":
                    cell.set_hatch("//")
                    cell.set_hatchcolor(matrix_hatch_color(facecolor))
                    cell.set_hatch_linewidth(MATRIX_HATCH_LINEWIDTH)
                cell.set_gid(gid)
                cell._hrgaming_estimator = estimator
                cell._hrgaming_state = state
                cell._hrgaming_status = status
                if value_kind == "pvalue":
                    cell._hrgaming_raw_p = raw_p
                    cell._hrgaming_q = q_p
                else:
                    cell._hrgaming_hr = hr
                    cell._hrgaming_raw_p = raw_p
                ax.add_patch(cell)
                significance_kind = None
                if status in REPORTABLE_FINITE_FIT_STATUSES:
                    if q_p < 0.05:
                        significance_kind = "q"
                    elif raw_p < 0.05:
                        significance_kind = "p"
                if significance_kind is not None:
                    draw_significance_marker(
                        ax,
                        x=column - 0.5,
                        y=row_index - 0.5,
                        kind=significance_kind,
                        gid=(
                            f"{prefix}:{significance_kind}_marker:"
                            f"{estimator}:{row.dataset}:{row.clock}:{state}"
                        ),
                        color=matrix_marker_color(text_color),
                    )
                label_artist = ax.text(
                    column,
                    row_index,
                    transform=matrix_value_transform(ax, marked=significance_kind is not None),
                    ha="center",
                    va="center",
                    color=text_color,
                    zorder=4,
                    **matrix_cell_label(label, numeric=numeric),
                )
                label_artist.set_gid(
                    f"{prefix}:label:{estimator}:{row.dataset}:{row.clock}:{state}"
                )
                evidence = {
                    "dataset": str(row.dataset),
                    "clock": str(row.clock),
                    "modality": modality,
                    "estimator": estimator,
                    "state": state,
                    "status": status,
                    "error": error,
                    "intensity": intensity,
                    "label": label,
                    "multiplicity_planned_n": int(row.multiplicity_planned_n),
                    "multiplicity_estimable_n": int(row.multiplicity_estimable_n),
                    "multiplicity_failed_n": int(row.multiplicity_failed_n),
                    "multiplicity_adjustment_policy": str(row.multiplicity_adjustment_policy),
                }
                if value_kind == "pvalue":
                    evidence.update({"raw_p": raw_p, "q": q_p})
                else:
                    evidence.update({"hr": hr, "raw_p": raw_p, "q": q_p})
                audit[gid] = MappingProxyType(evidence)
    columns = [
        (estimator, state, _column_position(estimator_index, state_index))
        for estimator_index, estimator in enumerate(ED4_ESTIMATOR_ORDER)
        for state_index, state in enumerate(ED4_STATE_ORDER)
    ]
    column_positions = [position for _, _, position in columns]
    ax.set_xlim(column_positions[0] - 0.5, column_positions[-1] + 0.5)
    ax.set_ylim(len(frame_rows) - 0.5, -0.5)
    ax.set_xticks(column_positions, [SCORE_STATE_LABELS[state] for _, state, _ in columns])
    ax.xaxis.tick_top()
    ax.tick_params(
        axis="x", length=0, pad=MATRIX_STATE_TICK_PAD_PT, labelsize=MATRIX_LABEL_FONTSIZE
    )
    for tick, (estimator, state, _) in zip(ax.get_xticklabels(), columns, strict=True):
        tick.set_color(MATRIX_LABEL_COLOR)
        tick.set_gid(f"{prefix}:header:{estimator}:{state}")
    for estimator, state, position in columns:
        draw_state_header_rule(
            ax,
            x=position,
            color=SCORE_STATE_COLORS[state],
            gid=f"{prefix}:header_rule:{estimator}:{state}",
        )
    for estimator_index, estimator in enumerate(ED4_ESTIMATOR_ORDER):
        estimator_positions = [
            _column_position(estimator_index, state_index)
            for state_index in range(len(ED4_STATE_ORDER))
        ]
        draw_matrix_group_header(
            ax,
            x=float(np.mean(estimator_positions)),
            text=_estimator_header(estimator, value_kind),
            gid=f"{prefix}:estimator_header:{estimator}",
        )
    standard_right = _column_position(0, len(ED4_STATE_ORDER) - 1) + 0.5
    robust_left = _column_position(1, 0) - 0.5
    ax._hrgaming_estimator_gutter = MappingProxyType(
        {
            "left": standard_right,
            "right": robust_left,
            "width": robust_left - standard_right,
        }
    )
    draw_grouped_frame_labels(
        ax,
        frame_rows.loc[:, ["dataset", "clock"]].itertuples(index=False, name=None),
        gid_prefix=prefix,
        fontsize=MATRIX_LABEL_FONTSIZE,
        color=MATRIX_LABEL_COLOR,
        single_group="bracket",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    x_low, x_high = ax.get_xlim()
    block_spans = {"standard": (x_low, standard_right), "robust": (robust_left, x_high)}
    dataset_values = frame_rows.dataset.to_numpy()
    for boundary in np.flatnonzero(dataset_values[1:] != dataset_values[:-1]) + 1:
        for estimator in ED4_ESTIMATOR_ORDER:
            separator = ax.plot(
                block_spans[estimator],
                (boundary - 0.5, boundary - 0.5),
                color="#555555",
                linewidth=0.55,
                solid_capstyle="butt",
                zorder=5,
            )[0]
            separator.set_gid(f"{prefix}:dataset_separator:{boundary}:{estimator}")
    ax._hrgaming_cell_audit = MappingProxyType(audit)
    ax._hrgaming_matrix_normalization = MappingProxyType(dict(normalization))
    ax._hrgaming_matrix_cmaps = cmaps


def matrix_title(modality: str, groups=None) -> str:
    """Return the modality title. The left bracket names every cohort, a lone one included."""
    del groups
    return MODALITY_LABELS[modality]


def draw_hr_pvalue_matrix(
    ax: Axes, rows: pd.DataFrame, *, modality: str, normalization: Mapping[str, float]
) -> None:
    """Draw one modality's two-estimator by three-state P-value matrix."""
    _draw_matrix(ax, rows, modality=modality, normalization=normalization, value_kind="pvalue")


def draw_hr_value_matrix(
    ax: Axes, rows: pd.DataFrame, *, modality: str, normalization: Mapping[str, float]
) -> None:
    """Draw one modality's two-estimator by three-state HR matrix."""
    _draw_matrix(ax, rows, modality=modality, normalization=normalization, value_kind="hr")


def build_extended_data_4_part(
    key: str,
    *,
    intervals: pd.DataFrame | None = None,
    diagnostics: pd.DataFrame | None = None,
    matrix: pd.DataFrame | None = None,
    atomic: bool = False,
):
    """Validate both source families and build one unexported ED4 matrix."""
    try:
        spec = EXTENDED_DATA_4_PART_SPECS[key]
        modality = _KEY_MODALITY[key]
    except KeyError as error:
        raise ValueError(f"unknown Extended Data 4 part: {key!r}") from error
    if atomic:
        if matrix is None or intervals is not None or diagnostics is not None:
            raise ValueError(f"part {key!r} requires only its atomic matrix")
        validated = matrix.copy()
    else:
        if intervals is None or diagnostics is None or matrix is not None:
            raise ValueError(f"part {key!r} requires intervals and diagnostics")
        validated = validate_hr_pvalue_sources(intervals, diagnostics)
    family_audit: dict[str, Mapping[str, object]] = {}
    for estimator in ED4_ESTIMATOR_ORDER:
        family = validated.loc[validated.estimator.eq(estimator)]
        audit_values = {
            "planned_n": family.multiplicity_planned_n.unique(),
            "estimable_n": family.multiplicity_estimable_n.unique(),
            "failed_n": family.multiplicity_failed_n.unique(),
            "adjustment_policy": family.multiplicity_adjustment_policy.unique(),
        }
        if any(len(values) != 1 for values in audit_values.values()):
            raise ValueError(f"{estimator} multiplicity audit fields must be constant")
        planned_n = int(audit_values["planned_n"][0])
        estimable_n = int(audit_values["estimable_n"][0])
        failed_n = int(audit_values["failed_n"][0])
        adjustment_policy = str(audit_values["adjustment_policy"][0])
        if (
            planned_n != ed3_planned_family_n()
            or planned_n != estimable_n + failed_n
            or adjustment_policy != ED4_ADJUSTMENT_POLICY
        ):
            raise ValueError(f"{estimator} multiplicity audit is internally inconsistent")
        family_audit[estimator] = MappingProxyType(
            {
                "planned_n": planned_n,
                "estimable_n": estimable_n,
                "failed_n": failed_n,
                "adjustment_policy": adjustment_policy,
            }
        )
    rows = validated.loc[validated.modality.eq(modality)].copy()
    value_kind = "pvalue" if "pvalue" in key else "hr"
    normalization = (
        _p_normalization(validated) if value_kind == "pvalue" else _hr_normalization(validated)
    )
    fig, ax = new_part_figure(spec)
    try:
        if value_kind == "pvalue":
            draw_hr_pvalue_matrix(ax, rows, modality=modality, normalization=normalization)
            prefix = "hr_p"
        else:
            draw_hr_value_matrix(ax, rows, modality=modality, normalization=normalization)
            prefix = "hr_value"
        place_matrix_axes(fig, ax, label_width_mm=ax._hrgaming_frame_label_width_mm)
        draw_matrix_corner_title(
            ax, text=matrix_title(modality, ax._hrgaming_dataset_groups), gid=f"{prefix}:title"
        )
        value_grid(ax, spec.value_grid)
        fig._hrgaming_modality = modality
        fig._hrgaming_estimators = ED4_ESTIMATOR_ORDER
        fig._hrgaming_states = ED4_STATE_ORDER
        fig._hrgaming_cell_audit = ax._hrgaming_cell_audit
        fig._hrgaming_matrix_value_kind = value_kind
        fig._hrgaming_matrix_normalization = ax._hrgaming_matrix_normalization
        fig._hrgaming_matrix_cmaps = ax._hrgaming_matrix_cmaps
        fig._hrgaming_estimator_gutter = ax._hrgaming_estimator_gutter
        fig._hrgaming_status_counts = MappingProxyType(dict(Counter(rows.fit_status)))
        fig._hrgaming_biological_cohort_count = declared_biological_cohort_count()
        fig._hrgaming_cohort_modality_arm_count = sum(
            len(arms) for arms in declared_dataset_modalities().values()
        )
        fig._hrgaming_dependence_groups = declared_dependence_groups()
        fig._hrgaming_summary_unit = "dataset_clock_frame"
        fig._hrgaming_independent_replications = False
        fig._hrgaming_multiplicity_family_audit = MappingProxyType(family_audit)
        _bounded_cell_hatching(fig, ax)
        source = spec.sources[0]
        fig._hrgaming_displayed_source_counts = MappingProxyType({source: len(rows)})
        return finalize_part(
            fig,
            spec,
            source_counts={source: len(rows)},
            source_fields={source: ("record_kind", *ED4_COLUMNS)},
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "EXTENDED_DATA_4_PART_SPECS",
    "build_extended_data_4_part",
    "draw_hr_pvalue_matrix",
    "draw_hr_value_matrix",
    "extended_data_4_part_specs",
    "matrix_title",
]
