"""Atomic proportional-hazards diagnostic matrices for Extended Data Figure 8."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from hrgaming.analysis_frames import declared_dataset_modalities
from hrgaming.figures.common.encodings import (
    MODALITY_COLORS,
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
)
from hrgaming.figures.common.layout import TWO_THIRDS_WIDTH_MM
from hrgaming.figures.common.matrix_layout import (
    MATRIX_LABEL_COLOR,
    MATRIX_LABEL_FONTSIZE,
    MATRIX_STATE_TICK_PAD_PT,
    draw_matrix_corner_title,
    draw_matrix_group_header,
    matrix_cell_label,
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
from hrgaming.figures.extended_data_figure_4.panels import matrix_title
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_PH_STATUSES,
    ED8_STATE_ORDER,
    validate_ph_source,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_STATUS_LABELS = MappingProxyType(
    {
        "not_identifiable": "Not identifiable",
        "fit_failed": "Fit failed",
        "invalid_result": "Invalid result",
    }
)
_P_COLOR_MAX = 3.0
_KEY_MODALITY = MappingProxyType(
    {
        "edf8_dnam_ph_matrix": "dnam",
        "edf8_transcriptomic_ph_matrix": "transcriptomic",
        "edf8_proteomic_ph_matrix": "proteomic",
        "edf8_bloodchem_ph_matrix": "bloodchem",
    }
)
_QUANTITY_HEADER = "Proportional-hazards test $P$"


def extended_data_8_part_specs() -> Mapping[str, FigurePartSpec]:
    """Return the immutable four-asset ED8 registry, in the figure modality order.

    Each height is 9.0 mm plus 3.5 mm per frame row of the shared cell grid, for 18, 8, 12
    and 6 rows. Every matrix is two thirds of the page wide, and the four matrices stack in
    one column with a shared left edge.
    """
    declarations = (
        ("edf8_dnam_ph_matrix", TWO_THIRDS_WIDTH_MM, 72.0),
        ("edf8_transcriptomic_ph_matrix", TWO_THIRDS_WIDTH_MM, 37.0),
        ("edf8_proteomic_ph_matrix", TWO_THIRDS_WIDTH_MM, 51.0),
        ("edf8_bloodchem_ph_matrix", TWO_THIRDS_WIDTH_MM, 30.0),
    )
    specs = (
        FigurePartSpec(
            key=key,
            group="extended_data_figure_8",
            width_mm=width,
            height_mm=height,
            title=f"{MODALITY_LABELS[_KEY_MODALITY[key]]} proportional-hazards test P values",
            sources=(f"extended_data_figure_8/{key}.csv",),
            value_grid="none",
        )
        for key, width, height in declarations
    )
    return MappingProxyType({spec.key: spec for spec in specs})


EXTENDED_DATA_8_PART_SPECS = extended_data_8_part_specs()


def _normalization(rows: pd.DataFrame) -> Mapping[str, float]:
    """Return the shared finite raw-P normalization for a complete long family."""
    finite = rows.loc[rows["ph_p"].notna(), "ph_p"].to_numpy(float)
    positive = finite[finite > 0.0]
    zero_floor = (
        max(float(positive.min()) / 10.0, np.nextafter(0.0, 1.0)) if len(positive) else 1e-300
    )
    return MappingProxyType({"vmin": 0.0, "vmax": _P_COLOR_MAX, "zero_floor": zero_floor})


def _state_cmaps() -> Mapping[str, LinearSegmentedColormap]:
    return MappingProxyType(
        {
            state: LinearSegmentedColormap.from_list(f"hrgaming_ed8_{state}", ("#FFFFFF", color))
            for state, color in SCORE_STATE_COLORS.items()
        }
    )


def _cell_gid(dataset: str, clock: str, state: str) -> str:
    return f"ph:cell:{dataset}:{clock}:{state}"


def draw_ph_matrix(
    ax: Axes,
    rows: pd.DataFrame,
    *,
    modality: str,
    normalization: Mapping[str, float] | None = None,
) -> None:
    """Draw one modality's long fixed-state rows on a caller-owned axes."""
    if modality not in MODALITY_COLORS or set(rows["modality"]) != {modality}:
        raise ValueError("PH matrix rows must match one requested modality")
    if set(rows["score_state"]) != set(ED8_STATE_ORDER):
        raise ValueError("PH matrix rows must contain all fixed states")
    normalization = _normalization(rows) if normalization is None else normalization
    cmaps = _state_cmaps()
    zero_floor = normalization["zero_floor"]
    vmax = normalization["vmax"]
    frame_rows = rows.drop_duplicates(["dataset", "clock"], keep="first")
    audit: dict[str, Mapping[str, object]] = {}

    for row_index, frame in enumerate(frame_rows.itertuples(index=False)):
        frame_mask = rows["dataset"].eq(frame.dataset) & rows["clock"].eq(frame.clock)
        state_rows = rows.loc[frame_mask].set_index("score_state", drop=False)
        for state_index, state in enumerate(ED8_STATE_ORDER):
            row = state_rows.loc[state]
            p_value = float(row.ph_p)
            q_value = float(row.q_p)
            status = str(row.ph_status)
            error = str(row.ph_error)
            gid = _cell_gid(str(row.dataset), str(row.clock), state)
            if status == "ok":
                intensity = -np.log10(max(p_value, zero_floor))
                facecolor = cmaps[state](np.clip(intensity / vmax, 0.0, 1.0))
                label = math_p_value(p_value, label=False)
            else:
                intensity = float("nan")
                facecolor = "#E8E8E8"
                label = _STATUS_LABELS[status]
            text_color = matrix_text_color(facecolor)
            cell = Rectangle(
                (state_index - 0.5, row_index - 0.5),
                1.0,
                1.0,
                facecolor=facecolor,
                edgecolor="white",
                linewidth=0.55,
                zorder=1,
            )
            cell.set_gid(gid)
            cell._hrgaming_raw_p = p_value
            cell._hrgaming_q = q_value
            cell._hrgaming_status = status
            cell._hrgaming_error = error
            cell._hrgaming_modality = modality
            ax.add_patch(cell)
            significance_kind = None
            if status == "ok":
                if q_value < 0.05:
                    significance_kind = "q"
                elif p_value < 0.05:
                    significance_kind = "p"
            if significance_kind is not None:
                draw_significance_marker(
                    ax,
                    x=state_index - 0.5,
                    y=row_index - 0.5,
                    kind=significance_kind,
                    gid=(f"ph:{significance_kind}_marker:{row.dataset}:{row.clock}:{state}"),
                    color=matrix_marker_color(text_color),
                )
            text = ax.text(
                state_index,
                row_index,
                transform=matrix_value_transform(ax, marked=significance_kind is not None),
                ha="center",
                va="center",
                color=text_color,
                zorder=4,
                **matrix_cell_label(label, numeric=status == "ok"),
            )
            text.set_gid(f"ph:label:{row.dataset}:{row.clock}:{state}")
            audit[gid] = MappingProxyType(
                {
                    "dataset": str(row.dataset),
                    "clock": str(row.clock),
                    "state": state,
                    "modality": modality,
                    "raw_p": p_value,
                    "q": q_value,
                    "status": status,
                    "error": error,
                    "multiplicity_planned_n": int(row.multiplicity_planned_n),
                    "multiplicity_estimable_n": int(row.multiplicity_estimable_n),
                    "multiplicity_failed_n": int(row.multiplicity_failed_n),
                    "multiplicity_adjustment_policy": str(row.multiplicity_adjustment_policy),
                    "intensity": intensity,
                    "label": label,
                }
            )

    ax.set_xlim(-0.5, len(ED8_STATE_ORDER) - 0.5)
    ax.set_ylim(len(frame_rows) - 0.5, -0.5)
    ax.set_xticks(
        range(len(ED8_STATE_ORDER)), [SCORE_STATE_LABELS[state] for state in ED8_STATE_ORDER]
    )
    ax.xaxis.tick_top()
    ax.tick_params(
        axis="x", length=0, pad=MATRIX_STATE_TICK_PAD_PT, labelsize=MATRIX_LABEL_FONTSIZE
    )
    for tick, state in zip(ax.get_xticklabels(), ED8_STATE_ORDER, strict=True):
        tick.set_color(MATRIX_LABEL_COLOR)
        tick.set_gid(f"ph:header:{state}")
    for state_index, state in enumerate(ED8_STATE_ORDER):
        draw_state_header_rule(
            ax,
            x=float(state_index),
            color=SCORE_STATE_COLORS[state],
            gid=f"ph:header_rule:{state}",
        )
    draw_matrix_group_header(
        ax,
        x=0.5 * (len(ED8_STATE_ORDER) - 1),
        text=_QUANTITY_HEADER,
        gid="ph:quantity_header",
    )
    draw_grouped_frame_labels(
        ax,
        frame_rows.loc[:, ["dataset", "clock"]].itertuples(index=False, name=None),
        gid_prefix="ph",
        fontsize=MATRIX_LABEL_FONTSIZE,
        color=MATRIX_LABEL_COLOR,
        single_group="bracket",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    dataset_values = frame_rows["dataset"].to_numpy()
    for boundary in np.flatnonzero(dataset_values[1:] != dataset_values[:-1]) + 1:
        separator = ax.axhline(boundary - 0.5, color="#555555", linewidth=0.55, zorder=5)
        separator.set_gid(f"ph:dataset_separator:{boundary}")
    ax._hrgaming_cell_audit = MappingProxyType(audit)
    ax._hrgaming_ph_normalization = MappingProxyType(dict(normalization))
    ax._hrgaming_ph_cmaps = cmaps


def build_extended_data_8_part(key: str, *, ph: pd.DataFrame | None = None, atomic: bool = False):
    """Validate the complete PH family and build one unexported ED8 matrix."""
    try:
        spec = EXTENDED_DATA_8_PART_SPECS[key]
        modality = _KEY_MODALITY[key]
    except KeyError as error:
        raise ValueError(f"unknown Extended Data 8 part: {key!r}") from error
    if ph is None:
        raise ValueError(f"part {key!r} requires ph")
    validated = ph.copy() if atomic else validate_ph_source(ph)
    rows = validated.loc[validated["modality"].eq(modality)].copy()
    if atomic:
        if rows.normalization_zero_floor.nunique() != 1:
            raise ValueError("atomic PH normalization must be constant")
        normalization = MappingProxyType(
            {
                "vmin": 0.0,
                "vmax": _P_COLOR_MAX,
                "zero_floor": float(rows.normalization_zero_floor.iloc[0]),
            }
        )
    else:
        normalization = _normalization(validated)

    fig, ax = new_part_figure(spec)
    try:
        draw_ph_matrix(ax, rows, modality=modality, normalization=normalization)
        place_matrix_axes(fig, ax, label_width_mm=ax._hrgaming_frame_label_width_mm)
        draw_matrix_corner_title(
            ax, text=matrix_title(modality, ax._hrgaming_dataset_groups), gid="ph:title"
        )
        value_grid(ax, spec.value_grid)
        fig._hrgaming_modality = modality
        fig._hrgaming_states = ED8_STATE_ORDER
        fig._hrgaming_cell_audit = ax._hrgaming_cell_audit
        fig._hrgaming_ph_normalization = ax._hrgaming_ph_normalization
        fig._hrgaming_ph_cmaps = ax._hrgaming_ph_cmaps
        counts = Counter(rows["ph_status"])
        fig._hrgaming_status_counts = MappingProxyType(
            {status: counts[status] for status in ED8_PH_STATUSES if counts[status]}
        )
        source = spec.sources[0]
        fig._hrgaming_displayed_source_counts = MappingProxyType({source: len(rows)})
        fig._hrgaming_biological_cohort_count = declared_biological_cohort_count()
        fig._hrgaming_cohort_modality_arm_count = sum(
            len(modalities) for modalities in declared_dataset_modalities().values()
        )
        fig._hrgaming_dependence_groups = declared_dependence_groups()
        fig._hrgaming_independent_replications = False
        fig._hrgaming_exploratory = True
        fig._hrgaming_multiplicity_audit = MappingProxyType(
            {
                "planned_n": int(validated["multiplicity_planned_n"].iloc[0]),
                "estimable_n": int(validated["multiplicity_estimable_n"].iloc[0]),
                "failed_n": int(validated["multiplicity_failed_n"].iloc[0]),
                "adjustment_policy": str(validated["multiplicity_adjustment_policy"].iloc[0]),
            }
        )
        return finalize_part(
            fig,
            spec,
            source_counts={source: len(rows)},
            source_fields={source: tuple(rows.columns)},
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "EXTENDED_DATA_8_PART_SPECS",
    "build_extended_data_8_part",
    "draw_ph_matrix",
    "extended_data_8_part_specs",
]
