"""Atomic signed R2_D dose and HR-ratio assets for Extended Data Figure 3.

Extended Data 3 is the exploratory Royston-Sauerbrei R2_D supplement. Its eight dose
panels mirror the Extended Data 2 dose-C panels and its two scatters mirror the Main
Figure 2 HR-ratio-versus-ΔC panels, so asset keys embed the registry method key and the
declared modality exactly as those groups do.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_modalities,
    declared_frame_keys,
)
from hrgaming.configuration import QuartilesConfig, SweepsConfig
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.figures.common.axis_contract import HR_SHORT_AXIS_LABEL
from hrgaming.figures.common.encodings import (
    MODALITY_LABELS,
    MODALITY_ORDER,
    biological_cohort_count,
    declared_biological_cohort_count,
    declared_dependence_groups,
)
from hrgaming.figures.common.layout import place_axes_mm
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    ValueGridAxis,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.registry import (
    FAMILIES,
    METHODS,
    MethodSpec,
    main_eligible_methods,
)
from hrgaming.figures.common.style import MATH_SCRIPT_PARENT_PT
from hrgaming.figures.extended_data_figure_2.panels import (
    DOSE_CANVAS_MM,
    DOSE_PLOT_AREA_MM,
    draw_complete_dose,
)
from hrgaming.figures.extended_data_figure_3.data import (
    R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_SUMMARY_COLUMNS,
    validate_extended_data_3_dose_sources,
    validate_extended_data_3_effects,
)
from hrgaming.figures.main_figure_2.effects import draw_hr_ratio_vs_delta_c

_GROUP = "extended_data_figure_3"
_DOSE_METHODS = ("monotone", "age_blend")
DELTA_R2D_AXIS_LABEL = r"$\Delta {R^2}_D$"
"""Δ R²_D axis label, with the subscript after the square as on the dose y axes."""
_ROLES = ("r2d_dose_detail", "r2d_dose_summary", "r2d_effects")
SCATTER_CANVAS_MM = (91.5, 40.0)
"""Canvas of the HR-ratio scatter, sized for the 6 and 5.5 pt type tiers."""
SCATTER_PLOT_AREA_MM = MappingProxyType(
    {"left": 13.5, "bottom": 8.8, "width": 76.0, "height": 25.0}
)
"""Plot area of the HR-ratio scatter, 76 x 25 mm at left 13.5 mm and bottom 8.8 mm."""


def _eligible(methods: Mapping[str, MethodSpec]) -> Mapping[str, MethodSpec]:
    """Return the main-eligible methods with a declared dose sweep, in registry order."""
    eligible = main_eligible_methods(methods)
    return MappingProxyType({key: spec for key, spec in eligible.items() if key in _DOSE_METHODS})


def _spec(
    key: str,
    *,
    canvas_mm: tuple[float, float],
    title: str,
    value_grid: ValueGridAxis,
) -> FigurePartSpec:
    return FigurePartSpec(
        key=key,
        group=_GROUP,
        width_mm=canvas_mm[0],
        height_mm=canvas_mm[1],
        title=title,
        sources=(f"{_GROUP}/{key}.csv",),
        value_grid=value_grid,
    )


def extended_data_3_part_specs(
    methods: Mapping[str, MethodSpec] = METHODS,
) -> Mapping[str, FigurePartSpec]:
    """Return method-major dose specs followed by one HR-ratio scatter per method."""
    eligible = _eligible(methods)
    specs = [
        _spec(
            f"edf3_{method.key}_{modality}_dose_r2d",
            canvas_mm=DOSE_CANVAS_MM,
            title=f"{method.short_label}: {MODALITY_LABELS[modality]} signed R²_D",
            value_grid="y",
        )
        for method in eligible.values()
        for modality in MODALITY_ORDER
    ]
    specs.extend(
        _spec(
            f"edf3_{method.key}_hr_ratio_vs_delta_r2d",
            canvas_mm=SCATTER_CANVAS_MM,
            title=f"{method.short_label}: fold change in HR versus change in signed R²_D",
            value_grid="both",
        )
        for method in eligible.values()
    )
    return MappingProxyType({spec.key: spec for spec in specs})


EXTENDED_DATA_3_PART_SPECS = extended_data_3_part_specs()


def _targets(
    methods: Mapping[str, MethodSpec],
) -> Mapping[str, tuple[str, MethodSpec, str | None]]:
    """Map each asset key to its family, method and (dose panels only) modality."""
    eligible = _eligible(methods)
    targets: dict[str, tuple[str, MethodSpec, str | None]] = {
        f"edf3_{method.key}_{modality}_dose_r2d": ("dose", method, modality)
        for method in eligible.values()
        for modality in MODALITY_ORDER
    }
    targets.update(
        {
            f"edf3_{method.key}_hr_ratio_vs_delta_r2d": ("scatter", method, None)
            for method in eligible.values()
        }
    )
    return MappingProxyType(targets)


def _require_roles(key: str, declared: tuple[str, ...], inputs: Mapping[str, object]) -> None:
    for role in _ROLES:
        supplied = inputs[role] is not None
        if role in declared and not supplied:
            raise ValueError(f"part {key!r} requires {role}")
        if role not in declared and supplied:
            raise ValueError(f"part {key!r} does not declare {role}")


def _attach_frame_scope(fig, frames: pd.DataFrame) -> None:
    """Record that the summary unit is the dependent analysis frame, not the cohort."""
    inventory = frames.loc[:, ["dataset", "clock"]].drop_duplicates()
    fig._hrgaming_summary_unit = "dataset_clock_frame"
    fig._hrgaming_frame_count = len(inventory)
    fig._hrgaming_biological_cohort_count = biological_cohort_count(inventory["dataset"])
    fig._hrgaming_total_biological_cohort_count = declared_biological_cohort_count()
    fig._hrgaming_cohort_modality_arm_count = sum(
        len(arms) for arms in declared_dataset_modalities().values()
    )
    fig._hrgaming_dependence_groups = declared_dependence_groups()
    fig._hrgaming_independent_replications = False


def _draw_dose(fig, ax, spec, detail, summary, method, modality):
    # Use the Extended Data 2 dose plot area so that the dose grids of the two figures match.
    place_axes_mm(fig, ax, **DOSE_PLOT_AREA_MM)
    draw_complete_dose(
        ax,
        detail,
        summary,
        method=method,
        modality=modality,
        metric="R2D",
        grid=spec.value_grid,
    )
    source = spec.sources[0]
    fig._hrgaming_method = method.key
    fig._hrgaming_modality = modality
    fig._hrgaming_metric = "signed_R2_D"
    fig._hrgaming_null_floor = ax._hrgaming_null_floor
    fig._hrgaming_nonestimable_count = ax._hrgaming_nonestimable_count
    fig._hrgaming_summary_counts = ax._hrgaming_summary_counts
    fig._hrgaming_displayed_source_counts = {source: len(detail) + len(summary)}
    _attach_frame_scope(fig, detail)
    fields = (
        "record_kind",
        *R2D_DOSE_DETAIL_COLUMNS,
        *(column for column in R2D_DOSE_SUMMARY_COLUMNS if column not in R2D_DOSE_DETAIL_COLUMNS),
    )
    return {source: len(detail) + len(summary)}, {source: fields}


def _draw_scatter(fig, ax, spec, effects, method, methods, quartiles):
    # Draw with the shared Main Figure 2 drawer, inside the half-page frame of Extended Data 3.
    place_axes_mm(fig, ax, **SCATTER_PLOT_AREA_MM)
    # The drawn title is the bare state. The descriptive title stays in the spec metadata.
    draw_hr_ratio_vs_delta_c(
        ax,
        effects,
        method=method.key,
        title=FAMILIES[method.family].title,
        y_label=f"Fold change in {HR_SHORT_AXIS_LABEL}",
        delta_column="delta_signed_r2d",
        x_label=DELTA_R2D_AXIS_LABEL,
        methods=methods,
        quartiles=quartiles,
        grid=spec.value_grid,
    )
    # The Delta label has scripts, which need the script-floor parent size.
    ax.xaxis.label.set_fontsize(MATH_SCRIPT_PARENT_PT)
    source = spec.sources[0]
    shown = (
        effects["method"].eq(method.key)
        & reportable_finite_estimate_mask(effects["fit_status"])
        & np.isfinite(effects["delta_signed_r2d"])
        & np.isfinite(effects["log10_hr_ratio"])
    )
    fig._hrgaming_displayed_source_counts = {source: int(shown.sum())}
    fig._hrgaming_methods = (method.key,)
    fig._hrgaming_modalities = MODALITY_ORDER
    fig._hrgaming_not_estimable_r2d_count = int(
        effects.loc[effects["method"].eq(method.key), "delta_signed_r2d"].isna().sum()
    )
    _attach_frame_scope(fig, effects)
    return {source: len(effects)}, {source: tuple(effects.columns)}


def build_extended_data_3_part(
    key: str,
    *,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
    r2d_dose_detail: pd.DataFrame | None = None,
    r2d_dose_summary: pd.DataFrame | None = None,
    r2d_effects: pd.DataFrame | None = None,
    methods: Mapping[str, MethodSpec] = METHODS,
    atomic: bool = False,
):
    """Validate declared inputs and build one unexported Extended Data 3 asset.

    Args:
        key: Registered Extended Data 3 asset key.
        quartiles: Configured summary probabilities (the dose band and the constant-Δ
            summary).
        sweeps: Declared dose grid, used to validate shared dose sources.
        r2d_dose_detail: Per-frame signed R2_D dose rows (dose panels).
        r2d_dose_summary: Per-modality median/IQR and null floor rows (dose panels).
        r2d_effects: Per-frame Δ signed R2_D and HR-ratio rows (scatters).
        methods: Method catalog; defaults to the registry.
        atomic: Whether the inputs are one asset's already-checked atomic CSV.

    Returns:
        The finalized, unexported figure.

    Raises:
        ValueError: If the key is unknown, a declared source is missing or an undeclared
            one is supplied, or a source fails validation.
    """
    eligible = _eligible(methods)
    specs = extended_data_3_part_specs(eligible)
    try:
        spec = specs[key]
    except KeyError as error:
        raise ValueError(f"unknown Extended Data 3 part: {key!r}") from error
    family, method, modality = _targets(eligible)[key]
    inputs = {
        "r2d_dose_detail": r2d_dose_detail,
        "r2d_dose_summary": r2d_dose_summary,
        "r2d_effects": r2d_effects,
    }
    if family == "dose":
        _require_roles(key, ("r2d_dose_detail", "r2d_dose_summary"), inputs)
        detail, summary = cast(pd.DataFrame, r2d_dose_detail), cast(pd.DataFrame, r2d_dose_summary)
        detail, summary = (
            (detail.copy(), summary.copy())
            if atomic
            else validate_extended_data_3_dose_sources(detail, summary, quartiles, sweeps)
        )
        detail = detail.loc[detail["method"].eq(method.key) & detail["modality"].eq(modality)]
        summary = summary.loc[summary["method"].eq(method.key) & summary["modality"].eq(modality)]
    else:
        _require_roles(key, ("r2d_effects",), inputs)
        effects = cast(pd.DataFrame, r2d_effects)
        effects = effects.copy() if atomic else validate_extended_data_3_effects(effects)
        if set(effects.loc[:, ["dataset", "clock"]].itertuples(index=False, name=None)) != set(
            declared_frame_keys()
        ):
            raise ValueError(f"part {key!r} requires every declared analysis frame")
    fig, ax = new_part_figure(spec)
    try:
        if family == "dose":
            counts, fields = _draw_dose(
                fig, ax, spec, detail.copy(), summary.copy(), method, modality
            )
        else:
            counts, fields = _draw_scatter(fig, ax, spec, effects, method, eligible, quartiles)
        return finalize_part(
            fig,
            spec,
            source_counts=counts,
            source_fields=fields,
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "DELTA_R2D_AXIS_LABEL",
    "EXTENDED_DATA_3_PART_SPECS",
    "SCATTER_CANVAS_MM",
    "SCATTER_PLOT_AREA_MM",
    "build_extended_data_3_part",
    "extended_data_3_part_specs",
]
