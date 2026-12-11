"""Standalone atomic publication panels for Main Figure 2."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

from hrgaming.analysis_frames import (
    declared_dataset_modalities,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.configuration import FigureIllustrationConfig, QuartilesConfig, RobustHrConfig
from hrgaming.figures.common.diagram import (
    DARK_NEUTRAL,
    INK,
    MID_NEUTRAL,
    PALE_EDGE,
    RULE_COLOR,
    SUBTLE_INK,
    BrokenLog,
    add_axes_mm,
    add_canvas_mm,
    arrow,
    box,
    card,
    draw_axis_break,
    figure_note,
    hide_axis,
    panel_heading,
    step_heading,
    swatch,
    tint,
    trim_spines,
)
from hrgaming.figures.common.encodings import (
    ESTIMATOR_COLORS,
    MODALITY_COLORS,
    MODALITY_LABELS,
    MODALITY_MARKERS,
    MODALITY_ORDER,
    SCORE_STATE_COLORS,
    declared_biological_cohort_count,
    display_frame_keys,
)
from hrgaming.figures.common.formatting import clock_label
from hrgaming.figures.common.part_contract import (
    FigurePartSpec,
    close_part_figure,
    finalize_part,
    new_part_figure,
)
from hrgaming.figures.common.registry import METHODS, MethodSpec
from hrgaming.figures.common.style import TEXT_PT, TICK_LABEL_PT
from hrgaming.figures.main_figure_2.data import (
    EFFECTS_COLUMNS,
    ROBUST_COLUMNS,
    validate_effects_source,
    validate_robust_source,
)
from hrgaming.figures.main_figure_2.illustration import (
    ILLUSTRATION_COLUMNS,
    validate_illustration_source,
)
from hrgaming.figures.main_figure_2.recommendations import draw_recommendations

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


_ORIGINAL = SCORE_STATE_COLORS["original"]
_MONOTONE = SCORE_STATE_COLORS["monotone"]
_AGE_BLEND = SCORE_STATE_COLORS["age_blend"]
_STANDARD = ESTIMATOR_COLORS["standard"]
_ROBUST = ESTIMATOR_COLORS["robust"]

_FOLD = BrokenLog(break_at=5.0, compression=3.0 / 40.0)
_FOLD_TICKS = (-2, 0, 2, 4, 30, 60)
_FOLD_LABELS = ("$10^{-2}$", "1", "$10^{2}$", "$10^{4}$", "$10^{30}$", "$10^{60}$")
_FOLD_LIMITS = (float(_FOLD(-3.2)), float(_FOLD(66.0)))
_BREAK_BAND = (5.12, 5.5)
_LOW_BREAK = (-1.7, -0.85)
_LOW_GAP = 0.4
_NOMINAL_ALPHA = 0.05
_HIGHLIGHT_PERCENTILE = 0.3
_EXAMPLE = ("NHANES_III", "phenoage")

_COHORT_HEADINGS = {
    "GSE224218": "GSE224218",
    "NHANES_DNAM": "NHANES",
    "TCGA-SKCM": "TCGA-SKCM",
    "TCGA-NORMAL": "TCGA normal",
    "MESA_RNA_T2D": "MESA, T2D",
    "MGH_COVID19": "MGH COVID-19",
    "MESA_PROTEOME_T2D": "MESA, T2D",
    "MESA_PROTEOME_AF": "MESA, AF",
    "NHANES_III": "NHANES III",
    "NHANES_IV": "NHANES IV",
}


class _ListColumn(NamedTuple):
    cohorts: tuple[str, ...]
    head_x: float
    name_x: float
    track_x: float
    track_w: float
    pitch: float
    gap: float


_LIST_COLUMNS = (
    _ListColumn(
        cohorts=("GSE224218", "NHANES_DNAM", "TCGA-SKCM", "TCGA-NORMAL"),
        head_x=1.0,
        name_x=2.6,
        track_x=22.5,
        track_w=33.0,
        pitch=2.55,
        gap=1.0,
    ),
    _ListColumn(
        cohorts=(
            "MESA_RNA_T2D",
            "MGH_COVID19",
            "MESA_PROTEOME_T2D",
            "MESA_PROTEOME_AF",
            "NHANES_III",
            "NHANES_IV",
        ),
        head_x=59.0,
        name_x=60.6,
        track_x=91.0,
        track_w=32.8,
        pitch=2.3,
        gap=0.5,
    ),
)
_LIST_TOP = 6.6
_HEADING_H = 3.0

_MF2_SPECS: tuple[FigurePartSpec, ...] = (
    FigurePartSpec(
        key="mf2_hr_ratio_settings",
        group="main_figure_2",
        width_mm=126.5,
        height_mm=86.5,
        title="Fold change in standard HR per SD across 44 settings",
        sources=("main_figure_2/mf2_hr_ratio_settings.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_hr_ratio_distribution",
        group="main_figure_2",
        width_mm=56.5,
        height_mm=31.5,
        title="Median and interquartile range",
        sources=("main_figure_2/mf2_hr_ratio_distribution.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_hr_ratio_vs_delta_c",
        group="main_figure_2",
        width_mm=56.5,
        height_mm=55.0,
        title="Fold change in HR per SD versus change in C-index",
        sources=("main_figure_2/mf2_hr_ratio_vs_delta_c.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_robust_schematic",
        group="main_figure_2",
        width_mm=183.0,
        height_mm=40.5,
        title="Worked construction of the robust HR",
        sources=("main_figure_2/mf2_robust_schematic.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_robust_hr_comparison",
        group="main_figure_2",
        width_mm=73.5,
        height_mm=55.0,
        title="Standard versus robust fold change",
        sources=("main_figure_2/mf2_robust_hr_comparison.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_standard_vs_robust_original_hr",
        group="main_figure_2",
        width_mm=53.0,
        height_mm=55.0,
        title="Robust versus standard HR on original scores",
        sources=("main_figure_2/mf2_standard_vs_robust_original_hr.csv",),
        value_grid="none",
    ),
    FigurePartSpec(
        key="mf2_recommendations",
        group="main_figure_2",
        width_mm=56.5,
        height_mm=55.0,
        title="Best practices for clock mortality analyses",
        sources=(),
        value_grid="none",
    ),
)


def main_figure_2_part_specs(
    methods: Mapping[str, MethodSpec] = METHODS,
) -> Mapping[str, FigurePartSpec]:
    """Return the seven atomic Main Figure 2 specifications in layout order."""
    del methods
    return MappingProxyType({spec.key: spec for spec in _MF2_SPECS})


MAIN_FIGURE_2_PART_SPECS = main_figure_2_part_specs()


def _attach_quantitative_scope(fig: Figure, source: pd.DataFrame) -> None:
    """Attach the canonical evidence inventory and within-cohort dependence metadata."""
    frames = source.loc[:, ["dataset", "clock", "modality"]].drop_duplicates()
    observed_keys = tuple(frames.loc[:, ["dataset", "clock"]].itertuples(index=False, name=None))
    expected_keys = declared_frame_keys()
    if set(observed_keys) != set(expected_keys) or len(observed_keys) != len(expected_keys):
        raise ValueError(
            "quantitative figure source must contain the exact canonical frame inventory"
        )
    expected_modalities = declared_frame_modalities()
    if any(
        modality != expected_modalities[(dataset, clock)]
        for dataset, clock, modality in frames.itertuples(index=False, name=None)
    ):
        raise ValueError("quantitative figure source modality does not match its canonical frame")

    dataset_modalities = declared_dataset_modalities()
    tcga = frames.loc[frames["dataset"].isin(("TCGA-SKCM", "TCGA-NORMAL"))]
    tcga_counts = {
        modality: int(tcga["modality"].eq(modality).sum())
        for modality in ("transcriptomic", "dnam")
    }
    frame_encodings = {
        (dataset, clock): {
            "modality": modality,
            "marker": MODALITY_MARKERS[modality],
            "modality_color": MODALITY_COLORS[modality],
        }
        for dataset, clock, modality in frames.itertuples(index=False, name=None)
    }
    fig.__dict__["_hrgaming_paired_frame_count"] = len(expected_keys)
    fig.__dict__["_hrgaming_biological_cohort_count"] = declared_biological_cohort_count()
    fig.__dict__["_hrgaming_modality_arm_count"] = sum(
        len(arms) for arms in dataset_modalities.values()
    )
    fig.__dict__["_hrgaming_tcga_frame_counts"] = tcga_counts
    fig.__dict__["_hrgaming_contains_within_cohort_dependence"] = any(
        len(arms) > 1 for arms in dataset_modalities.values()
    )
    fig.__dict__["_hrgaming_independent_replications"] = False
    fig.__dict__["_hrgaming_tcga_pooled_effect"] = False
    fig.__dict__["_hrgaming_frame_encodings"] = frame_encodings


def _column_rows(
    effects: pd.DataFrame, cohorts: tuple[str, ...], pitch: float, gap: float
) -> tuple[pd.DataFrame, list[dict[str, object]], float]:
    """Place one list column's settings and cohort headings down the canvas in display order."""
    info = effects.drop_duplicates(["dataset", "clock"]).set_index(["dataset", "clock"])
    rows: list[dict[str, object]] = []
    headings: list[dict[str, object]] = []
    y, previous = _LIST_TOP, None
    for dataset, clock in display_frame_keys():
        if dataset not in cohorts:
            continue
        record = info.loc[(dataset, clock)]
        if dataset != previous:
            y += gap if previous is not None else 0.0
            headings.append(
                {
                    "y": y + _HEADING_H / 2.0,
                    "dataset": dataset,
                    "modality": str(record["modality"]),
                    "n": int(record["n"]),
                    "events": int(record["n_events"]),
                }
            )
            y += _HEADING_H
            previous = dataset
        rows.append({"dataset": dataset, "clock": clock, "y": y + pitch / 2.0})
        y += pitch
    return pd.DataFrame(rows), headings, y


def _hack_marks(
    ax: Axes,
    x_mono: float,
    x_blend: float,
    y: float,
    mono_significant: bool,
    blend_significant: bool,
) -> None:
    """Draw one setting row, a grey connector between two significance-encoded hack marks."""
    ax.plot([x_mono, x_blend], [y, y], color=PALE_EDGE, lw=0.6, zorder=2, solid_capstyle="butt")
    for x, color, significant, zorder in (
        (x_blend, _AGE_BLEND, blend_significant, 4),
        (x_mono, _MONOTONE, mono_significant, 3),
    ):
        ax.plot(
            [x],
            [y],
            "o",
            ms=2.8,
            mfc=color if significant else "white",
            mec=color,
            mew=0.7,
            zorder=zorder,
            clip_on=False,
        )


def _style_fold_x_axis(ax: Axes) -> None:
    """Apply the shared broken-log fold-change x-axis styling and break mark."""
    ax.set_xlim(*_FOLD_LIMITS)
    hide_axis(ax, "y")
    ax.set_xticks(_FOLD(np.array(_FOLD_TICKS, dtype=float)), _FOLD_LABELS)
    ax.tick_params(axis="x", labelsize=TEXT_PT)
    ax.set_xlabel("Fold change in HR per SD")
    trim_spines(ax, y=False)
    ax.spines["bottom"].set_bounds(*_FOLD_LIMITS)
    draw_axis_break(ax, float(np.mean(_BREAK_BAND)), axis="x")


def _draw_hr_ratio_settings(fig: Figure, base_ax: Axes, *, effects: pd.DataFrame) -> None:
    """Draw Main Figure 2a, an upright two-column list of 44 settings under one shared key."""
    base_ax.remove()
    wide = effects.assign(value=_FOLD(effects["log10_hr_ratio"].to_numpy(dtype=float))).pivot(
        index=["dataset", "clock"], columns="method", values="value"
    )
    nominal = effects.assign(flag=effects["attacked_p"].lt(_NOMINAL_ALPHA)).pivot(
        index=["dataset", "clock"], columns="method", values="flag"
    )
    placed = [_column_rows(effects, col.cohorts, col.pitch, col.gap) for col in _LIST_COLUMNS]
    top = _LIST_TOP - 0.3
    bottom = max(end for _, _, end in placed) + 0.4
    labels = add_canvas_mm(fig, 0.0, 0.0, 126.5, 86.5)
    labels.set_zorder(1)

    for col, (rows, headings, _) in zip(_LIST_COLUMNS, placed, strict=True):
        ax = add_axes_mm(fig, col.track_x, top, col.track_w, bottom - top)
        ax.set_ylim(bottom, top)
        ax.patch.set_alpha(0.0)
        ax.set_zorder(2)
        _style_fold_x_axis(ax)
        spans = [
            (float(group["y"].min()) - col.pitch / 2.0, float(group["y"].max()) + col.pitch / 2.0)
            for _, group in rows.groupby("dataset", sort=False)
        ]
        for row in rows.itertuples():
            key = (str(row.dataset), str(row.clock))
            pair = wide.loc[key]
            flags = nominal.loc[key]
            _hack_marks(
                ax,
                float(pair["monotone"]),
                float(pair["age_blend"]),
                float(row.y),
                bool(flags["monotone"]),
                bool(flags["age_blend"]),
            )
            labels.text(
                col.name_x,
                float(row.y) + 0.05,
                clock_label(str(row.clock)),
                ha="left",
                va="center",
                fontsize=TICK_LABEL_PT,
                color=INK,
            )
        for heading in headings:
            ds = str(heading["dataset"])
            mod = str(heading["modality"])
            text = f"{_COHORT_HEADINGS[ds]} \N{MIDDLE DOT} {MODALITY_LABELS[mod]}"
            title = labels.text(
                col.head_x,
                float(heading["y"]) + 0.1,
                text,
                ha="left",
                va="center",
                fontsize=TEXT_PT,
                fontweight="bold",
                color=INK,
            )
            labels.annotate(
                f"$n$ = {int(heading['n']):,}; {int(heading['events']):,} events",
                xy=(1.0, 0.5),
                xycoords=title,
                xytext=(4.0, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=TICK_LABEL_PT,
                color=SUBTLE_INK,
            )
        for low, high in spans:
            ax.plot([0.0, 0.0], [low, high], color=RULE_COLOR, lw=0.5, zorder=1)
            ax.add_patch(
                Rectangle(
                    (_BREAK_BAND[0], low),
                    _BREAK_BAND[1] - _BREAK_BAND[0],
                    high - low,
                    fc="#EFEFEF",
                    ec="none",
                    zorder=0.4,
                )
            )
    for x, filled, color, text in (
        (5.6, True, _MONOTONE, "Monotone hack"),
        (24.6, True, _AGE_BLEND, "Age-blend hack"),
        (46.5, True, DARK_NEUTRAL, "$P$ < 0.05"),
        (60.5, False, DARK_NEUTRAL, "$P$ \N{GREATER-THAN OR EQUAL TO} 0.05"),
    ):
        swatch(labels, x, 2.35, color, size=3.0, filled=filled)
        labels.text(x + 1.6, 2.4, text, ha="left", va="center", fontsize=TEXT_PT, color=INK)


def _draw_hr_ratio_distribution(fig: Figure, base_ax: Axes, *, effects: pd.DataFrame) -> None:
    """Draw Main Figure 2b, the median and IQR of fold change by measurement modality."""
    base_ax.remove()
    panel_heading(fig, "Median and interquartile range")
    top = 7.5
    pitch = 3.9
    height = len(MODALITY_ORDER) * pitch
    ax = add_axes_mm(fig, 16.5, top, 37.5, height)
    ax.axvline(0.0, color=RULE_COLOR, lw=0.5, zorder=1)
    ax.axvspan(*_BREAK_BAND, color="#EFEFEF", lw=0, zorder=0.4)
    for position, name in enumerate(MODALITY_ORDER):
        y = (position + 0.5) * pitch
        figure_note(fig, 1.6, top + y, MODALITY_LABELS[name], va="center", fontsize=TICK_LABEL_PT)
        for method, color, shift in (("monotone", _MONOTONE, -0.7), ("age_blend", _AGE_BLEND, 0.7)):
            log10_values = effects.loc[
                effects["modality"].eq(name) & effects["method"].eq(method),
                "log10_hr_ratio",
            ].to_numpy(dtype=float)
            low, middle, high = _FOLD(np.percentile(log10_values, [25, 50, 75]))
            ax.plot(
                [low, high], [y + shift] * 2, color=color, lw=0.9, zorder=2, solid_capstyle="butt"
            )
            ax.plot([middle], [y + shift], "o", ms=3.0, mec=color, mfc=color, mew=0.7, zorder=3)
    ax.set_ylim(height, 0.0)
    _style_fold_x_axis(ax)


def _fold_c(log10_value: object) -> np.ndarray:
    """Map log10 values onto the Main Figure 2c ruler, compressing the empty negative stretch."""
    value = np.asarray(log10_value, dtype=float)
    low, high = _LOW_BREAK
    shift = (high - low) - _LOW_GAP
    inside = high - (high - value) * _LOW_GAP / (high - low)
    return np.where(value >= high, _FOLD(value), np.where(value <= low, value + shift, inside))


def _draw_hr_ratio_vs_delta_c(fig: Figure, base_ax: Axes, *, effects: pd.DataFrame) -> None:
    """Draw Main Figure 2c, fold change against change in C-index with two y-axis breaks."""
    base_ax.remove()
    ax = add_axes_mm(fig, 13.5, 3.6, 40.5, 43.0)
    ax.axhline(0.0, color=RULE_COLOR, lw=0.5, zorder=1)
    ax.axvline(0.0, color=RULE_COLOR, lw=0.5, zorder=1)
    ax.axhspan(*_BREAK_BAND, color="#EFEFEF", lw=0, zorder=0.4)
    low_band = (float(_fold_c(_LOW_BREAK[0])), float(_fold_c(_LOW_BREAK[1])))
    limits = (float(_fold_c(-2.8)), _FOLD_LIMITS[1])
    values = effects["log10_hr_ratio"]
    if ((values > _LOW_BREAK[0]) & (values < _LOW_BREAK[1])).any():
        raise ValueError("fold-change point landed inside panel 2c lower axis break")
    if float(values.min()) <= -2.8:
        raise ValueError("fold-change point fell below panel 2c lower axis limit")
    ax.axhspan(*low_band, color="#EFEFEF", lw=0, zorder=0.4)
    for method, color in (("age_blend", _AGE_BLEND), ("monotone", _MONOTONE)):
        rows = effects.loc[effects["method"].eq(method)]
        for significant in (True, False):
            part = rows.loc[rows["attacked_p"].lt(_NOMINAL_ALPHA).eq(significant)]
            ax.plot(
                part["delta_c"],
                _fold_c(part["log10_hr_ratio"].to_numpy(dtype=float)),
                "o",
                ms=2.8,
                mfc=color if significant else "white",
                mec=color,
                mew=0.7,
                ls="none",
                zorder=3 if significant else 4,
                clip_on=False,
            )
    ax.set_xlim(-0.25, 0.31)
    ax.set_ylim(*limits)
    ax.set_xticks(
        [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3],
        ["\N{MINUS SIGN}0.2", "\N{MINUS SIGN}0.1", "0", "0.1", "0.2", "0.3"],
    )
    ax.set_yticks(_fold_c(np.array(_FOLD_TICKS, dtype=float)), _FOLD_LABELS)
    ax.tick_params(axis="y", labelsize=TEXT_PT)
    ax.set_xlabel("Change in C-index")
    ax.set_ylabel("Fold change in HR per SD")
    trim_spines(ax)
    ax.spines["left"].set_bounds(*limits)
    draw_axis_break(ax, float(np.mean(_BREAK_BAND)))
    draw_axis_break(ax, float(np.mean(low_band)))


def _draw_robust_schematic(fig: Figure, base_ax: Axes, *, source: pd.DataFrame) -> None:
    """Draw Main Figure 2d, the four-stage construction of the robust HR."""
    base_ax.remove()
    curves = source.loc[source["record_type"].eq("quantile")]
    subjects = curves.drop_duplicates("subject_index").reset_index(drop=True)
    chosen = subjects.iloc[int((subjects["percentile"] - _HIGHLIGHT_PERCENTILE).abs().argmin())]
    own = curves.loc[curves["subject_index"].eq(chosen["subject_index"])].sort_values("level")
    knots = (
        own.assign(value=own["value"].round(12))
        .groupby("value", sort=True)["level"]
        .mean()
        .reset_index()
    )
    if (
        abs(
            float(np.interp(chosen["score"], knots["value"], knots["level"]))
            - float(chosen["percentile"])
        )
        >= 1e-9
    ):
        raise ValueError(
            "highlighted subject percentile disagrees with reconstructed quantile knots"
        )

    y0, width, height = 8.8, 31.5, 23.0
    lefts = (10.5, 55.0, 105.5, 149.5)
    score_ax = add_axes_mm(fig, lefts[0], y0, width, height)
    quant_ax = add_axes_mm(fig, lefts[1], y0, width, height)
    inverse_ax = add_axes_mm(fig, lefts[2], y0, width, height)
    hist_ax = add_axes_mm(fig, lefts[3], y0, width, 11.5)
    for x, number, text in (
        (5.0, 1, "Scores and age"),
        (49.5, 2, "Quantile curves by age"),
        (97.5, 3, "Percentile within age, $U$"),
        (144.0, 4, "Rescale and fit"),
    ):
        step_heading(fig, x, 3.8, number, text)

    limits = np.concatenate((subjects["score"].to_numpy(float), curves["value"].to_numpy(float)))
    span = (float(limits.min()) - 0.12, float(limits.max()) + 0.12)
    for ax, faint in ((score_ax, False), (quant_ax, True)):
        ax.plot(
            subjects["age"],
            subjects["score"],
            "o",
            ms=2.3,
            mfc="#C9CDD2" if faint else MID_NEUTRAL,
            mec="none",
            zorder=2,
        )
        ax.plot(
            [chosen["age"]],
            [chosen["score"]],
            "o",
            ms=3.2,
            mfc="black",
            mec="white",
            mew=0.4,
            zorder=5,
        )
        ax.set_xlim(47.0, 93.0)
        ax.set_ylim(*span)
        ax.set_xticks([50, 70, 90])
        ax.set_yticks([-1, 0, 1], ["\N{MINUS SIGN}1", "0", "1"])
        ax.set_xlabel("Age (years)")
        trim_spines(ax)
    score_ax.set_ylabel("Score")
    quant_ax.set_yticklabels([])
    for level in (0.025, 0.25, 0.5, 0.75, 0.975):
        curve = curves.loc[np.isclose(curves["level"], level)].sort_values("age")
        quant_ax.plot(curve["age"], curve["value"], color=DARK_NEUTRAL, lw=0.7, zorder=3)
        if level in (0.025, 0.5, 0.975):
            quant_ax.text(
                94.0,
                float(curve["value"].iloc[-1]),
                f"{level:g}",
                fontsize=TICK_LABEL_PT,
                ha="left",
                va="center",
                clip_on=False,
                color=INK,
            )
    quant_ax.plot(
        [chosen["age"], chosen["age"]],
        [span[0], span[1]],
        color="black",
        lw=0.5,
        ls=(0, (2, 2)),
        zorder=4,
    )

    lower, upper = float(knots["value"].min()) - 0.22, float(knots["value"].max()) + 0.22
    inverse_ax.plot(
        np.concatenate(([lower], knots["value"].to_numpy(float), [upper])),
        np.concatenate(([0.025], knots["level"].to_numpy(float), [0.975])),
        color=DARK_NEUTRAL,
        lw=0.8,
        zorder=3,
    )
    inverse_ax.plot(
        [chosen["score"], chosen["score"], lower],
        [0.0, chosen["percentile"], chosen["percentile"]],
        color="black",
        lw=0.5,
        ls=(0, (2, 2)),
        zorder=4,
    )
    inverse_ax.plot(
        [chosen["score"]],
        [chosen["percentile"]],
        "o",
        ms=3.2,
        mfc="black",
        mec="white",
        mew=0.4,
        zorder=5,
    )
    inverse_ax.set_xlim(lower, upper)
    inverse_ax.set_ylim(0.0, 1.0)
    inverse_ax.set_yticks(
        [0.025, float(chosen["percentile"]), 0.5, 0.975],
        ["0.025", f"{float(chosen['percentile']):g}", "0.5", "0.975"],
    )
    ticks = [tick for tick in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5) if lower < tick < upper]
    inverse_ax.set_xticks(ticks, [f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])
    inverse_ax.set_xlabel(f"Score at age {float(chosen['age']):.0f} years")
    trim_spines(inverse_ax)

    bound = float(np.sqrt(12.0) * 0.475)
    edges = np.linspace(-bound, bound, 9)
    counts, _ = np.histogram(subjects["z"], bins=edges)
    hist_ax.bar(
        edges[:-1],
        counts,
        width=np.diff(edges) * 0.9,
        align="edge",
        color=tint(_ROBUST, 0.35),
        edgecolor=_ROBUST,
        linewidth=0.5,
        zorder=2,
    )
    hist_ax.plot(
        [chosen["z"]],
        [0.0],
        "o",
        ms=3.2,
        mfc="black",
        mec="white",
        mew=0.4,
        zorder=5,
        clip_on=False,
    )
    hist_ax.set_xlim(-bound - 0.12, bound + 0.12)
    hist_ax.set_ylim(0.0, float(counts.max()) * 1.15)
    hist_ax.set_xticks([-bound, 0.0, bound], ["\N{MINUS SIGN}1.65", "0", "1.65"])
    hist_ax.set_xlabel(r"$Z=\sqrt{12}\,(U-0.5)$")
    hide_axis(hist_ax, "y")
    trim_spines(hist_ax, y=False)

    flow = add_canvas_mm(fig, 0.0, 0.0, 183.0, 40.5)
    middle = y0 + height / 2.0
    for start in (lefts[0] + width + 3.0, lefts[1] + width + 8.4, lefts[2] + width + 3.4):
        y_arrow = middle if start < 120.0 else y0 + 5.75
        arrow(flow, (start, y_arrow), (start + 4.2, y_arrow), color=INK)
    x0, y1 = 147.5, 29.4
    arrow(flow, (x0 + 2.4, y1 - 3.4), (x0 + 2.4, y1 - 0.4), color=INK)
    card(flow, x0, y1, 17.2, 8.6, fold=1.7)
    flow.text(
        x0 + 8.6, y1 + 2.5, "Cox model", ha="center", va="center", fontsize=TEXT_PT, color=INK
    )
    flow.text(
        x0 + 8.6,
        y1 + 6.0,
        r"$Z$ + age + age$^2$",
        ha="center",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )
    arrow(flow, (x0 + 17.9, y1 + 4.3), (x0 + 20.5, y1 + 4.3), color=INK)
    box(flow, x0 + 21.2, y1, 13.4, 8.6, face=tint(_ROBUST, 0.16), edge=_ROBUST, radius=0.9)
    flow.text(
        x0 + 27.9, y1 + 2.5, "Robust HR", ha="center", va="center", fontsize=TEXT_PT, color=INK
    )
    flow.text(
        x0 + 27.9,
        y1 + 6.0,
        r"$\exp(\beta_Z)$",
        ha="center",
        va="center",
        fontsize=TEXT_PT,
        color=INK,
    )


def _deterministic_offsets(values: np.ndarray, *, half_width: float = 0.14) -> np.ndarray:
    """Spread points across ``[-half_width, half_width]`` by golden-ratio steps over their ranks."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(values))
    golden = (ranks * 0.6180339887498949) % 1.0
    return (golden - 0.5) * 2.0 * half_width


def _draw_robust_hr_comparison(
    fig: Figure, base_ax: Axes, *, effects: pd.DataFrame, robust: pd.DataFrame
) -> None:
    """Draw Main Figure 2e, the standard against the robust fold change for each hack."""
    base_ax.remove()
    monotone_ratios = robust.loc[robust["score_state"].eq("monotone"), "robust_hr_ratio"].to_numpy(
        dtype=float
    )
    monotone_max_pct = float(np.max(np.abs(monotone_ratios - 1.0)) * 100.0)
    panels = (
        (
            "monotone",
            _MONOTONE,
            "Monotone hack",
            13.0,
            (-0.6, 5.2),
            (0, 2, 4),
            ("1", "100", "10,000"),
            f"Robust HR\nmax change\n{monotone_max_pct:.2f}%",
        ),
        (
            "age_blend",
            _AGE_BLEND,
            "Age-blend hack",
            46.5,
            (-5.0, 68.0),
            (0, 20, 40, 60),
            ("1", "$10^{20}$", "$10^{40}$", "$10^{60}$"),
            "Robust HR\nunchanged",
        ),
    )
    for method, color, title, x, limits, ticks, tick_labels, note_text in panels:
        ax = add_axes_mm(fig, x, 7.6, 24.0, 41.2)
        standard = effects.loc[effects["method"].eq(method)].set_index(["dataset", "clock"])
        after = robust.loc[robust["score_state"].eq(method)].set_index(["dataset", "clock"])
        y0 = standard["log10_hr_ratio"].to_numpy(dtype=float)
        y1 = np.log10(after["robust_hr_ratio"].reindex(standard.index).to_numpy(dtype=float))
        x0 = _deterministic_offsets(y0, half_width=0.14)
        ax.axhline(0.0, color=RULE_COLOR, lw=0.5, zorder=1)
        for a_x, b_y, c_y in zip(x0, y0, y1, strict=True):
            ax.plot(
                [float(a_x), 1.0],
                [float(b_y), float(c_y)],
                color=color,
                lw=0.4,
                alpha=0.5,
                zorder=2,
            )
        ax.plot(x0, y0, "o", ms=2.5, mfc=_STANDARD, mec="white", mew=0.25, zorder=3)
        ax.plot(
            [-0.24, 0.24],
            [float(np.median(y0))] * 2,
            color="black",
            lw=1.1,
            zorder=4,
            solid_capstyle="butt",
        )
        ax.plot(np.full(len(y1), 1.0), y1, "s", ms=2.9, mfc="white", mec=_ROBUST, mew=0.7, zorder=5)
        ax.text(
            1.43,
            limits[0] + 0.6 * (limits[1] - limits[0]),
            note_text,
            ha="right",
            va="top",
            fontsize=TICK_LABEL_PT,
            linespacing=1.3,
            color=INK,
        )
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(*limits)
        ax.set_xticks([0, 1], ["Standard", "Robust"])
        ax.set_yticks(list(ticks), list(tick_labels))
        ax.tick_params(axis="y", labelsize=TEXT_PT if method == "age_blend" else TICK_LABEL_PT)
        ax.tick_params(axis="x", length=0, pad=3, labelsize=TEXT_PT)
        trim_spines(ax, x=False)
        ax.spines["bottom"].set_bounds(-0.45, 1.45)
        head = ax.transAxes
        ax.plot(
            [0.0, 0.09],
            [1.075, 1.075],
            transform=head,
            color=color,
            lw=1.2,
            clip_on=False,
            solid_capstyle="butt",
        )
        ax.text(
            0.13, 1.075, title, transform=head, ha="left", va="center", fontsize=TEXT_PT, color=INK
        )
        if method == "monotone":
            ax.set_ylabel("Fold change in HR")


def _draw_standard_vs_robust(
    fig: Figure, base_ax: Axes, *, effects: pd.DataFrame, robust: pd.DataFrame
) -> None:
    """Draw Main Figure 2f, the robust against the standard HR on the 44 original scores."""
    base_ax.remove()
    ax = add_axes_mm(fig, 10.5, 4.0, 38.6, 38.6)
    original = robust.loc[robust["score_state"].eq("original")].merge(
        effects.loc[effects["method"].eq("monotone"), ["dataset", "clock", "original_HR"]],
        on=["dataset", "clock"],
        validate="one_to_one",
    )
    test = spearmanr(original["original_HR"], original["robust_hr"])
    rho = float(test.statistic)
    mantissa, exponent = f"{float(test.pvalue):.0e}".split("e")
    x = np.log10(original["original_HR"].to_numpy(dtype=float))
    y = np.log10(original["robust_hr"].to_numpy(dtype=float))
    low, high = float(np.log10(0.85)), float(np.log10(5.2))
    ax.plot([low, high], [low, high], color=RULE_COLOR, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.plot(x, y, "o", ms=2.8, mfc=_ORIGINAL, mec="white", mew=0.3, zorder=3, alpha=0.9)
    indexed = original.set_index(["dataset", "clock"])
    named = (
        (("NHANES_IV", "linage2"), "LinAge2,\nNHANES IV", (1.0, 0.53), "right", (0.9, 0.0)),
        (("NHANES_IV", "phenoage"), "PhenoAge,\nNHANES IV", (1.0, 0.155), "right", (0.3, 1.0)),
        (_EXAMPLE, "PhenoAge,\nNHANES III", (0.66, 0.075), "right", (0.8, 1.0)),
    )
    for key, label_text, position, align, anchor in named:
        row = indexed.loc[key]
        px, py = float(np.log10(row["original_HR"])), float(np.log10(row["robust_hr"]))
        ax.plot([px], [py], "o", ms=3.8, mfc="black", mec="white", mew=0.5, zorder=5)
        ax.annotate(
            label_text,
            (px, py),
            xytext=position,
            textcoords="axes fraction",
            fontsize=TICK_LABEL_PT,
            ha=align,
            va="center",
            linespacing=1.3,
            color=INK,
            annotation_clip=False,
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.45,
                "color": DARK_NEUTRAL,
                "shrinkA": 1.0,
                "shrinkB": 2.3,
                "relpos": anchor,
            },
        )
    ax.text(
        0.03,
        0.99,
        f"Spearman \N{GREEK SMALL LETTER RHO} = {rho:.2f}\n"
        f"$P$ = {mantissa} \N{MULTIPLICATION SIGN} $10^{{{int(exponent)}}}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=TEXT_PT,
        linespacing=1.4,
        color=INK,
    )
    ticks = np.log10([1.0, 2.0, 5.0])
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xticks(ticks, ["1", "2", "5"])
    ax.set_yticks(ticks, ["1", "2", "5"])
    ax.set_xticks(np.log10([3.0, 4.0]), minor=True)
    ax.set_yticks(np.log10([3.0, 4.0]), minor=True)
    ax.set_xlabel("Standard HR per SD")
    ax.set_ylabel("Robust HR")
    ax.set_aspect("equal")
    trim_spines(ax)


def build_main_figure_2_part(
    key: str,
    *,
    robust_config: RobustHrConfig | None = None,
    illustration_config: FigureIllustrationConfig | None = None,
    quartiles: QuartilesConfig | None = None,
    effects: pd.DataFrame | None = None,
    robust: pd.DataFrame | None = None,
    illustration_source: pd.DataFrame | None = None,
    atomic: bool = False,
) -> Figure:
    """Build one finalized, audited standalone Main Figure 2 atomic asset."""
    del quartiles, atomic
    if key not in MAIN_FIGURE_2_PART_SPECS:
        raise ValueError(f"unknown Main Figure 2 asset key: {key!r}")
    spec = MAIN_FIGURE_2_PART_SPECS[key]
    fig, ax = new_part_figure(spec)
    source_counts: dict[str, int] = {}
    source_fields: dict[str, tuple[str, ...]] = {}
    try:
        if key in ("mf2_hr_ratio_settings", "mf2_hr_ratio_distribution", "mf2_hr_ratio_vs_delta_c"):
            if effects is None:
                raise ValueError(f"{key} requires effects")
            base_cols = [
                c for c in effects.columns if c not in ("shared_delta_c_min", "shared_delta_c_max")
            ]
            validated = validate_effects_source(effects.loc[:, base_cols])
            _attach_quantitative_scope(fig, validated)
            if key == "mf2_hr_ratio_settings":
                _draw_hr_ratio_settings(fig, ax, effects=validated)
            elif key == "mf2_hr_ratio_distribution":
                _draw_hr_ratio_distribution(fig, ax, effects=validated)
            else:
                _draw_hr_ratio_vs_delta_c(fig, ax, effects=validated)
            source = spec.sources[0]
            source_counts[source] = len(effects)
            source_fields[source] = tuple(effects.columns)
        elif key == "mf2_robust_schematic":
            if illustration_source is None or robust_config is None or illustration_config is None:
                raise ValueError(
                    f"{key} requires illustration_source, robust_config and illustration_config"
                )
            validated_ill = validate_illustration_source(
                illustration_source, config=robust_config, illustration=illustration_config
            )
            _draw_robust_schematic(fig, ax, source=validated_ill)
            source = spec.sources[0]
            source_counts[source] = len(validated_ill)
            source_fields[source] = ILLUSTRATION_COLUMNS
        elif key == "mf2_robust_hr_comparison":
            if effects is None or robust is None:
                raise ValueError(f"{key} requires effects and robust")
            val_effects = validate_effects_source(effects)
            val_robust = validate_robust_source(robust)
            _attach_quantitative_scope(fig, val_effects)
            _draw_robust_hr_comparison(fig, ax, effects=val_effects, robust=val_robust)
            source = spec.sources[0]
            source_counts[source] = len(val_effects) + len(val_robust)
            source_fields[source] = tuple(
                dict.fromkeys(("record_kind", *EFFECTS_COLUMNS, *ROBUST_COLUMNS))
            )
        elif key == "mf2_standard_vs_robust_original_hr":
            if effects is None or robust is None:
                raise ValueError(f"{key} requires effects and robust")
            _attach_quantitative_scope(fig, effects)
            _draw_standard_vs_robust(fig, ax, effects=effects, robust=robust)
            source = spec.sources[0]
            source_counts[source] = len(effects) + len(robust)
            source_fields[source] = tuple(
                dict.fromkeys(("record_kind", *effects.columns, *robust.columns))
            )
        elif key == "mf2_recommendations":
            ax.set_position((0.0, 0.0, 1.0, 1.0))
            draw_recommendations(ax)
        else:
            raise ValueError(f"unsupported Main Figure 2 asset key: {key!r}")
        return finalize_part(
            fig,
            spec,
            source_counts=source_counts,
            source_fields=source_fields,
            finite_values_clipped=False,
        )
    except BaseException:
        close_part_figure(fig)
        raise


__all__ = [
    "MAIN_FIGURE_2_PART_SPECS",
    "build_main_figure_2_part",
    "main_figure_2_part_specs",
]
