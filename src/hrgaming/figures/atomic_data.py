"""Lossless, panel-owned projections of validated figure source tables.

Callers validate the shared computational tables before this module runs. Each
quantitative asset receives one CSV containing only the rows it can draw. A
``record_kind`` column keeps distinct source grains in one tidy file when a
panel needs more than one role.
"""

from __future__ import annotations

import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_order,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.figures.estimator_comparison import (
    COMPARISON_COLUMNS,
    ESTIMATORS,
    comparison_frame_keys,
)
from hrgaming.figures.estimator_comparison_panel import validate_comparison_source
from hrgaming.figures.extended_data_figure_2.data import (
    CANDIDATE_GRID_COLUMNS,
    DOSE_DETAIL_COLUMNS,
    DOSE_SUMMARY_COLUMNS,
    validate_candidate_grid_source,
    validate_extended_data_2_dose_sources,
)
from hrgaming.figures.extended_data_figure_3.data import (
    R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_SUMMARY_COLUMNS,
    R2D_EFFECT_COLUMNS,
    validate_extended_data_3_dose_sources,
    validate_extended_data_3_effects,
)
from hrgaming.figures.extended_data_figure_4.data import (
    ED4_COLUMNS,
    validate_hr_pvalue_panel_rows,
    validate_hr_pvalue_sources,
)
from hrgaming.figures.extended_data_figure_5.data import (
    KNOWN_HR_COLUMNS,
    KNOWN_HR_FILENAME,
    select_known_hr_rows,
    validate_known_hr_panel,
    validate_known_hr_source,
)
from hrgaming.figures.extended_data_figure_7.data import (
    ED7_INTERVAL_COLUMNS,
    validate_interval_panel_rows,
    validate_interval_source,
)
from hrgaming.figures.extended_data_figure_8.data import ED8_PH_COLUMNS, validate_ph_source
from hrgaming.figures.extended_data_figure_9.data import (
    ED9_BIN_COLUMNS,
    ED9_SMOOTH_COLUMNS,
    validate_martingale_panel_sources,
    validate_martingale_sources,
)
from hrgaming.figures.main_figure_1.analytic import (
    ANALYTIC_COLUMNS,
    ANALYTIC_DISPLAY_MAX_WEIGHT,
    add_analytic_doses,
)
from hrgaming.figures.main_figure_1.data import (
    CONTEXT_CLOCK_COLUMNS,
    CONTEXT_LITERATURE_COLUMNS,
    RESIDUAL_DENSITY_COLUMNS,
    WORKED_COLUMNS,
    context_literature_frame,
    validate_age_blend_residual_source,
    validate_context_literature,
    validate_worked_source,
)
from hrgaming.figures.main_figure_1.leaderboard import (
    AUTHOR_ENTRIES_COLUMNS,
    read_leaderboard_author_entries,
)
from hrgaming.figures.main_figure_2.data import (
    EFFECTS_COLUMNS,
    EFFECTS_SOURCE_COLUMNS,
    ORIGINAL_CONVERGENCE_COLUMN,
    ROBUST_COLUMNS,
    validate_effects_source,
    validate_robust_source,
)
from hrgaming.figures.main_figure_2.effects import linear_limits
from hrgaming.figures.main_figure_2.illustration import (
    ILLUSTRATION_COLUMNS,
    validate_illustration_source,
)
from hrgaming.io import dataframe_csv_bytes

if TYPE_CHECKING:
    from hrgaming.configuration import AnalysisConfig
    from hrgaming.figures.common.part_contract import FigurePartSpec


FIGURE_DATA_ROOT = Path("results/figure_data")
_KEY_COLUMNS = ("dataset", "clock")
_SOURCE_NAMES = {
    "worked": "main_figure_1_worked_example.csv",
    "residual_density": "main_figure_1_age_blend_residual.csv",
    "candidate_grid": "extended_data_figure_1_candidate_grid.csv",
    "effects": "main_figure_2_effects.csv",
    "robust": "main_figure_2_robust_summary.csv",
    "illustration": "main_figure_2_robust_schematic.csv",
    "dose_detail": "extended_data_figure_2_dose_detail.csv",
    "dose_summary": "extended_data_figure_2_dose_summary.csv",
    "intervals": "extended_data_figure_7_intervals.csv",
    "matrix": "extended_data_figure_4_matrix.csv",
    "comparison": "extended_data_figure_6_estimator_comparison.csv",
    "known_hr": KNOWN_HR_FILENAME,
    "ph": "extended_data_figure_8_ph.csv",
    "bins": "extended_data_figure_9_martingale_bins.csv",
    "smooths": "extended_data_figure_9_martingale_smooths.csv",
    "r2d_dose_detail": "extended_data_figure_3_dose_detail.csv",
    "r2d_dose_summary": "extended_data_figure_3_dose_summary.csv",
    "r2d_effects": "extended_data_figure_3_effects.csv",
}
_MF2_STANDARD_ROBUST = "mf2_standard_vs_robust_original_hr"
_ED3_DOSE_PATTERN = r"edf3_(monotone|age_blend)_(dnam|transcriptomic|bloodchem|proteomic)_dose_r2d"
_ED3_SCATTER_PATTERN = r"edf3_(monotone|age_blend)_hr_ratio_vs_delta_r2d"
_ED3_SHARED_LIMITS = ("shared_delta_signed_r2d_min", "shared_delta_signed_r2d_max")
_NONQUANTITATIVE = frozenset(
    {
        "mf1_challenge_leaderboard",
        "mf1_monotone_before_after_schematic",
        "mf1_age_blend_before_after_schematic",
        "mf1_monotone_schematic",
        "mf1_age_blend_schematic",
        "mf2_recommendations",
    }
)


def canonical_asset_stem(key: str) -> str:
    """Require the current manuscript asset stem."""
    if re.fullmatch(r"(?:mf[12]|edf[1-9])_[a-z0-9_]+", key):
        return key
    raise ValueError(f"invalid publication asset key: {key!r}")


def atomic_figure_path(spec: FigurePartSpec, *, root: Path = FIGURE_DATA_ROOT) -> Path:
    """Return the sole CSV owned by one quantitative atomic asset."""
    return Path(root) / spec.group / f"{canonical_asset_stem(spec.key)}.csv"


def _source(sources: Mapping[str, pd.DataFrame], role: str) -> pd.DataFrame:
    filename = _SOURCE_NAMES[role]
    matches = [frame for name, frame in sources.items() if Path(name).name == filename]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one validated {role} source ({filename})")
    frame = matches[0]
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.columns.has_duplicates:
        raise ValueError(f"{role} source must be a nonempty table with distinct columns")
    return frame


def _take(frame: pd.DataFrame, mask: pd.Series, *, key: str, role: str) -> pd.DataFrame:
    if len(mask) != len(frame) or mask.isna().any():
        raise ValueError(f"{key} {role} selector is invalid")
    rows = frame.loc[mask].copy().reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{key} has no {role} rows")
    return rows


def _frame(frame: pd.DataFrame, dataset: str, clock: str, *, key: str, role: str) -> pd.DataFrame:
    return _take(
        frame,
        frame.dataset.eq(dataset) & frame.clock.eq(clock),
        key=key,
        role=role,
    )


def _require_count(rows: pd.DataFrame, count: int, *, key: str, role: str) -> None:
    if len(rows) != count:
        raise ValueError(f"{key} requires {count} {role} rows, found {len(rows)}")


def _dataset_key(dataset: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", dataset.lower()).strip("_")


def _diagnostic_asset_name(dataset: str, clock: str) -> str:
    return f"edf9_{_dataset_key(dataset)}_{_dataset_key(clock)}_martingale"


def _modality_from_key(key: str) -> str:
    for modality in ("dnam", "transcriptomic", "bloodchem", "proteomic"):
        if f"_{modality}_" in key:
            return modality
    raise ValueError(f"{key} has no declared modality")


def _modality_frame_keys(modality: str) -> set[tuple[str, str]]:
    return {frame for frame, value in declared_frame_modalities().items() if value == modality}


def _method_doses(analysis: AnalysisConfig, method: str) -> tuple[float, ...]:
    if method == "monotone":
        return tuple(analysis.sweeps.log1p_doses)
    return tuple(analysis.sweeps.age_blend_doses)


def _interval_dataset_by_asset() -> dict[str, str]:
    return {
        f"edf7_{_dataset_key(dataset)}_clock_intervals": dataset
        for dataset in declared_dataset_order()
    }


def _diagnostic_frame_by_asset() -> dict[str, tuple[str, str]]:
    return {
        _diagnostic_asset_name(dataset, clock): (dataset, clock)
        for dataset, clock in declared_frame_keys()
    }


def _validate_shared_sources(
    sources: Mapping[str, pd.DataFrame], analysis: AnalysisConfig
) -> dict[str, pd.DataFrame]:
    """Check complete shared scientific contracts before any panel projection."""
    present = {Path(name).name for name in sources}
    validated: dict[str, pd.DataFrame] = dict(sources)

    def replace(role: str, frame: pd.DataFrame) -> None:
        filename = _SOURCE_NAMES[role]
        for name in tuple(validated):
            if Path(name).name == filename:
                validated[name] = frame
                return
        raise ValueError(f"missing shared source: {filename}")

    if _SOURCE_NAMES["worked"] in present:
        replace(
            "worked", validate_worked_source(_source(sources, "worked"), analysis.fixed_attacks)
        )
    if _SOURCE_NAMES["residual_density"] in present:
        replace(
            "residual_density",
            validate_age_blend_residual_source(_source(sources, "residual_density")),
        )
    if _SOURCE_NAMES["candidate_grid"] in present:
        replace(
            "candidate_grid",
            validate_candidate_grid_source(_source(sources, "candidate_grid"), analysis.sweeps),
        )
    if _SOURCE_NAMES["effects"] in present:
        replace("effects", validate_effects_source(_source(sources, "effects")))
    if _SOURCE_NAMES["robust"] in present:
        replace("robust", validate_robust_source(_source(sources, "robust")))
    if _SOURCE_NAMES["illustration"] in present:
        replace(
            "illustration",
            validate_illustration_source(
                _source(sources, "illustration"),
                config=analysis.robust_hr,
                illustration=analysis.figure_illustration,
            ),
        )
    dose_names = {_SOURCE_NAMES[role] for role in ("dose_detail", "dose_summary")}
    if dose_names & present:
        detail, summary = validate_extended_data_2_dose_sources(
            _source(sources, "dose_detail"),
            _source(sources, "dose_summary"),
            analysis.quartiles,
            analysis.sweeps,
        )
        replace("dose_detail", detail)
        replace("dose_summary", summary)
    if _SOURCE_NAMES["intervals"] in present:
        replace("intervals", validate_interval_source(_source(sources, "intervals")))
    if _SOURCE_NAMES["comparison"] in present:
        replace("comparison", validate_comparison_source(_source(sources, "comparison")))
    if _SOURCE_NAMES["known_hr"] in present:
        replace("known_hr", validate_known_hr_source(_source(sources, "known_hr")))
    if _SOURCE_NAMES["ph"] in present:
        replace("ph", validate_ph_source(_source(sources, "ph")))
    martingale_names = {_SOURCE_NAMES[role] for role in ("bins", "smooths")}
    if martingale_names & present:
        bins, smooths = validate_martingale_sources(
            _source(sources, "bins"),
            _source(sources, "smooths"),
            analysis.martingale,
        )
        replace("bins", bins)
        replace("smooths", smooths)
    r2d_dose_names = {_SOURCE_NAMES[role] for role in ("r2d_dose_detail", "r2d_dose_summary")}
    if r2d_dose_names & present:
        detail, summary = validate_extended_data_3_dose_sources(
            _source(sources, "r2d_dose_detail"),
            _source(sources, "r2d_dose_summary"),
            analysis.quartiles,
            analysis.sweeps,
        )
        replace("r2d_dose_detail", detail)
        replace("r2d_dose_summary", summary)
    if _SOURCE_NAMES["r2d_effects"] in present:
        replace("r2d_effects", validate_extended_data_3_effects(_source(sources, "r2d_effects")))
    return validated


def _paired_effects_rows(effects: pd.DataFrame, *, key: str) -> pd.DataFrame:
    # Stage 06 projections keep this concatenation order. All monotone rows come first,
    # then all age-blend rows, and each arm keeps its source row order.
    rows = pd.concat(
        [
            effects.loc[effects.method.eq(method), list(EFFECTS_COLUMNS)]
            for method in ("monotone", "age_blend")
        ],
        ignore_index=True,
    )
    _require_count(rows, len(declared_frame_keys()) * 2, key=key, role="effects")
    return rows


def _roles_for_asset(
    key: str, sources: Mapping[str, pd.DataFrame], analysis: AnalysisConfig
) -> dict[str, pd.DataFrame]:
    """Select exact panel rows, retaining original source row order and failures."""
    key = canonical_asset_stem(key)
    if key == "mf1_hr_context":
        effects = _source(sources, "effects")
        clocks = _take(effects, effects.method.eq("monotone"), key=key, role="clocks").loc[
            :, list(CONTEXT_CLOCK_COLUMNS)
        ]
        _require_count(clocks, len(declared_frame_keys()), key=key, role="clocks")
        intervals = _source(sources, "intervals")
        worked_intervals = _take(
            intervals,
            intervals.dataset.eq("NHANES_III") & intervals.clock.eq("phenoage"),
            key=key,
            role="intervals",
        )
        _require_count(worked_intervals, 3, key=key, role="intervals")
        return {
            "clocks": clocks,
            "intervals": worked_intervals,
            "leaderboard_entries": read_leaderboard_author_entries(),
            "literature": context_literature_frame(),
        }
    if key == "mf1_nhanes_monotone_spacing":
        return {"worked": _source(sources, "worked").copy()}
    if key == "mf1_nhanes_age_blend_residual":
        return {"residual_density": _source(sources, "residual_density").copy()}
    if key in ("mf1_nhanes_monotone_hr_dose", "mf1_nhanes_age_blend_hr_dose"):
        method = "monotone" if "monotone" in key else "age_blend"
        detail = _source(sources, "dose_detail")
        rows = _take(
            detail,
            detail.dataset.eq("NHANES_III")
            & detail.clock.eq("phenoage")
            & detail.method.eq(method),
            key=key,
            role="dose_detail",
        )
        _require_count(rows, len(_method_doses(analysis, method)), key=key, role="dose_detail")
        if method == "age_blend":
            rows = add_analytic_doses(
                rows,
                _source(sources, "effects"),
                fixed_weight=analysis.fixed_attacks.age_blend_weight,
            )
            rows["displayed"] = rows.dose.le(ANALYTIC_DISPLAY_MAX_WEIGHT)
        return {"dose_detail": rows}
    if key == "mf2_robust_schematic":
        return {"illustration": _source(sources, "illustration").copy()}
    if key in ("mf2_hr_ratio_settings", "mf2_hr_ratio_distribution", "mf2_hr_ratio_vs_delta_c"):
        effects = _source(sources, "effects")
        rows = _paired_effects_rows(effects, key=key)
        if key.endswith("hr_ratio_vs_delta_c"):
            mask = reportable_finite_estimate_mask(effects.fit_status) & np.isfinite(
                effects.delta_c
            )
            limits = linear_limits(effects.loc[mask, "delta_c"].to_numpy(float), include_zero=True)
            rows["shared_delta_c_min"] = limits[0]
            rows["shared_delta_c_max"] = limits[1]
        return {"effects": rows}
    if key == "mf2_robust_hr_comparison":
        effect_rows = _paired_effects_rows(_source(sources, "effects"), key=key)
        robust_rows = _source(sources, "robust").copy()
        _require_count(robust_rows, len(declared_frame_keys()) * 3, key=key, role="robust")
        return {"effects": effect_rows, "robust": robust_rows}
    if key == _MF2_STANDARD_ROBUST:
        effects = _source(sources, "effects")
        robust = _source(sources, "robust")
        # The weak-fit rings mark original-score fits, so the builder must carry the
        # original Standard fit's own status rather than the attacked fit_status.
        if ORIGINAL_CONVERGENCE_COLUMN not in effects.columns:
            raise ValueError(f"{key} requires {ORIGINAL_CONVERGENCE_COLUMN} in the effects source")
        original_effects = _take(effects, effects.method.eq("monotone"), key=key, role="effects")
        original_robust = _take(robust, robust.score_state.eq("original"), key=key, role="robust")
        _require_count(original_effects, len(declared_frame_keys()), key=key, role="effects")
        _require_count(original_robust, len(declared_frame_keys()), key=key, role="robust")
        return {"effects": original_effects, "robust": original_robust}
    if key.startswith(("edf1_", "edf2_")):
        if key.endswith("candidate_search"):
            return {"candidate_grid": _source(sources, "candidate_grid").copy()}
        match = re.fullmatch(
            r"edf2_(monotone|age_blend)_"
            r"(dnam|transcriptomic|bloodchem|proteomic)_dose_(hr|c)",
            key,
        )
        if match is None:
            raise ValueError(f"unknown ED2 asset: {key}")
        method, modality, _metric = match.groups()
        expected_doses = len(_method_doses(analysis, method))
        modality_frames = sum(
            declared_frame_modalities()[frame_key] == modality
            for frame_key in declared_frame_keys()
        )
        roles = {}
        for role in ("dose_detail", "dose_summary"):
            source = _source(sources, role)
            rows = _take(
                source,
                source.method.eq(method) & source.modality.eq(modality),
                key=key,
                role=role,
            )
            _require_count(
                rows,
                expected_doses * (modality_frames if role == "dose_detail" else 1),
                key=key,
                role=role,
            )
            roles[role] = rows
        return roles
    if key.startswith("edf7_"):
        dataset_by_key = _interval_dataset_by_asset()
        if key not in dataset_by_key:
            raise ValueError(f"unknown ED7 asset: {key}")
        intervals = _source(sources, "intervals")
        rows = _take(
            intervals, intervals.dataset.eq(dataset_by_key[key]), key=key, role="intervals"
        )
        frame_count = sum(dataset == dataset_by_key[key] for dataset, _ in declared_frame_keys())
        _require_count(rows, 3 * frame_count, key=key, role="intervals")
        return {"intervals": rows}
    if key.startswith("edf4_"):
        modality = _modality_from_key(key)
        matrix = _source(sources, "matrix")
        rows = _take(matrix, matrix.modality.eq(modality), key=key, role="matrix")
        frame_count = len(_modality_frame_keys(modality))
        _require_count(rows, 2 * 3 * frame_count, key=key, role="matrix")
        rows.insert(0, "record_kind", rows.estimator)
        return {"matrix": rows}
    if key.startswith("edf6_"):
        comparison = _source(sources, "comparison")
        state = "monotone" if "monotone" in key else "age_blend"
        rows = _take(comparison, comparison.score_state.eq(state), key=key, role="comparison")
        _require_count(rows, len(comparison_frame_keys()) * 3, key=key, role="comparison")
        return {"comparison": rows}
    if key.startswith("edf5_"):
        return {"known_hr": select_known_hr_rows(_source(sources, "known_hr"), key)}
    if key.startswith("edf8_"):
        modality = _modality_from_key(key)
        ph = _source(sources, "ph")
        positive = ph.loc[ph.ph_p.gt(0), "ph_p"].to_numpy(float)
        zero_floor = (
            max(float(positive.min()) / 10.0, np.nextafter(0.0, 1.0)) if len(positive) else 1e-300
        )
        rows = _take(ph, ph.modality.eq(modality), key=key, role="ph")
        frame_count = len(_modality_frame_keys(modality))
        _require_count(rows, frame_count * 3, key=key, role="ph")
        rows["normalization_zero_floor"] = zero_floor
        return {"ph": rows}
    if key.startswith("edf9_"):
        frame_by_key = _diagnostic_frame_by_asset()
        if key not in frame_by_key:
            raise ValueError(f"unknown ED9 asset: {key}")
        dataset, clock = frame_by_key[key]
        bins = _frame(_source(sources, "bins"), dataset, clock, key=key, role="bins")
        smooths = _frame(_source(sources, "smooths"), dataset, clock, key=key, role="smooths")
        _require_count(bins, analysis.martingale.n_bins, key=key, role="bins")
        _require_count(smooths, analysis.martingale.x_grid_size, key=key, role="smooths")
        return {"bins": bins, "smooths": smooths}
    if key.startswith("edf3_"):
        return _r2d_roles(key, sources, analysis)
    raise ValueError(f"no atomic figure-data projection for {key}")


def _r2d_roles(
    key: str, sources: Mapping[str, pd.DataFrame], analysis: AnalysisConfig
) -> dict[str, pd.DataFrame]:
    """Select one Extended Data 3 panel's signed R2_D dose or effect rows."""
    if match := re.fullmatch(_ED3_DOSE_PATTERN, key):
        method, modality = match.groups()
        roles = {}
        for role, count in (
            ("r2d_dose_detail", len(_modality_frame_keys(modality))),
            ("r2d_dose_summary", 1),
        ):
            source = _source(sources, role)
            rows = _take(
                source,
                source.method.eq(method) & source.modality.eq(modality),
                key=key,
                role=role,
            )
            _require_count(rows, count * len(_method_doses(analysis, method)), key=key, role=role)
            roles[role] = rows
        return roles
    if match := re.fullmatch(_ED3_SCATTER_PATTERN, key):
        effects = _source(sources, "r2d_effects")
        rows = _take(effects, effects.method.eq(match.group(1)), key=key, role="r2d_effects")
        _require_count(rows, len(declared_frame_keys()), key=key, role="r2d_effects")
        # One Δ signed R2_D axis across both mechanisms, as Main Figure 2 shares its ΔC axis.
        mask = reportable_finite_estimate_mask(effects.fit_status) & np.isfinite(
            effects.delta_signed_r2d
        )
        limits = linear_limits(
            effects.loc[mask, "delta_signed_r2d"].to_numpy(float), include_zero=True
        )
        rows[_ED3_SHARED_LIMITS[0]] = limits[0]
        rows[_ED3_SHARED_LIMITS[1]] = limits[1]
        return {"r2d_effects": rows}
    raise ValueError(f"unknown ED3 asset: {key}")


def _combine_roles(roles: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    if len(roles) == 1:
        return next(iter(roles.values())).reset_index(drop=True)
    if "record_kind" in set().union(*(set(frame.columns) for frame in roles.values())):
        raise ValueError("multi-role sources cannot already declare record_kind")
    parts = []
    for role, frame in roles.items():
        part = frame.copy()
        part.insert(0, "record_kind", role)
        parts.append(part)
    return pd.concat(parts, ignore_index=True, sort=False)


def _check_roles(roles: Mapping[str, pd.DataFrame], *, key: str) -> None:
    if not roles:
        raise ValueError(f"{key} has no quantitative roles")
    for role, rows in roles.items():
        if rows.empty or rows.columns.has_duplicates or rows.isna().to_numpy().all(axis=1).any():
            raise ValueError(f"{key} {role} has invalid rows or columns")
        if {"dataset", "clock"}.issubset(rows.columns):
            keys = set(rows.loc[:, _KEY_COLUMNS].itertuples(index=False, name=None))
            if not keys.issubset(set(declared_frame_keys())):
                raise ValueError(f"{key} {role} contains undeclared frame rows")


def serialize_atomic_figure_payloads(
    sources: Mapping[str, pd.DataFrame],
    registry: Mapping[str, FigurePartSpec],
    *,
    analysis: AnalysisConfig,
    root: Path = FIGURE_DATA_ROOT,
) -> dict[Path, bytes]:
    """Build one independently readable CSV for each quantitative registry asset.

    ``sources`` must contain complete tables already checked by their scientific
    family validators. This function also checks the exact panel slices and that each
    multi-role CSV reads back with the same row counts before any caller can publish the group.
    """
    if not registry:
        raise ValueError("atomic figure registry must be nonempty")
    validated = _validate_shared_sources(sources, analysis)
    if any(canonical_asset_stem(key).startswith("edf4_") for key in registry):
        validated[_SOURCE_NAMES["matrix"]] = validate_hr_pvalue_sources(
            _source(validated, "intervals"), _source(validated, "robust")
        )
    payloads: dict[Path, bytes] = {}
    stems: set[str] = set()
    for registry_key, spec in registry.items():
        if registry_key != spec.key:
            raise ValueError("atomic figure registry keys must match their specifications")
        stem = canonical_asset_stem(spec.key)
        if stem in stems:
            raise ValueError(f"duplicate atomic figure stem: {stem}")
        stems.add(stem)
        if stem in _NONQUANTITATIVE:
            if spec.sources:
                raise ValueError(f"nonquantitative asset {stem} declares a source")
            continue
        roles = _roles_for_asset(stem, validated, analysis)
        _check_roles(roles, key=stem)
        frame = _combine_roles(roles)
        path = atomic_figure_path(spec, root=root)
        payload = dataframe_csv_bytes(frame, index=False, expected_columns=tuple(frame.columns))
        if len(pd.read_csv(io.BytesIO(payload))) != sum(len(part) for part in roles.values()):
            raise ValueError(f"{stem} atomic payload changed role row counts")
        payloads[path] = payload
    return payloads


def read_atomic_figure_payload(
    payload: bytes | Path, *, roles: Mapping[str, tuple[str, ...]]
) -> dict[str, pd.DataFrame]:
    """Reopen one atomic CSV as exact role frames for a panel builder.

    ``roles`` names the expected record kinds and original role columns. For a
    one-role file, no ``record_kind`` column is written unless the role itself
    uses it (the ED4 estimator matrix). An unknown or missing kind or column raises
    ``ValueError``.
    """
    if not roles:
        raise ValueError("atomic payload must declare at least one role")
    data = payload.read_bytes() if isinstance(payload, Path) else payload
    frame = pd.read_csv(io.BytesIO(data))
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("atomic payload must be nonempty with distinct columns")
    if len(roles) == 1:
        role, columns = next(iter(roles.items()))
        if tuple(frame.columns) != columns:
            raise ValueError(f"atomic {role} columns differ from the role contract")
        return {role: frame}
    if "record_kind" not in frame.columns or set(frame.record_kind) != set(roles):
        raise ValueError("atomic payload record kinds differ from role declaration")
    expected = {"record_kind", *(column for columns in roles.values() for column in columns)}
    if set(frame.columns) != expected:
        raise ValueError("atomic payload columns differ from the role union")
    decoded = {}
    for role, columns in roles.items():
        rows = frame.loc[frame.record_kind.eq(role)]
        if rows.empty:
            raise ValueError(f"atomic payload has no {role} rows")
        other = set(frame.columns) - {"record_kind", *columns}
        if rows.loc[:, list(other)].notna().any(axis=None):
            raise ValueError(f"atomic {role} rows contain values from another role")
        decoded[role] = rows.loc[:, columns].reset_index(drop=True)
    return decoded


def atomic_role_columns(key: str) -> dict[str, tuple[str, ...]]:
    """Return the exact CSV role schemas used by one atomic renderer."""
    key = canonical_asset_stem(key)
    if key in _NONQUANTITATIVE:
        return {}
    if key == "mf1_hr_context":
        return {
            "clocks": CONTEXT_CLOCK_COLUMNS,
            "intervals": ED7_INTERVAL_COLUMNS,
            "leaderboard_entries": AUTHOR_ENTRIES_COLUMNS,
            "literature": CONTEXT_LITERATURE_COLUMNS,
        }
    if key == "mf1_nhanes_monotone_spacing":
        return {"worked": WORKED_COLUMNS}
    if key == "mf1_nhanes_age_blend_residual":
        return {"residual_density": RESIDUAL_DENSITY_COLUMNS}
    if key.startswith("mf1_nhanes_"):
        return {
            "dose_detail": (*DOSE_DETAIL_COLUMNS, *ANALYTIC_COLUMNS, "displayed")
            if "age_blend" in key
            else DOSE_DETAIL_COLUMNS
        }
    if key == "mf2_robust_schematic":
        return {"illustration": ILLUSTRATION_COLUMNS}
    if key == "mf2_robust_hr_comparison":
        return {"effects": EFFECTS_COLUMNS, "robust": ROBUST_COLUMNS}
    if key == _MF2_STANDARD_ROBUST:
        return {"effects": EFFECTS_SOURCE_COLUMNS, "robust": ROBUST_COLUMNS}
    if key.startswith("mf2_"):
        return {
            "effects": (
                *EFFECTS_COLUMNS,
                "shared_delta_c_min",
                "shared_delta_c_max",
            )
            if key.endswith("hr_ratio_vs_delta_c")
            else EFFECTS_COLUMNS
        }
    if key.startswith(("edf1_", "edf2_")):
        return (
            {"candidate_grid": CANDIDATE_GRID_COLUMNS}
            if key.endswith("candidate_search")
            else {"dose_detail": DOSE_DETAIL_COLUMNS, "dose_summary": DOSE_SUMMARY_COLUMNS}
        )
    if key.startswith("edf7_"):
        return {"intervals": ED7_INTERVAL_COLUMNS}
    if key.startswith("edf4_"):
        return {"matrix": ("record_kind", *ED4_COLUMNS)}
    if key.startswith("edf6_"):
        return {"comparison": COMPARISON_COLUMNS}
    if key.startswith("edf5_"):
        return {"known_hr": KNOWN_HR_COLUMNS}
    if key.startswith("edf8_"):
        return {"ph": (*ED8_PH_COLUMNS, "normalization_zero_floor")}
    if key.startswith("edf9_"):
        return {"bins": ED9_BIN_COLUMNS, "smooths": ED9_SMOOTH_COLUMNS}
    if re.fullmatch(_ED3_DOSE_PATTERN, key):
        return {
            "r2d_dose_detail": R2D_DOSE_DETAIL_COLUMNS,
            "r2d_dose_summary": R2D_DOSE_SUMMARY_COLUMNS,
        }
    if re.fullmatch(_ED3_SCATTER_PATTERN, key):
        return {"r2d_effects": (*R2D_EFFECT_COLUMNS, *_ED3_SHARED_LIMITS)}
    raise ValueError(f"unknown quantitative asset: {key}")


def _require_exact_grid(
    rows: pd.DataFrame, columns: tuple[str, ...], expected: set[tuple[object, ...]], *, key: str
) -> None:
    """Reject missing, repeated or foreign marks in a projected panel grid."""

    def normalized(mark: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(
            round(float(value), 12) if isinstance(value, (float, np.floating)) else value
            for value in mark
        )

    observed = [
        normalized(mark) for mark in rows.loc[:, columns].itertuples(index=False, name=None)
    ]
    target = {normalized(mark) for mark in expected}
    if len(observed) != len(expected) or set(observed) != target:
        raise ValueError(f"{key} has incomplete or duplicate panel marks on {columns}")


def _require_shared_axis_limits(
    frame: pd.DataFrame,
    *,
    value_column: str,
    limit_columns: tuple[str, str],
    label: str,
    key: str,
) -> None:
    """Require finite, constant shared axis limits that bracket every plotted value."""
    low, high = (frame[column].to_numpy(float) for column in limit_columns)
    if (
        not np.isfinite(low).all()
        or not np.isfinite(high).all()
        or not np.equal(low, low[0]).all()
        or not np.equal(high, high[0]).all()
        or not low[0] < high[0]
    ):
        raise ValueError(f"{key} {label} must be finite and constant")
    plotted = frame.loc[
        reportable_finite_estimate_mask(frame.fit_status) & np.isfinite(frame[value_column]),
        value_column,
    ].to_numpy(float)
    if plotted.size and (plotted.min() < low[0] or plotted.max() > high[0]):
        raise ValueError(f"{key} {label} omit plotted points")


def _accepted_atomic_roles(
    stem: str, path: Path, roles: dict[str, tuple[str, ...]]
) -> dict[str, tuple[str, ...]]:
    """Accept a standard-versus-robust CSV that lacks the original-fit status column.

    The builder writes ``original_convergence`` for that panel. A file without the column
    stays readable, and its rings then follow the robust status alone.
    """
    if stem != _MF2_STANDARD_ROBUST:
        return roles
    header = pd.read_csv(path, nrows=0).columns
    if ORIGINAL_CONVERGENCE_COLUMN in header:
        return roles
    return {**roles, "effects": EFFECTS_COLUMNS}


def load_atomic_part_inputs(
    key: str, path: Path, *, analysis: AnalysisConfig
) -> dict[str, pd.DataFrame]:
    """Read a single same-stem CSV and verify its exact panel key inventory."""
    stem = canonical_asset_stem(key)
    if path.stem != stem:
        raise ValueError(f"{stem} renderer received a different asset's figure data")
    roles = _accepted_atomic_roles(stem, path, atomic_role_columns(stem))
    if not roles:
        raise ValueError(f"{stem} has no quantitative figure data")
    frames = read_atomic_figure_payload(path, roles=roles)
    if stem.startswith("edf9_"):
        expected_frame = _diagnostic_frame_by_asset()[stem]
        frames["bins"], frames["smooths"] = validate_martingale_panel_sources(
            frames["bins"], frames["smooths"], analysis.martingale, frame_key=expected_frame
        )
    elif stem.startswith("edf8_"):
        modality = _modality_from_key(stem)
        rows = frames["ph"]
        expected_keys = _modality_frame_keys(modality)
        if (
            set(rows.modality) != {modality}
            or set(rows.loc[:, _KEY_COLUMNS].itertuples(index=False, name=None)) != expected_keys
            or len(rows) != 3 * len(expected_keys)
            or rows.normalization_zero_floor.nunique() != 1
        ):
            raise ValueError(f"{stem} has incomplete PH panel coverage")
        _require_exact_grid(
            rows,
            ("dataset", "clock", "score_state"),
            {
                (dataset, clock, state)
                for dataset, clock in expected_keys
                for state in ("original", "monotone", "age_blend")
            },
            key=stem,
        )
        floor = rows.normalization_zero_floor.to_numpy(float)
        positive_p = rows.loc[rows.ph_p.gt(0), "ph_p"].to_numpy(float)
        if (
            not np.isfinite(floor).all()
            or not (floor > 0).all()
            or not np.equal(floor, floor[0]).all()
            or (len(positive_p) and not floor[0] < float(positive_p.min()))
        ):
            raise ValueError(f"{stem} normalization zero floor must be finite and below P values")
    elif stem.startswith("edf4_"):
        rows = frames["matrix"]
        modality = _modality_from_key(stem)
        expected_keys = _modality_frame_keys(modality)
        if (
            set(rows.modality) != {modality}
            or set(rows.loc[:, _KEY_COLUMNS].itertuples(index=False, name=None)) != expected_keys
            or len(rows) != 6 * len(expected_keys)
            or set(rows.record_kind) != {"standard", "robust"}
            or not rows.record_kind.eq(rows.estimator).all()
        ):
            raise ValueError(f"{stem} has incomplete HR matrix coverage")
        _require_exact_grid(
            rows,
            ("dataset", "clock", "score_state", "estimator"),
            {
                (dataset, clock, state, estimator)
                for dataset, clock in expected_keys
                for state in ("original", "monotone", "age_blend")
                for estimator in ("standard", "robust")
            },
            key=stem,
        )
        validate_hr_pvalue_panel_rows(rows.drop(columns="record_kind"))
    elif stem.startswith("edf6_"):
        rows = frames["comparison"]
        state = "monotone" if "monotone" in stem else "age_blend"
        if (
            set(rows.score_state) != {state}
            or len(rows) != 3 * len(comparison_frame_keys())
            or set(rows.loc[:, _KEY_COLUMNS].itertuples(index=False, name=None))
            != set(comparison_frame_keys())
        ):
            raise ValueError(f"{stem} has incomplete estimator comparison coverage")
        _require_exact_grid(
            rows,
            ("dataset", "clock", "estimator"),
            {
                (dataset, clock, estimator)
                for dataset, clock in comparison_frame_keys()
                for estimator in ESTIMATORS
            },
            key=stem,
        )
    elif stem.startswith("edf5_"):
        frames["known_hr"] = validate_known_hr_panel(
            frames["known_hr"], stem, analysis.known_hr_simulation
        )
    elif stem.startswith("edf7_"):
        dataset = _interval_dataset_by_asset()[stem]
        rows = frames["intervals"]
        expected_keys = {key for key in declared_frame_keys() if key[0] == dataset}
        if (
            set(rows.dataset) != {dataset}
            or set(rows.loc[:, _KEY_COLUMNS].itertuples(index=False, name=None)) != expected_keys
            or len(rows) != 3 * len(expected_keys)
        ):
            raise ValueError(f"{stem} has incomplete interval panel coverage")
        _require_exact_grid(
            rows,
            ("dataset", "clock", "score_state"),
            {
                (dataset, clock, state)
                for dataset, clock in expected_keys
                for state in ("original", "monotone", "age_blend")
            },
            key=stem,
        )
        frames["intervals"] = validate_interval_panel_rows(rows)
    elif stem == "mf2_robust_schematic":
        frames["illustration"] = validate_illustration_source(
            frames["illustration"],
            config=analysis.robust_hr,
            illustration=analysis.figure_illustration,
        )
    elif stem == "mf2_robust_hr_comparison":
        frames["effects"] = validate_effects_source(frames["effects"])
        frames["robust"] = validate_robust_source(frames["robust"])
    elif stem == "mf1_hr_context":
        _require_exact_grid(
            frames["clocks"],
            ("dataset", "clock"),
            set(declared_frame_keys()),
            key=stem,
        )
        _require_exact_grid(
            frames["intervals"],
            ("dataset", "clock", "score_state"),
            {("NHANES_III", "phenoage", state) for state in ("original", "monotone", "age_blend")},
            key=stem,
        )
        frames["intervals"] = validate_interval_panel_rows(frames["intervals"])
        entries = frames["leaderboard_entries"]
        if entries.empty or set(entries["author"]) != {"J.R.", "L.P.D.L.C."}:
            raise ValueError(f"{stem} leaderboard entries must cover J.R. and L.P.D.L.C.")
        frames["literature"] = validate_context_literature(frames["literature"])
    elif stem == "mf1_nhanes_monotone_spacing":
        frames["worked"] = validate_worked_source(frames["worked"], analysis.fixed_attacks)
    elif stem == "mf1_nhanes_age_blend_residual":
        frames["residual_density"] = validate_age_blend_residual_source(frames["residual_density"])
    elif stem == "edf1_nhanes_monotone_candidate_search":
        frames["candidate_grid"] = validate_candidate_grid_source(
            frames["candidate_grid"], analysis.sweeps
        )
    elif stem.startswith(("edf1_", "edf2_")):
        match = re.fullmatch(
            r"edf2_(monotone|age_blend)_"
            r"(dnam|transcriptomic|bloodchem|proteomic)_dose_(hr|c)",
            stem,
        )
        if match is None:
            raise ValueError(f"unknown ED2 atomic asset: {stem}")
        method, modality, _ = match.groups()
        doses = _method_doses(analysis, method)
        modality_keys = _modality_frame_keys(modality)
        _require_exact_grid(
            frames["dose_detail"],
            ("dataset", "clock", "method", "dose"),
            {(dataset, clock, method, dose) for dataset, clock in modality_keys for dose in doses},
            key=stem,
        )
        _require_exact_grid(
            frames["dose_summary"],
            ("modality", "method", "dose"),
            {(modality, method, dose) for dose in doses},
            key=stem,
        )
    elif stem in ("mf1_nhanes_monotone_hr_dose", "mf1_nhanes_age_blend_hr_dose"):
        method = "monotone" if "monotone" in stem else "age_blend"
        doses = _method_doses(analysis, method)
        _require_exact_grid(
            frames["dose_detail"],
            ("dataset", "clock", "method", "dose"),
            {("NHANES_III", "phenoage", method, dose) for dose in doses},
            key=stem,
        )
    elif stem.startswith("mf2_") and "effects" in frames:
        methods = ("monotone",) if stem == _MF2_STANDARD_ROBUST else ("monotone", "age_blend")
        _require_exact_grid(
            frames["effects"],
            ("dataset", "clock", "method"),
            {
                (dataset, clock, method)
                for dataset, clock in declared_frame_keys()
                for method in methods
            },
            key=stem,
        )
        if stem.endswith("hr_ratio_vs_delta_c"):
            _require_shared_axis_limits(
                frames["effects"],
                value_column="delta_c",
                limit_columns=("shared_delta_c_min", "shared_delta_c_max"),
                label="shared delta-C limits",
                key=stem,
            )
        if "robust" in frames:
            _require_exact_grid(
                frames["robust"],
                ("dataset", "clock", "score_state"),
                {(dataset, clock, "original") for dataset, clock in declared_frame_keys()},
                key=stem,
            )
    elif stem.startswith("edf3_"):
        _check_r2d_panel(stem, frames, analysis)
    return frames


def _check_r2d_panel(stem: str, frames: dict[str, pd.DataFrame], analysis: AnalysisConfig) -> None:
    """Require one Extended Data 3 panel's exact marks and its shared Δ axis."""
    if match := re.fullmatch(_ED3_DOSE_PATTERN, stem):
        method, modality = match.groups()
        doses = _method_doses(analysis, method)
        _require_exact_grid(
            frames["r2d_dose_detail"],
            ("dataset", "clock", "method", "dose"),
            {
                (dataset, clock, method, dose)
                for dataset, clock in _modality_frame_keys(modality)
                for dose in doses
            },
            key=stem,
        )
        _require_exact_grid(
            frames["r2d_dose_summary"],
            ("modality", "method", "dose"),
            {(modality, method, dose) for dose in doses},
            key=stem,
        )
        return
    match = re.fullmatch(_ED3_SCATTER_PATTERN, stem)
    if match is None:
        raise ValueError(f"unknown ED3 atomic asset: {stem}")
    effects = frames["r2d_effects"]
    _require_exact_grid(
        effects,
        ("dataset", "clock", "method"),
        {(dataset, clock, match.group(1)) for dataset, clock in declared_frame_keys()},
        key=stem,
    )
    _require_shared_axis_limits(
        effects,
        value_column="delta_signed_r2d",
        limit_columns=_ED3_SHARED_LIMITS,
        label="shared delta signed R2_D limits",
        key=stem,
    )


def validate_shared_atomic_scales(
    specs: Mapping[str, FigurePartSpec],
    figure_data_dir: Path,
    *,
    analysis: AnalysisConfig,
) -> None:
    """Check cross-panel scale contracts before a source-only family export."""
    scale_families = (
        (
            "shared delta-C limits",
            ("mf2_hr_ratio_vs_delta_c",),
            "effects",
            ("shared_delta_c_min", "shared_delta_c_max"),
        ),
        (
            "shared delta signed R2_D limits",
            (
                "edf3_monotone_hr_ratio_vs_delta_r2d",
                "edf3_age_blend_hr_ratio_vs_delta_r2d",
            ),
            "r2d_effects",
            _ED3_SHARED_LIMITS,
        ),
        (
            "global PH zero floor",
            (
                "edf8_dnam_ph_matrix",
                "edf8_transcriptomic_ph_matrix",
                "edf8_bloodchem_ph_matrix",
                "edf8_proteomic_ph_matrix",
            ),
            "ph",
            ("normalization_zero_floor",),
        ),
    )
    for label, keys, role, columns in scale_families:
        present = set(keys) & set(specs)
        if not present:
            continue
        if present != set(keys):
            raise ValueError(f"{label} requires its complete atomic panel family")
        values = []
        for key in keys:
            spec = specs[key]
            path = atomic_figure_path(spec, root=figure_data_dir)
            rows = load_atomic_part_inputs(key, path, analysis=analysis)[role]
            values.append(tuple(float(rows[column].iat[0]) for column in columns))
        if len(set(values)) != 1:
            raise ValueError(f"{label} differs across atomic panels")


__all__ = [
    "FIGURE_DATA_ROOT",
    "atomic_figure_path",
    "atomic_role_columns",
    "canonical_asset_stem",
    "load_atomic_part_inputs",
    "read_atomic_figure_payload",
    "serialize_atomic_figure_payloads",
    "validate_shared_atomic_scales",
]
