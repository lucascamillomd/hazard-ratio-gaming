#!/usr/bin/env python3
"""Build aggregate descriptive summaries of the prespecified fixed attacks."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_biological_cohorts,
    declared_frame_modalities,
    require_repository_scope,
)
from hrgaming.configuration import FixedAttacksConfig, PyagingConfig, QuartilesConfig
from hrgaming.core.gaming_methods import fixed_attack_labels
from hrgaming.core.hr_metrics import (
    CONVERGED_ESTIMABLE,
    FIT_FAILED,
    NONESTIMABLE,
    WEAKLY_IDENTIFIED,
    reportable_finite_estimate_mask,
)
from hrgaming.frame_grid import FIXED_ATTACK_METHODS, validate_declared_frame_grid
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import TABLES

SCORE_ONLY = FIXED_ATTACK_METHODS
_ATTACK_ESTIMATES = (
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
)
_PRIMARY_STATUSES = {"ok", WEAKLY_IDENTIFIED, NONESTIMABLE, FIT_FAILED}
_COX_STATUSES = {CONVERGED_ESTIMABLE, WEAKLY_IDENTIFIED, NONESTIMABLE, FIT_FAILED}
_DERIVED_TABLE_KEYS = {
    "gaming_per_dataset_method.csv": ("dataset", "modality", "method"),
    "gaming_per_dataset_method_avg.csv": ("dataset", "modality", "method"),
    "method_summary.csv": ("method",),
    "cross_dataset_gaming_summary.csv": ("dataset", "modality"),
}
_DESCRIPTIVE_COLUMNS = (
    "n_frames",
    "n_estimable_frames",
    "n_nonestimable_frames",
    "n_total",
    "n_converged_estimable",
    "n_weakly_identified",
    "n_nonestimable",
    "n_fit_failed",
    "summary_status",
    "original_HR_min",
    "original_HR_q25",
    "original_HR_median",
    "original_HR_q75",
    "original_HR_max",
    "attacked_HR_min",
    "attacked_HR_q25",
    "attacked_HR_median",
    "attacked_HR_q75",
    "attacked_HR_max",
    "log10_HR_fold_min",
    "log10_HR_fold_q25",
    "log10_HR_fold_median",
    "log10_HR_fold_q75",
    "log10_HR_fold_max",
    "dC_min",
    "dC_q25",
    "dC_median",
    "dC_q75",
    "dC_max",
)
_ARM_COLUMNS = (
    "biological_cohort_id",
    "analysis_arm_id",
    "dependence_group",
    "independent_evidence_unit",
    "dependent_modality_arms",
    "analysis_unit",
    "independent_replications",
)
_DERIVED_TABLE_COLUMNS = {
    "gaming_per_dataset_method.csv": (
        "dataset",
        "modality",
        "method",
        *_DESCRIPTIVE_COLUMNS,
        *_ARM_COLUMNS,
    ),
    "gaming_per_dataset_method_avg.csv": (
        "dataset",
        "modality",
        "method",
        "n_frames",
        "n_estimable_frames",
        "n_nonestimable_frames",
        "n_total",
        "n_converged_estimable",
        "n_weakly_identified",
        "n_nonestimable",
        "n_fit_failed",
        "summary_status",
        "original_HR_median",
        "attacked_HR_median",
        "log10_HR_fold_median",
        "dC_median",
        *_ARM_COLUMNS,
    ),
    "method_summary.csv": (
        "method",
        *_DESCRIPTIVE_COLUMNS,
        "n_biological_cohorts",
        "n_modality_arms",
        "analysis_unit",
        "contains_within_cohort_dependence",
        "independent_replications",
        "independent_evidence_unit",
    ),
    "cross_dataset_gaming_summary.csv": (
        "dataset",
        "modality",
        "monotone",
        "age_blend",
        *_ARM_COLUMNS,
    ),
}


def _as_frame(rows: pd.DataFrame | Iterable[dict]) -> pd.DataFrame:
    frame = rows.copy(deep=True) if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("all_gaming_results must contain at least one fixed-attack row")
    return frame


def _normalize_result_numerics(source: pd.DataFrame) -> pd.DataFrame:
    """Return a copy whose estimate columns have strict numeric values."""
    source = source.copy(deep=True)
    numeric = ("original_HR", "original_p", "original_C", *_ATTACK_ESTIMATES)
    for column in numeric:
        try:
            source[column] = pd.to_numeric(source[column], errors="raise")
        except (TypeError, ValueError):
            raise ValueError(f"all_gaming_results.{column} must be numeric") from None
    return source


def _validate_baseline_estimates(source: pd.DataFrame) -> None:
    """Require finite original-score estimates with valid domains."""
    baseline = source[["original_HR", "original_p", "original_C"]].to_numpy(float)
    if not np.isfinite(baseline).all() or (source["original_HR"] <= 0).any():
        raise ValueError("original-score estimates must be finite with positive HR")
    if not source["original_p"].between(0, 1).all() or not source["original_C"].between(0, 1).all():
        raise ValueError("original-score p and C estimates must be between 0 and 1")


def _validate_attack_estimates(source: pd.DataFrame) -> None:
    """Require status-consistent fixed-attack estimates and errors."""
    reportable = reportable_finite_estimate_mask(source["fit_status"])
    if not source["fit_status"].isin(_PRIMARY_STATUSES).all():
        raise ValueError("all_gaming_results contains an unknown fit_status")
    if not source["cox_status"].isin(_COX_STATUSES).all():
        raise ValueError("all_gaming_results contains an unknown cox_status")
    expected_fit_status = source["cox_status"].where(
        source["cox_status"].ne(CONVERGED_ESTIMABLE), "ok"
    )
    if not source["fit_status"].eq(expected_fit_status).all():
        raise ValueError("all_gaming_results fit_status and cox_status are incoherent")
    attack = source.loc[:, _ATTACK_ESTIMATES].to_numpy(float)
    if not np.isnan(attack[~reportable]).all():
        raise ValueError("non-reportable attack estimates must be missing")
    errors = source["fit_error"].fillna("").astype(str)
    if errors[reportable].str.strip().ne("").any():
        raise ValueError("reportable fit rows require a blank error")
    if errors[~reportable].str.strip().eq("").any():
        raise ValueError("non-reportable attack rows require an explicit fit_error")
    successful = source.loc[reportable, _ATTACK_ESTIMATES]
    if not np.isfinite(successful.to_numpy(float)).all():
        raise ValueError("fit_status ok requires finite attack estimates")
    if (
        (successful[["attacked_HR", "attacked_CI_low", "attacked_CI_high"]] <= 0).any().any()
        or not successful["attacked_p"].between(0, 1).all()
        or not successful["attacked_C"].between(0, 1).all()
    ):
        raise ValueError("fit_status ok attack estimates are invalid")
    if not (
        (successful["attacked_CI_low"] <= successful["attacked_HR"])
        & (successful["attacked_HR"] <= successful["attacked_CI_high"])
    ).all():
        raise ValueError("fit_status ok attack intervals must be ordered")


def _publication_scope(pyaging: PyagingConfig):
    """Return the publication inventory the merged fixed-attack table covers."""
    require_repository_scope(pyaging)
    return declared_frame_modalities()


def _validate_results(
    rows: pd.DataFrame | Iterable[dict],
    fixed_attacks: FixedAttacksConfig,
    pyaging: PyagingConfig,
) -> pd.DataFrame:
    """Return validated fixed-attack rows with descriptive derived values."""
    source = _as_frame(rows)
    required = {
        "dataset",
        "modality",
        "clock",
        "method",
        "attacked_variant",
        "original_HR",
        "original_p",
        "original_C",
        "fit_status",
        "cox_status",
        "fit_error",
        *_ATTACK_ESTIMATES,
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ValueError(f"all_gaming_results is missing required columns: {missing}")
    if not source["method"].isin(SCORE_ONLY).all():
        raise ValueError("all_gaming_results contains an unsupported fixed-attack method")
    expected = source["method"].map(fixed_attack_labels(fixed_attacks))
    if not source["attacked_variant"].eq(expected).all():
        raise ValueError("all_gaming_results contains a non-fixed attack candidate")
    validate_declared_frame_grid(
        source,
        name="all_gaming_results",
        grid_columns=("method",),
        expected_grid=((method,) for method in SCORE_ONLY),
        scope=_publication_scope(pyaging),
    )
    source = _normalize_result_numerics(source)
    _validate_baseline_estimates(source)
    _validate_attack_estimates(source)
    source["log10_HR_fold"] = np.log10(source["attacked_HR"]) - np.log10(source["original_HR"])
    source["dC"] = source["attacked_C"] - source["original_C"]
    return source


def _describe(values: pd.Series, prefix: str, quartiles: QuartilesConfig) -> dict[str, float]:
    """Return the quartiles and range of the finite values, computed deterministically."""
    finite = pd.to_numeric(values, errors="coerce").to_numpy(float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {
            f"{prefix}_min": np.nan,
            f"{prefix}_q25": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_q75": np.nan,
            f"{prefix}_max": np.nan,
        }
    q25, median, q75 = np.quantile(finite, quartiles.probabilities)
    return {
        f"{prefix}_min": float(np.min(finite)),
        f"{prefix}_q25": float(q25),
        f"{prefix}_median": float(median),
        f"{prefix}_q75": float(q75),
        f"{prefix}_max": float(np.max(finite)),
    }


def _aggregate(source: pd.DataFrame, keys: list[str], quartiles: QuartilesConfig) -> pd.DataFrame:
    """Aggregate fixed attacks without selecting or copying any source row."""
    rows: list[dict[str, object]] = []
    for key, group in source.groupby(keys, sort=True, dropna=False):
        key_values = key if isinstance(key, tuple) else (key,)
        estimable = group.loc[reportable_finite_estimate_mask(group["fit_status"])]
        status_counts = group["cox_status"].value_counts()
        record: dict[str, object] = dict(zip(keys, key_values, strict=True))
        record.update(
            {
                "n_frames": len(group),
                "n_estimable_frames": len(estimable),
                "n_nonestimable_frames": int(len(group) - len(estimable)),
                "n_total": len(group),
                "n_converged_estimable": int(status_counts.get(CONVERGED_ESTIMABLE, 0)),
                "n_weakly_identified": int(status_counts.get(WEAKLY_IDENTIFIED, 0)),
                "n_nonestimable": int(status_counts.get(NONESTIMABLE, 0)),
                "n_fit_failed": int(status_counts.get(FIT_FAILED, 0)),
                "summary_status": "ok" if len(estimable) else "no_estimable_attacks",
            }
        )
        record.update(_describe(group["original_HR"], "original_HR", quartiles))
        record.update(_describe(estimable["attacked_HR"], "attacked_HR", quartiles))
        record.update(_describe(estimable["log10_HR_fold"], "log10_HR_fold", quartiles))
        record.update(_describe(estimable["dC"], "dC", quartiles))
        rows.append(record)
    return pd.DataFrame(rows).sort_values(keys, kind="mergesort").reset_index(drop=True)


def _biological_cohorts(source: pd.DataFrame) -> pd.Series:
    """Return each source row's biological cohort (registry ``dependence``)."""
    return source["dataset"].map(declared_biological_cohorts())


def _arm_counts(source: pd.DataFrame) -> pd.Series:
    """Return the number of cohort-modality arms per biological cohort."""
    arms = source[["dataset", "modality"]].assign(cohort=_biological_cohorts(source))
    return arms.drop_duplicates().groupby("cohort", sort=False).size()


def _add_arm_semantics(frame: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Label cohort-modality arms and their shared biological evidence units.

    A cohort whose participants are drawn from another registered cohort shares
    that cohort's biological identity and dependence group; arms that share a
    biological cohort are dependent.
    """
    result = frame.copy(deep=True)
    cohort = _biological_cohorts(result)
    result["biological_cohort_id"] = cohort
    result["analysis_arm_id"] = result["dataset"] + "::" + result["modality"]
    result["dependence_group"] = cohort
    result["independent_evidence_unit"] = "biological_cohort"
    result["dependent_modality_arms"] = cohort.map(_arm_counts(source)).gt(1)
    return result


def build_derived_tables(
    all_gaming_results: pd.DataFrame | Iterable[dict],
    quartiles: QuartilesConfig,
    fixed_attacks: FixedAttacksConfig,
    pyaging: PyagingConfig,
) -> dict[str, pd.DataFrame]:
    """Build aggregate-only fixed-attack tables from injected results."""
    source = _validate_results(all_gaming_results, fixed_attacks, pyaging)
    # Dataset and modality jointly identify a cohort arm. Arms of one biological
    # cohort (NHANES_DNAM and NHANES_IV) stay visible as dependent arms.
    per_dataset = _aggregate(source, ["dataset", "modality", "method"], quartiles)
    per_dataset = _add_arm_semantics(per_dataset, source)
    per_dataset["analysis_unit"] = "dataset_clock_frame"
    per_dataset["independent_replications"] = False
    by_method = _aggregate(source, ["method"], quartiles)
    n_cohorts = _biological_cohorts(source).nunique()
    n_arms = source[["dataset", "modality"]].drop_duplicates().shape[0]
    contains_dependence = _arm_counts(source).gt(1).any()
    by_method["n_biological_cohorts"] = n_cohorts
    by_method["n_modality_arms"] = n_arms
    by_method["analysis_unit"] = "dataset_clock_frame"
    by_method["contains_within_cohort_dependence"] = bool(contains_dependence)
    by_method["independent_replications"] = False
    by_method["independent_evidence_unit"] = "biological_cohort"
    per_dataset_average = per_dataset.loc[
        :, list(_DERIVED_TABLE_COLUMNS["gaming_per_dataset_method_avg.csv"])
    ].copy()
    cross_dataset = per_dataset.pivot(
        index=["dataset", "modality"], columns="method", values="attacked_HR_median"
    ).reindex(columns=SCORE_ONLY)
    cross_dataset = cross_dataset.reset_index()
    cross_dataset = _add_arm_semantics(cross_dataset, source)
    cross_dataset["analysis_unit"] = "modality_arm"
    cross_dataset["independent_replications"] = False
    return {
        "gaming_per_dataset_method.csv": per_dataset,
        "gaming_per_dataset_method_avg.csv": per_dataset_average,
        "method_summary.csv": by_method,
        "cross_dataset_gaming_summary.csv": cross_dataset,
    }


def serialize_derived_tables(
    tables: dict[str, pd.DataFrame], *, tables_dir: Path = TABLES
) -> dict[Path, bytes]:
    """Return the validated bytes of the four derived tables without publishing them."""
    if set(tables) != set(_DERIVED_TABLE_COLUMNS):
        raise ValueError("derived table roles must match the exact four-table contract")
    payloads: dict[Path, bytes] = {}
    for filename, expected_columns in _DERIVED_TABLE_COLUMNS.items():
        payloads[Path(tables_dir) / filename] = dataframe_csv_bytes(
            tables[filename],
            index=False,
            expected_columns=expected_columns,
            unique_keys=_DERIVED_TABLE_KEYS[filename],
        )
    return payloads


def write_derived_tables(
    tables: dict[str, pd.DataFrame], *, tables_dir: Path = TABLES
) -> dict[str, Path]:
    """Serialize, reopen, and publish all four derived roles as one group.

    Args:
        tables: The derived tables from ``build_derived_tables``, keyed by filename.
        tables_dir: Existing directory that receives the canonical CSVs.

    Returns:
        The published paths keyed by filename, in the declared role order.

    Raises:
        ValueError: If the roles or a serialized CSV do not match their contracts.
    """
    payloads = serialize_derived_tables(tables, tables_dir=tables_dir)
    published = publish_bytes(payloads)
    return dict(zip(_DERIVED_TABLE_COLUMNS, published, strict=True))
