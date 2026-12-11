"""Project and validate the six-column HR and HR P-value matrices of Extended Data Figure 4.

``make verify`` checks that a clean rebuild reproduces the committed outputs exactly, so
it cannot catch sources that are wrong in the same way on every run. These validators
check the sources against each other and against the declared design instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
    declared_scope,
)
from hrgaming.core.hr_metrics import reportable_finite_estimate_mask
from hrgaming.figures.extended_data_figure_7.data import (
    ED7_FIT_STATUSES,
    ED7_INTERVAL_COLUMNS,
    validate_interval_source,
)
from hrgaming.figures.main_figure_2.data import (
    ROBUST_COLUMNS,
    ROBUST_FIT_STATUSES,
    validate_robust_source,
)
from hrgaming.frame_grid import table_fixed_states

ED4_ESTIMATOR_ORDER = ("standard", "robust")
ED4_STATE_ORDER = ("original", "monotone", "age_blend")


def ed3_planned_family_n() -> int:
    """Return the size of one estimator's planned family, declared frames times fixed states.

    ``config/analysis/scope.yaml`` sets the frame count.
    """
    return declared_scope().expected_frames * len(ED4_STATE_ORDER)


ED4_ADJUSTMENT_POLICY = "planned_family_failed_p_equals_1_q_not_displayed"
ED4_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "estimator",
    "score_state",
    "attack_method",
    "candidate",
    "hr_unit",
    "hr",
    "raw_p",
    "fit_status",
    "fit_error",
    "q_p",
    "multiplicity_planned_n",
    "multiplicity_estimable_n",
    "multiplicity_failed_n",
    "multiplicity_adjustment_policy",
)
_MATRIX_INDEX = ["dataset", "modality", "clock", "endpoint", "n", "n_events"]
# The cohort facts both estimators must agree on, per (dataset, clock, score_state).
_PAIRED_METADATA = ("modality", "endpoint", "n", "n_events")


def _project_standard(intervals: pd.DataFrame) -> pd.DataFrame:
    # validate_interval_source checks the whole ED7 contract, so it is not repeated here.
    frame = validate_interval_source(intervals)
    return pd.DataFrame(
        {
            "dataset": frame.dataset,
            "modality": frame.modality,
            "clock": frame.clock,
            "endpoint": frame.endpoint,
            "n": frame.n,
            "n_events": frame.n_events,
            "estimator": "standard",
            "score_state": frame.score_state,
            "attack_method": frame.method,
            "candidate": frame.candidate,
            "hr_unit": "observed_score_sd",
            "hr": frame.HR,
            "raw_p": frame.p,
            "fit_status": frame.fit_status,
            "fit_error": frame.fit_error,
        }
    )


def _project_robust(source: pd.DataFrame) -> pd.DataFrame:
    """Project the validated primary MF2 robust source into the ED4 matrix."""
    frame = validate_robust_source(source)
    expected_rows = len(declared_frame_keys()) * len(ED4_STATE_ORDER)
    if len(frame) != expected_rows:
        raise ValueError(f"primary robust source must contain {expected_rows} fixed-state rows")
    return pd.DataFrame(
        {
            "dataset": frame.dataset,
            "modality": frame.modality,
            "clock": frame.clock,
            "endpoint": frame.endpoint,
            "n": frame.n,
            "n_events": frame.n_events,
            "estimator": "robust",
            "score_state": frame.score_state,
            "attack_method": frame.attack_method,
            "candidate": frame.candidate,
            "hr_unit": frame.hr_unit,
            "hr": frame.robust_hr,
            "raw_p": frame.robust_p,
            "fit_status": frame.robust_fit_status,
            "fit_error": frame.robust_fit_error,
        }
    )


def _check_cross_source_agreement(standard: pd.DataFrame, robust: pd.DataFrame) -> None:
    """Require the two estimator arms to describe one and the same set of cohorts."""
    # This is the main check of the module, and no single-source module can make it. ED7
    # and MF2 each validate their own table alone, and both would pass while describing
    # different cohorts under the same (dataset, clock) label. An example is an intervals
    # table built before a QC drop and a diagnostics table built after it. This panel puts
    # their two HRs side by side in one cell, so if the underlying n and endpoint differ,
    # the figure compares two different experiments. Such an error is deterministic and
    # plausible, so make verify cannot see it.
    #
    # The outer join does two jobs. Its indicator catches a frame present in one arm but
    # not the other, and validate="one_to_one" catches a key repeated within an arm.
    metadata = [*_MATRIX_INDEX, "score_state"]
    comparison = standard[metadata].merge(
        robust[metadata],
        on=["dataset", "clock", "score_state"],
        how="outer",
        suffixes=("_standard", "_robust"),
        validate="one_to_one",
        indicator=True,
    )
    paired = comparison._merge.eq("both")
    if not paired.all() or any(
        not comparison[f"{field}_standard"].eq(comparison[f"{field}_robust"]).all()
        for field in _PAIRED_METADATA
    ):
        raise ValueError("standard and robust frame metadata must match exactly")


def _assign_bh_families(output: pd.DataFrame) -> pd.DataFrame:
    """Adjust each estimator's complete prespecified family of P values."""
    # Each estimator gets its own family instead of one family pooled over every cell.
    # The two arms estimate the same declared effects, so pooling would count every effect
    # twice and shrink q roughly toward the per-arm value at twice the rank, which always
    # yields more "significant" cells. On the real sources the pooled and per-estimator q
    # values differ by up to 0.16, so the choice changes the figure.
    #
    # A planned row whose fit failed stays in the planned family. Its P value is set to
    # 1.0 only inside the BH adjustment, and its displayed q stays missing. This keeps the
    # prespecified denominator without presenting a failed fit as evidence for the null.
    expected_cells = {
        (dataset, clock, state)
        for dataset, clock in declared_frame_keys()
        for state in ED4_STATE_ORDER
    }
    planned_n = ed3_planned_family_n()
    if len(expected_cells) != planned_n:
        raise ValueError(
            f"ED4 planned family declaration must contain exactly {planned_n} hypotheses"
        )
    if set(output["estimator"]) != set(ED4_ESTIMATOR_ORDER):
        raise ValueError("ED4 must contain exactly the two declared estimator families")
    output["q_p"] = np.nan
    output["multiplicity_planned_n"] = 0
    output["multiplicity_estimable_n"] = 0
    output["multiplicity_failed_n"] = 0
    output["multiplicity_adjustment_policy"] = ED4_ADJUSTMENT_POLICY
    for estimator in ED4_ESTIMATOR_ORDER:
        family_mask = output.estimator.eq(estimator)
        family = output.loc[family_mask]
        actual_cells = list(
            family[["dataset", "clock", "score_state"]].itertuples(index=False, name=None)
        )
        if len(actual_cells) != ed3_planned_family_n() or set(actual_cells) != expected_cells:
            raise ValueError(
                f"{estimator} must contain the exact {ed3_planned_family_n()}-test planned family"
            )
        if family.duplicated(["dataset", "clock", "score_state"]).any():
            raise ValueError(f"{estimator} planned family contains duplicate hypotheses")
        raw_p = family["raw_p"].to_numpy(float)
        estimable = np.isfinite(raw_p)
        estimable_n = int(estimable.sum())
        failed_n = ed3_planned_family_n() - estimable_n
        adjusted = multipletests(np.where(estimable, raw_p, 1.0), method="fdr_bh")[1]
        family_indices = family.index.to_numpy()
        output.loc[family_indices[estimable], "q_p"] = adjusted[estimable]
        output.loc[family_mask, "multiplicity_planned_n"] = ed3_planned_family_n()
        output.loc[family_mask, "multiplicity_estimable_n"] = estimable_n
        output.loc[family_mask, "multiplicity_failed_n"] = failed_n
        if ed3_planned_family_n() != estimable_n + failed_n:
            raise ValueError("ED4 multiplicity audit counts are internally inconsistent")
    return output


def _order_family(output: pd.DataFrame) -> pd.DataFrame:
    frame_order = {key: index for index, key in enumerate(declared_frame_keys())}
    estimator_order = {name: index for index, name in enumerate(ED4_ESTIMATOR_ORDER)}
    state_order = {name: index for index, name in enumerate(ED4_STATE_ORDER)}
    actual = list(output[["dataset", "clock"]].itertuples(index=False, name=None))
    return (
        output.assign(
            _f=[frame_order[key] for key in actual],
            _e=output.estimator.map(estimator_order),
            _s=output.score_state.map(state_order),
        )
        .sort_values(["_f", "_e", "_s"], kind="mergesort")
        .drop(columns=["_f", "_e", "_s"])
        .reset_index(drop=True)
        .loc[:, ED4_COLUMNS]
    )


def validate_hr_pvalue_sources(intervals: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Return the canonical two-estimator cell family with BH q values per estimator.

    Args:
        intervals: The raw ED7 fixed-state interval source table.
        diagnostics: The primary MF2 robust-summary source table.

    Returns:
        The validated long family, one row per declared frame, estimator and score state.

    Raises:
        ValueError: If either source violates its own contract, or if the two disagree
            about a frame's cohort.
    """
    standard = _project_standard(intervals)
    robust = _project_robust(diagnostics)
    _check_cross_source_agreement(standard, robust)
    return _order_family(_assign_bh_families(pd.concat([standard, robust], ignore_index=True)))


def validate_hr_pvalue_panel_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    """Check scientific status/value coherence on one projected atomic matrix."""
    if not isinstance(matrix, pd.DataFrame) or tuple(matrix.columns) != ED4_COLUMNS:
        raise ValueError("atomic HR matrix columns must match the exact schema")
    rows = matrix.copy(deep=True)
    table_fixed_states(
        rows,
        method_column="attack_method",
        message="atomic HR matrix has invalid fit or frame metadata",
    )
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    for row in rows.to_dict(orient="records"):
        estimator = str(row["estimator"])
        allowed = ED7_FIT_STATUSES if estimator == "standard" else ROBUST_FIT_STATUSES
        expected_unit = (
            "observed_score_sd" if estimator == "standard" else "fixed_uniform_sd_reference"
        )
        if (
            estimator not in ED4_ESTIMATOR_ORDER
            or row["fit_status"] not in allowed
            or row["hr_unit"] != expected_unit
            or row["modality"] != modalities[(row["dataset"], row["clock"])]
            or row["endpoint"] != endpoints[row["dataset"]]
        ):
            raise ValueError("atomic HR matrix has invalid fit or frame metadata")
    reportable = reportable_finite_estimate_mask(rows.fit_status)
    values = rows[["hr", "raw_p", "q_p"]].to_numpy(float)
    errors = rows.fit_error.fillna("").astype(str).str.strip()
    if (
        not np.isfinite(values[reportable]).all()
        or not np.isnan(values[~reportable]).all()
        or errors[reportable].ne("").any()
        or errors[~reportable].eq("").any()
        or not (rows.loc[reportable, "hr"] > 0).all()
        or not rows.loc[reportable, "raw_p"].between(0, 1).all()
        or not rows.loc[reportable, "q_p"].between(0, 1).all()
    ):
        raise ValueError("atomic HR matrix fit status and numeric values disagree")
    if (
        not rows.multiplicity_planned_n.eq(ed3_planned_family_n()).all()
        or not rows.multiplicity_estimable_n.add(rows.multiplicity_failed_n)
        .eq(ed3_planned_family_n())
        .all()
        or not rows.multiplicity_adjustment_policy.eq(ED4_ADJUSTMENT_POLICY).all()
    ):
        raise ValueError("atomic HR matrix multiplicity metadata is invalid")
    for _, family in rows.groupby("estimator", sort=False):
        if any(
            family[column].nunique(dropna=False) != 1
            for column in ("multiplicity_estimable_n", "multiplicity_failed_n")
        ):
            raise ValueError("atomic HR matrix multiplicity metadata varies within estimator")
    return rows.loc[:, ED4_COLUMNS]


def _pivot_matrix(frame: pd.DataFrame, values: str) -> pd.DataFrame:
    # from_product fixes the columns to the full grid of estimators by states, so a cell
    # the family never supplied would appear as an all-missing column instead of a
    # narrower matrix. The validated family is always the complete grid, so the pivot is
    # full and the reindex only guards that.
    columns = pd.MultiIndex.from_product(
        [ED4_ESTIMATOR_ORDER, ED4_STATE_ORDER], names=["estimator", "score_state"]
    )
    return (
        frame.pivot(index=_MATRIX_INDEX, columns=["estimator", "score_state"], values=values)
        .reindex(columns=columns)
        .reset_index()
    )


def hr_pvalue_matrix(intervals: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Pivot validated raw P values into estimator-by-state columns."""
    return _pivot_matrix(validate_hr_pvalue_sources(intervals, diagnostics), "raw_p")


def hr_value_matrix(intervals: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Pivot validated HR values into estimator-by-state columns."""
    return _pivot_matrix(validate_hr_pvalue_sources(intervals, diagnostics), "hr")


__all__ = [
    "ED4_ADJUSTMENT_POLICY",
    "ED4_COLUMNS",
    "ED4_ESTIMATOR_ORDER",
    "ED4_STATE_ORDER",
    "ED7_INTERVAL_COLUMNS",
    "ROBUST_COLUMNS",
    "ed3_planned_family_n",
    "hr_pvalue_matrix",
    "hr_value_matrix",
    "validate_hr_pvalue_panel_rows",
    "validate_hr_pvalue_sources",
]
