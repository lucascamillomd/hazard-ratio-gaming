"""Synthetic source builders and figure lifecycle helpers shared by figure tests."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.configuration import load_analysis
from hrgaming.figures.estimator_comparison import comparison_frame_keys
from hrgaming.figures.extended_data_figure_2.data import (
    CANDIDATE_GRID_COLUMNS,
    DOSE_DETAIL_COLUMNS,
    DOSE_SUMMARY_COLUMNS,
    EXPLORATORY_HR_ESTIMATOR,
)
from hrgaming.figures.extended_data_figure_6.source_builder import (
    AGE_RESIDUALIZATION_COLUMNS,
)
from hrgaming.figures.extended_data_figure_7.data import ED7_INTERVAL_COLUMNS
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
    ed8_planned_family_n,
)

_TEST_SWEEPS = load_analysis().sweeps
MONOTONE_VARIANTS = _TEST_SWEEPS.monotone_variants
LOG1P_DOSES = _TEST_SWEEPS.log1p_doses
AGE_BLEND_WEIGHTS = _TEST_SWEEPS.age_blend_weights
AGE_BLEND_DOSES = _TEST_SWEEPS.age_blend_doses

_DOSES = {
    "monotone": tuple(float(dose) for dose in LOG1P_DOSES),
    "age_blend": tuple(AGE_BLEND_DOSES),
}
_DOSE_LABELS = {
    "monotone": "log1p iterations",
    "age_blend": "age-blend weight w",
}

"""Cohort display order: DNAm, Transcriptomics, Proteomics, Blood chemistry, then declared."""


def dose_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build complete synthetic Extended Data Figure 2 dose sources."""
    modalities = declared_frame_modalities()
    detail_rows = []
    for dataset, clock in declared_frame_keys():
        for method, doses in _DOSES.items():
            for dose in doses:
                detail_rows.append(
                    {
                        "dataset": dataset,
                        "modality": modalities[(dataset, clock)],
                        "clock": clock,
                        "method": method,
                        "dose": dose,
                        "dose_label": _DOSE_LABELS[method],
                        "hr_estimator": EXPLORATORY_HR_ESTIMATOR,
                        "HR": 1 + dose,
                        "p": 0.1,
                        "C": 0.6,
                        "fit_status": "ok",
                        "fit_error": "",
                    }
                )
    detail = pd.DataFrame(detail_rows, columns=DOSE_DETAIL_COLUMNS)
    summary_rows = []
    for (modality, method, dose), group in detail.groupby(["modality", "method", "dose"]):
        summary_rows.append(
            {
                "modality": modality,
                "method": method,
                "dose": dose,
                "dose_label": _DOSE_LABELS[method],
                "hr_estimator": EXPLORATORY_HR_ESTIMATOR,
                "n_total": len(group),
                "n_estimable": len(group),
                "n_nonestimable": 0,
                "HR_q25": group.HR.quantile(0.25),
                "HR_median": group.HR.quantile(0.5),
                "HR_q75": group.HR.quantile(0.75),
                "C_q25": 0.6,
                "C_median": 0.6,
                "C_q75": 0.6,
            }
        )
    return detail, pd.DataFrame(summary_rows, columns=DOSE_SUMMARY_COLUMNS)


def candidate_grid() -> pd.DataFrame:
    """Build the complete synthetic Extended Data Figure 2 candidate grid."""
    candidates = {
        "monotone": MONOTONE_VARIANTS,
        "age_blend": tuple(f"w={weight}" for weight in AGE_BLEND_WEIGHTS),
    }
    rows = []
    for method, values in candidates.items():
        for candidate in values:
            rows.append(
                {
                    "dataset": "NHANES_III",
                    "modality": "bloodchem",
                    "clock": "phenoage",
                    "endpoint": "mortality",
                    "n": 100,
                    "n_events": 20,
                    "method": method,
                    "candidate": candidate,
                    "HR": 2.0,
                    "HR_status": "ok",
                    "CI_low": 1.0,
                    "CI_high": 3.0,
                    "p": 0.1,
                    "C": 0.6,
                    "fit_status": "ok",
                    "fit_error": "",
                    "grid_role": "exploratory_no_winner",
                    "hr_estimator": EXPLORATORY_HR_ESTIMATOR,
                }
            )
    return pd.DataFrame(rows, columns=CANDIDATE_GRID_COLUMNS)


def intervals() -> pd.DataFrame:
    """Build a complete synthetic Extended Data Figure 7 source."""
    states = (
        ("original", "original", "identity"),
        ("monotone", "monotone", "log1p_x50"),
        ("age_blend", "age_blend", "w=0.99"),
    )
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    rows = []
    for dataset, clock in declared_frame_keys():
        for index, (state, method, candidate) in enumerate(states):
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modalities[(dataset, clock)],
                    "clock": clock,
                    "endpoint": endpoints[dataset],
                    "n": 100,
                    "n_events": 20,
                    "score_state": state,
                    "method": method,
                    "candidate": candidate,
                    "HR": 1.0 + index,
                    "CI_low": 0.5 + index,
                    "CI_high": 1.5 + index,
                    "p": 0.1,
                    "fit_status": "ok",
                    "fit_error": "",
                }
            )
    return pd.DataFrame(rows, columns=ED7_INTERVAL_COLUMNS)


def ph_source() -> pd.DataFrame:
    """Build a complete synthetic Extended Data Figure 8 source."""
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    states = (
        ("original", "original", "identity"),
        ("monotone", "monotone", "log1p_x50"),
        ("age_blend", "age_blend", "w=0.99"),
    )
    rows = []
    for dataset, clock in declared_frame_keys():
        for state, method, candidate in states:
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modalities[(dataset, clock)],
                    "clock": clock,
                    "endpoint": endpoints[dataset],
                    "n": 100,
                    "n_events": 20,
                    "score_state": state,
                    "attack_method": method,
                    "candidate": candidate,
                    "ph_p": 0.1 + len(rows) / 1000,
                    "ph_status": "ok",
                    "ph_error": "",
                }
            )
    p_values = np.array([row["ph_p"] for row in rows])
    q_values = multipletests(p_values, method="fdr_bh")[1]
    for row, value in zip(rows, q_values, strict=True):
        row["q_p"] = value
        row["multiplicity_planned_n"] = ed8_planned_family_n()
        row["multiplicity_estimable_n"] = ed8_planned_family_n()
        row["multiplicity_failed_n"] = 0
        row["multiplicity_adjustment_policy"] = ED8_ADJUSTMENT_POLICY
    return pd.DataFrame(rows, columns=ED8_PH_COLUMNS)


def requantify_ph(frame: pd.DataFrame) -> None:
    """Recompute one full-family BH adjustment and its accounting after editing PH p values."""
    finite = frame.ph_p.notna()
    frame.loc[:, "q_p"] = np.nan
    adjusted = multipletests(frame.ph_p.fillna(1.0), method="fdr_bh")[1]
    frame.loc[finite, "q_p"] = adjusted[finite]
    frame.loc[:, "multiplicity_planned_n"] = ed8_planned_family_n()
    frame.loc[:, "multiplicity_estimable_n"] = int(finite.sum())
    frame.loc[:, "multiplicity_failed_n"] = int((~finite).sum())
    frame.loc[:, "multiplicity_adjustment_policy"] = ED8_ADJUSTMENT_POLICY


def age_residualization_source() -> pd.DataFrame:
    """Build a complete synthetic ED6 age-residualization source for the comparison frames.

    Residualized fits exist for the in-repository frames and for an external frame only
    when its delivery includes them (``comparison_frame_keys``).
    """
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    rows: list[dict[str, object]] = []
    states = (
        ("original", "original", "identity", 1.0, 1.0),
        ("monotone", "monotone", "log1p_x50", 2.0, 1.2),
        ("age_blend", "age_blend", "w=0.99", 3.0, 1.0),
    )
    for frame_index, (dataset, clock) in enumerate(comparison_frame_keys()):
        original_hr = 1.1 + frame_index / 100.0
        for state, method, candidate, pre_scale, residual_ratio in states:
            residualized_hr = original_hr * residual_ratio
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modalities[(dataset, clock)],
                    "clock": clock,
                    "endpoint": endpoints[dataset],
                    "n": 100,
                    "n_events": 20,
                    "score_state": state,
                    "attack_method": method,
                    "candidate": candidate,
                    "pre_hr": original_hr * pre_scale,
                    "pre_ci_low": original_hr * pre_scale * 0.9,
                    "pre_ci_high": original_hr * pre_scale * 1.1,
                    "pre_p": 0.1,
                    "pre_fit_status": "ok",
                    "pre_fit_error": "",
                    "residualized_hr": residualized_hr,
                    "residualized_ci_low": residualized_hr * 0.9,
                    "residualized_ci_high": residualized_hr * 1.1,
                    "residualized_p": 0.1,
                    "residualized_fit_status": "ok",
                    "residualized_fit_error": "",
                    "residualized_hr_ratio": residual_ratio,
                    "residual_sd": 1.0,
                    "residual_age_correlation": 0.0,
                }
            )
    return pd.DataFrame(rows, columns=AGE_RESIDUALIZATION_COLUMNS)


def martingale_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct complete diagnostics from the 61 published atomic CSVs."""
    from hrgaming.figures.atomic_data import atomic_role_columns, read_atomic_figure_payload
    from hrgaming.figures.common.registry import publication_part_registry
    from hrgaming.paths import FIGURE_DATA

    bins, smooths = [], []
    for key, spec in publication_part_registry().items():
        if spec.group != "extended_data_figure_9":
            continue
        roles = read_atomic_figure_payload(
            FIGURE_DATA / spec.sources[0], roles=atomic_role_columns(key)
        )
        bins.append(roles["bins"])
        smooths.append(roles["smooths"])
    return pd.concat(bins, ignore_index=True), pd.concat(smooths, ignore_index=True)


_MARTINGALE_BIN_ESTIMATES = (
    "bin_index",
    "n_bin",
    "z_mean",
    "z_min",
    "z_max",
    "residual_mean",
    "residual_se",
)
_MARTINGALE_SMOOTH_ESTIMATES = ("x_grid", "center", "low", "high")


def fail_martingale_rows(
    bins: pd.DataFrame, smooths: pd.DataFrame, bin_rows=slice(None), smooth_rows=slice(None)
) -> None:
    """Turn the selected rows into coherent failed-fit sentinels, in place."""
    bins.loc[bin_rows, "status"] = "fit_failed"
    smooths.loc[smooth_rows, "status"] = "fit_failed"
    bins.loc[bin_rows, "failure_reason"] = "cox_fit_or_residual_failure"
    smooths.loc[smooth_rows, "failure_reason"] = "cox_fit_or_residual_failure"
    for field in _MARTINGALE_BIN_ESTIMATES:
        bins[field] = bins[field].astype(float)
        bins.loc[bin_rows, field] = np.nan
    for field in _MARTINGALE_SMOOTH_ESTIMATES:
        smooths.loc[smooth_rows, field] = np.nan


def with_failed_first_martingale_frame(
    bins: pd.DataFrame, smooths: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return paired copies whose first declared frame is one coherent failed block."""
    bins, smooths = bins.copy(deep=True), smooths.copy(deep=True)
    dataset, clock = declared_frame_keys()[0]
    fail_martingale_rows(
        bins,
        smooths,
        bins.dataset.eq(dataset) & bins.clock.eq(clock),
        smooths.dataset.eq(dataset) & smooths.clock.eq(clock),
    )
    return bins, smooths
