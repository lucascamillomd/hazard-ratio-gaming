"""Primary validation table guards for coverage, units and inference coherence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from contracts import repository_inventory as inventory

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    repository_frame_keys,
    repository_frame_modalities,
)
from hrgaming.configuration import load_analysis
from hrgaming.sensitivity.robust_validation import (
    METHOD,
    ROBUST_VALIDATION_COLUMNS,
    UNIT,
    validate_table,
)

PYAGING = load_analysis().pyaging


def _table() -> pd.DataFrame:
    rows = []
    modalities = repository_frame_modalities()
    endpoints = declared_dataset_endpoints()
    states = (
        ("original", "original", "identity", 1.0),
        ("monotone", "monotone", "log1p_x50", 1.1),
        ("age_blend", "age_blend", "w=0.99", 1.2),
    )
    for index, (dataset, clock) in enumerate(repository_frame_keys()):
        baseline = 1.1 + index / 100
        for state, attack, candidate, ratio in states:
            hr = baseline * ratio
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modalities[(dataset, clock)],
                    "clock": clock,
                    "endpoint": endpoints[dataset],
                    "n": 100,
                    "n_events": 20,
                    "score_state": state,
                    "attack_method": attack,
                    "candidate": candidate,
                    "method": METHOD,
                    "hr_unit": UNIT,
                    "robust_hr": hr,
                    "robust_ci_low": hr * 0.8,
                    "robust_ci_high": hr * 1.2,
                    "robust_p": 0.1,
                    "robust_fit_status": "ok",
                    "robust_fit_error": "",
                    "fit_rung": "default",
                    "convergence": "converged",
                    "weak_identification": False,
                    "inference_status": "working_model_generated_covariate",
                    "covariance_estimator": "model_based",
                    "covariance_status": "working_model_generated_covariate",
                    "has_tied_event_times": False,
                    "provisional_sandwich_status": "not_reported_unvalidated_generated_covariate",
                    "robust_hr_ratio": ratio,
                    "age_basis_degree": 2,
                    "quantile_min": 0.025,
                    "quantile_max": 0.975,
                    "quantile_count": 39,
                    "quantile_crossing_row_fraction": 0.0,
                    "quantile_plateau_row_fraction": 0.1,
                    "quantile_lower_tail_fraction": 0.025,
                    "quantile_upper_tail_fraction": 0.025,
                    "percentile_sd": 0.25,
                    "robust_transform_sd": np.sqrt(12) * 0.25,
                    "score_tied_row_fraction": 0.0,
                    "score_residual_sd": 1.0,
                    "degenerate_score": False,
                }
            )
    return pd.DataFrame(rows, columns=pd.Index(ROBUST_VALIDATION_COLUMNS))


def test_primary_table_has_exact_frame_state_coverage() -> None:
    """Every declared frame has the three fixed score states."""
    assert len(validate_table(_table(), pyaging=PYAGING)) == len(repository_frame_keys()) * 3


@pytest.mark.parametrize("change", ["missing", "duplicate", "method", "unit", "ratio", "interval"])
def test_primary_table_rejects_corruptions(change: str) -> None:
    """Scope, identity, scale, ratio and interval corruptions fail validation."""
    table = _table()
    if change == "missing":
        table = table.iloc[1:].copy()
    elif change == "duplicate":
        table.loc[1, ["dataset", "clock", "score_state"]] = table.loc[
            0, ["dataset", "clock", "score_state"]
        ].to_numpy()
    elif change == "method":
        table.loc[0, "method"] = "legacy_block"
    elif change == "unit":
        table.loc[0, "hr_unit"] = "per_observed_sd"
    elif change == "ratio":
        table.loc[1, "robust_hr_ratio"] *= 1.2
    else:
        table.loc[0, "robust_ci_low"] = table.loc[0, "robust_ci_high"] + 1
    with pytest.raises(ValueError):
        validate_table(table, pyaging=PYAGING)


def test_failed_fit_carries_no_inference_or_ratio() -> None:
    """A degenerate fit has unavailable inference and no HR ratio."""
    table = _table()
    row = table["score_state"].eq("age_blend")
    columns = ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p", "robust_hr_ratio"]
    table.loc[row, columns] = np.nan
    table.loc[row, "robust_fit_status"] = "no_within_age_variation"
    table.loc[row, "robust_fit_error"] = "no within-age variation"
    table.loc[row, "degenerate_score"] = True
    table.loc[row, ["percentile_sd", "robust_transform_sd"]] = 0
    assert len(validate_table(table, pyaging=PYAGING)) == len(repository_frame_keys()) * 3
    table.loc[row, "robust_hr_ratio"] = 1.0
    with pytest.raises(ValueError):
        validate_table(table, pyaging=PYAGING)


def test_warned_finite_fit_retains_estimate_and_discloses_nonconvergence() -> None:
    """A finite Cox warning stays visible as weak identification."""
    table = _table()
    table.loc[0, "robust_fit_status"] = "weakly_identified"
    table.loc[0, "convergence"] = "not_converged"
    table.loc[0, "weak_identification"] = True
    assert validate_table(table, pyaging=PYAGING).loc[0, "robust_fit_status"] == "weakly_identified"
    table.loc[0, "convergence"] = "converged"
    with pytest.raises(ValueError, match="non-convergence"):
        validate_table(table, pyaging=PYAGING)


def test_quantile_grid_metadata_follows_the_effective_config() -> None:
    """An alternate valid grid passes only when its owning config is supplied."""
    config = replace(
        load_analysis().robust_hr,
        quantile_min=0.05,
        quantile_max=0.95,
        quantile_count=19,
    )
    table = _table()
    table.loc[:, "quantile_min"] = config.quantile_min
    table.loc[:, "quantile_max"] = config.quantile_max
    table.loc[:, "quantile_count"] = config.quantile_count
    assert len(validate_table(table, pyaging=PYAGING, config=config)) == (
        inventory.EXPECTED_FRAME_COUNT * 3
    )
    with pytest.raises(ValueError, match="quantile"):
        validate_table(table, pyaging=PYAGING)
    table.loc[0, "quantile_count"] = 17
    with pytest.raises(ValueError, match="quantile"):
        validate_table(table, pyaging=PYAGING, config=config)
