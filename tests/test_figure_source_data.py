"""Contract tests for fixed-state manuscript source generation."""

# ruff: noqa: D103

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results
from lifelines.exceptions import ConvergenceWarning

import hrgaming.figure_source_data as FIGURE_SOURCE_DATA
from hrgaming.analysis_frames import (
    AnalysisFrame,
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import (
    AGE_BLEND_ESTIMATOR,
    age_blend_hr,
)
from hrgaming.core.hr_metrics import standardized_hr
from hrgaming.figures.common.source_data import (
    build_dose_summary as _build_dose_summary,
)
from hrgaming.figures.common.source_data import (
    build_effect_points as _build_effect_points,
)
from hrgaming.figures.common.source_data import (
    build_interval_source as _build_interval_source,
)
from hrgaming.figures.common.source_data import (
    build_robust_summary,
)
from hrgaming.paths import ROOT

_TEST_SWEEPS = load_analysis().sweeps
LOG1P_DOSES = _TEST_SWEEPS.log1p_doses
AGE_BLEND_DOSES = _TEST_SWEEPS.age_blend_doses

_ANALYSIS = load_analysis()


def build_dose_summary(gaming_sweeps):
    """Build dose tables with the canonical typed quartile configuration."""
    return _build_dose_summary(gaming_sweeps, _ANALYSIS.quartiles, _ANALYSIS.sweeps)


def build_effect_points(all_gaming_results):
    """Build effect points against the canonical typed fixed-attack configuration."""
    return _build_effect_points(all_gaming_results, _ANALYSIS.fixed_attacks)


def build_interval_source(forest_hr_ci):
    """Build the interval source against the canonical typed fixed-attack configuration."""
    return _build_interval_source(forest_hr_ci, _ANALYSIS.fixed_attacks)


SOURCE_FILENAMES = FIGURE_SOURCE_DATA.SOURCE_FILENAMES


PROHIBITED_COLUMNS = {
    "selected",
    "attacked_selected",
    "monotone_selected",
    "collinearity_selected",
    "selected_dose_count",
    "selected_dose_fraction",
    "offscale",
    "n_offscale",
}


def _gaming_results() -> pd.DataFrame:
    rows = []
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    for dataset, clock in declared_frame_keys():
        common = {
            "dataset": dataset,
            "modality": modalities[(dataset, clock)],
            "clock": clock,
            "primary_endpoint": endpoints[dataset],
            "n": 100,
            "n_events": 20,
            "original_HR": 2.0,
            "original_p": 0.01,
            "original_C": 0.60,
        }
        rows.extend(
            [
                {
                    **common,
                    "method": "monotone",
                    "attacked_variant": "log1p_x50",
                    "attacked_HR": 8.0,
                    "attacked_CI_low": 4.0,
                    "attacked_CI_high": 16.0,
                    "attacked_p": 0.001,
                    "attacked_C": 0.60,
                    "fit_status": "ok",
                    "fit_error": "",
                },
                {
                    **common,
                    "method": "age_blend",
                    "attacked_variant": "w=0.99",
                    "attacked_HR": 3.0,
                    "attacked_CI_low": 1.5,
                    "attacked_CI_high": 6.0,
                    "attacked_p": 0.02,
                    "attacked_C": 0.55,
                    "fit_status": "ok",
                    "fit_error": "",
                },
            ]
        )
    return pd.DataFrame(rows)


@pytest.fixture
def gaming_results() -> pd.DataFrame:
    return _gaming_results()


def test_effect_points_use_exact_fixed_candidates_without_selection(gaming_results):
    result = build_effect_points(gaming_results)

    first = result.loc[
        result["dataset"].eq(declared_frame_keys()[0][0])
        & result["clock"].eq(declared_frame_keys()[0][1])
    ]
    assert tuple(first["candidate"]) == ("log1p_x50", "w=0.99")
    assert PROHIBITED_COLUMNS.isdisjoint(result.columns)
    np.testing.assert_allclose(first["log10_hr_ratio"], np.log10([4.0, 1.5]))
    assert "hr_ratio" not in result.columns
    np.testing.assert_allclose(first["delta_c"], [0.0, -0.05])
    assert set(result["fit_status"]) == {"ok"}


def test_effect_points_keep_failed_attack_missing_without_baseline_substitution(gaming_results):
    failed = gaming_results.copy()
    row = failed["method"].eq("monotone")
    failed.loc[
        row, ["attacked_HR", "attacked_CI_low", "attacked_CI_high", "attacked_p", "attacked_C"]
    ] = np.nan
    failed.loc[row, "fit_status"] = "fit_failed"
    failed.loc[row, "fit_error"] = "singular fixed attack"

    result = build_effect_points(failed)
    attack = result.loc[result["method"].eq("monotone")].iloc[0]

    assert np.isnan(attack["attacked_HR"])
    assert np.isnan(attack["log10_hr_ratio"])
    assert attack["fit_status"] == "fit_failed"
    assert attack["fit_error"] == "singular fixed attack"


def test_effect_points_log_fold_remains_finite_when_raw_ratio_overflows(gaming_results):
    """Compute log fold by log subtraction without forming an unrepresentable ratio."""
    gaming_results.loc[0, "original_HR"] = 1e-300
    gaming_results.loc[0, ["attacked_HR", "attacked_CI_low", "attacked_CI_high"]] = [
        1e100,
        1e99,
        1e101,
    ]

    result = build_effect_points(gaming_results)
    row = result.loc[result["method"].eq("monotone")].iloc[0]

    assert row["log10_hr_ratio"] == pytest.approx(400.0)
    assert np.isfinite(row["log10_hr_ratio"])


def _sweeps() -> pd.DataFrame:
    rows = []
    modalities = declared_frame_modalities()
    for method, doses, label in (
        ("log1p", LOG1P_DOSES, "log1p iterations"),
        ("age_blend", AGE_BLEND_DOSES, "age-blend weight w"),
    ):
        for dose in doses:
            for frame_index, (dataset, clock) in enumerate(declared_frame_keys()):
                rows.append(
                    {
                        "dataset": dataset,
                        "modality": modalities[(dataset, clock)],
                        "clock": clock,
                        "method": method,
                        "dose": float(dose),
                        "dose_label": label,
                        "hr_estimator": "cox_newton_raphson",
                        "HR": 1e100
                        if method == "log1p" and dose == 1 and frame_index == 0
                        else 2.0,
                        "p": 0.01,
                        "C": 0.60,
                    }
                )
    target = (
        pd.DataFrame(rows)["method"].eq("log1p")
        & pd.DataFrame(rows)["dose"].eq(1.0)
        & pd.DataFrame(rows)["dataset"].eq(declared_frame_keys()[2][0])
        & pd.DataFrame(rows)["clock"].eq(declared_frame_keys()[2][1])
    )
    frame = pd.DataFrame(rows)
    frame.loc[target, ["HR", "p", "C"]] = [np.inf, np.nan, np.nan]
    return frame


def test_dose_detail_retains_finite_values_and_marks_nonestimable_rows():
    detail, summary = build_dose_summary(_sweeps())

    assert len(detail) == len(declared_frame_keys()) * (len(LOG1P_DOSES) + len(AGE_BLEND_DOSES))
    assert detail.loc[detail["HR"].eq(1e100), "HR"].item() == 1e100
    failed = detail.loc[detail["fit_status"].eq("nonfinite_estimate")].iloc[0]
    assert np.isnan(failed["HR"])
    assert failed["fit_status"] == "nonfinite_estimate"
    assert failed["fit_error"] == "nonfinite_sweep_estimate"
    assert PROHIBITED_COLUMNS.isdisjoint(detail.columns)
    assert PROHIBITED_COLUMNS.isdisjoint(summary.columns)

    row = summary.loc[
        summary["method"].eq("monotone")
        & summary["dose"].eq(1)
        & summary["modality"].eq(failed["modality"])
    ].iloc[0]
    expected_total = sum(
        modality == row["modality"] for modality in declared_frame_modalities().values()
    )
    assert row["n_total"] == expected_total
    assert row["n_estimable"] == expected_total - 1
    assert row["n_nonestimable"] == 1


def _forest_rows() -> pd.DataFrame:
    records = []
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    for dataset, clock in declared_frame_keys():
        for state, method, candidate, hr in (
            ("original", "original", "identity", 2.0),
            ("monotone", "monotone", "log1p_x50", 8.0),
            ("age_blend", "age_blend", "w=0.99", 10.0),
        ):
            records.append(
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
                    "hr": hr,
                    "ci_low": hr / 2,
                    "ci_high": hr * 2,
                    "p": 0.01,
                    "fit_status": "ok",
                    "fit_error": "",
                }
            )
    return pd.DataFrame(records)


@pytest.fixture
def forest_rows() -> pd.DataFrame:
    return _forest_rows()


def test_interval_source_preserves_exact_long_fixed_states(forest_rows):
    result = build_interval_source(forest_rows)

    first = result.loc[
        result["dataset"].eq(declared_frame_keys()[0][0])
        & result["clock"].eq(declared_frame_keys()[0][1])
    ]
    assert tuple(first["score_state"]) == ("original", "monotone", "age_blend")
    assert tuple(first["candidate"]) == ("identity", "log1p_x50", "w=0.99")
    assert PROHIBITED_COLUMNS.isdisjoint(result.columns)
    np.testing.assert_allclose(first["HR"], [2.0, 8.0, 10.0])


def test_interval_source_preserves_finite_weak_fit_status_and_values(forest_rows):
    weak = forest_rows.copy()
    target = weak["score_state"].eq("monotone")
    weak.loc[target, "fit_status"] = "weakly_identified"

    intervals = build_interval_source(weak)

    selected = intervals.loc[intervals.score_state.eq("monotone")]
    assert selected.fit_status.eq("weakly_identified").all()
    assert selected.fit_error.eq("").all()
    np.testing.assert_array_equal(selected.HR, weak.loc[target, "hr"])
    np.testing.assert_array_equal(selected.CI_low, weak.loc[target, "ci_low"])
    np.testing.assert_array_equal(selected.CI_high, weak.loc[target, "ci_high"])
    np.testing.assert_array_equal(selected.p, weak.loc[target, "p"])


def _robust_fixture() -> pd.DataFrame:
    """Build exactly one primary estimator result per frame and fixed state."""
    rows = []
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    states = (
        ("original", "original", "identity", 1.0),
        ("monotone", "monotone", "log1p_x50", 1.1),
        ("age_blend", "age_blend", "w=0.99", 1.2),
    )
    for index, (dataset, clock) in enumerate(declared_frame_keys()):
        baseline = 2.0 + index / 100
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
                    "method": "conditional_percentile_quadratic_age",
                    "hr_unit": "fixed_uniform_sd_reference",
                    "robust_hr": hr,
                    "robust_ci_low": hr * 0.8,
                    "robust_ci_high": hr * 1.2,
                    "robust_p": 0.01,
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
    return pd.DataFrame(rows)


def test_robust_summary_uses_exact_states_and_no_selection():
    result = build_robust_summary(_robust_fixture())

    first = result.loc[
        result["dataset"].eq(declared_frame_keys()[0][0])
        & result["clock"].eq(declared_frame_keys()[0][1])
    ]
    assert tuple(first["score_state"]) == ("original", "monotone", "age_blend")
    assert tuple(first["candidate"]) == ("identity", "log1p_x50", "w=0.99")
    assert PROHIBITED_COLUMNS.isdisjoint(result.columns)
    assert "robust_fit_error" in result.columns


def test_robust_summary_accepts_no_within_age_variation_as_missing_estimate():
    robust = _robust_fixture()
    row = robust["score_state"].eq("age_blend")
    robust.loc[
        row,
        ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p", "robust_hr_ratio"],
    ] = np.nan
    robust.loc[row, "robust_fit_status"] = "no_within_age_variation"
    robust.loc[row, "robust_fit_error"] = "robust transform has no within-age variation"
    robust.loc[row, "degenerate_score"] = True
    robust.loc[row, ["percentile_sd", "robust_transform_sd"]] = 0

    result = build_robust_summary(robust)

    failed = result.loc[result["score_state"].eq("age_blend")].iloc[0]
    assert failed["robust_fit_status"] == "no_within_age_variation"
    assert failed[["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p"]].isna().all()


@pytest.fixture(scope="module")
def worked_frame() -> AnalysisFrame:
    rng = np.random.default_rng(810)
    n = 120
    score = rng.normal(size=n)
    age = rng.uniform(40.0, 82.0, size=n)
    event = (rng.random(n) < 0.78).astype(float)
    rate = np.exp(0.65 * score + 0.025 * (age - 60.0)) / 12.0
    time = rng.exponential(1.0 / rate) + 0.05
    return AnalysisFrame(
        dataset="SYNTHETIC",
        modality="test",
        clock="clock_a",
        endpoint="OS",
        score=score,
        time=time,
        event=event,
        age=age,
        subject_id=np.asarray([f"subject_{index}" for index in range(n)]),
        orientation=1.0,
        n=n,
        n_events=int(event.sum()),
    )


def test_worked_example_uses_fixed_states_and_exploratory_grid(worked_frame):
    worked, grid = FIGURE_SOURCE_DATA.build_worked_example(worked_frame, _ANALYSIS)

    assert tuple(worked["score_state"].drop_duplicates()) == (
        "age_blend",
        "monotone",
        "original",
    )
    assert set(worked.groupby("score_state")["candidate"].first()) == {
        "identity",
        "log1p_x50",
        "w=0.99",
    }
    assert PROHIBITED_COLUMNS.isdisjoint(worked.columns)
    assert PROHIBITED_COLUMNS.isdisjoint(grid.columns)
    assert len(grid) == 25
    assert grid["grid_role"].eq("exploratory_no_winner").all()


def test_candidate_grid_declares_the_estimator_that_actually_produced_it(worked_frame):
    """The disclosure names the estimator the grid ran, not a constant chosen here."""
    _, grid = FIGURE_SOURCE_DATA.build_worked_example(worked_frame, _ANALYSIS)
    running = standardized_hr(
        worked_frame.score,
        worked_frame.time,
        worked_frame.event,
        age=worked_frame.age,
        cox_fit=_ANALYSIS.cox_fit,
    )["hr_estimator"]
    analytic = age_blend_hr(
        worked_frame.score,
        worked_frame.age,
        worked_frame.time,
        worked_frame.event,
        0.99,
        cox_fit=_ANALYSIS.cox_fit,
    )["hr_estimator"]

    assert set(grid["hr_estimator"]) == {running}
    # The exploratory grid is deliberately the numerical solve; the primary tables report
    # the analytic reparameterization of the same estimand. The two labels must stay
    # distinguishable, which is the entire reason the column exists.
    assert analytic == AGE_BLEND_ESTIMATOR
    assert running != analytic


def test_candidate_grid_contains_failures_without_winner_or_warning_leak(monkeypatch, worked_frame):
    original = FIGURE_SOURCE_DATA.method_age_blend

    def failed_candidate(*args, **kwargs):
        grid = original(*args, **kwargs)
        assert grid is not None
        grid = grid.copy()
        failed = grid["w"].eq(0.999)
        grid.loc[failed, ["HR", "CI_low", "CI_high", "p"]] = np.nan
        return grid

    monkeypatch.setattr(FIGURE_SOURCE_DATA, "method_age_blend", failed_candidate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, grid = FIGURE_SOURCE_DATA.build_worked_example(worked_frame, _ANALYSIS)

    failed = grid.query("method == 'age_blend' and candidate == 'w=0.999'").iloc[0]
    assert np.isnan(failed["HR"])
    assert failed["fit_status"] == "nonfinite_estimate"
    assert failed["fit_error"] == "nonfinite_candidate_estimate"
    assert not any(issubclass(item.category, ConvergenceWarning) for item in caught)


@requires_committed_results
def test_current_worked_audit_uses_the_prespecified_fixed_attack_values(worked_frame):
    frame = AnalysisFrame(
        dataset="NHANES_III",
        modality="bloodchem",
        clock="phenoage",
        endpoint="mortality",
        score=worked_frame.score,
        time=worked_frame.time,
        event=worked_frame.event,
        age=worked_frame.age,
        subject_id=worked_frame.subject_id,
        orientation=1.0,
        n=17_014,
        n_events=7_551,
    )
    # Read the atomic candidate-grid payload rather than restating the audited
    # constants here. A local copy would be a second place for them to live and could
    # drift from the producer. The check is still not circular, because the guard's
    # expected values are independent constants in calculate_figure_source_data.py, so
    # this asserts that the payload written to results/ satisfies them.
    grid = pd.read_csv(
        ROOT
        / "results/figure_data/extended_data_figure_1/edf1_nhanes_monotone_candidate_search.csv"
    )
    grid = grid.loc[grid.dataset.eq("NHANES_III") & grid.clock.eq("phenoage")]
    audited = grid.loc[
        (grid.method.eq("monotone") & grid.candidate.isin(("identity", "log1p_x50")))
        | (grid.method.eq("age_blend") & grid.candidate.eq("w=0.99"))
    ]
    assert len(audited) == 3, "the worked example needs the original and both fixed attack rows"

    FIGURE_SOURCE_DATA.audit_current_worked_example(frame, grid, _ANALYSIS.fixed_attacks)


def test_source_writer_canonicalizes_rows(tmp_path):
    tables = {
        name: pd.DataFrame({column: [2, 1] for column in FIGURE_SOURCE_DATA._SOURCE_COLUMNS[name]})
        for name in SOURCE_FILENAMES
    }
    first = FIGURE_SOURCE_DATA.write_source_tables(
        tables, analysis=_ANALYSIS, source_data_dir=tmp_path / "first"
    )
    second = FIGURE_SOURCE_DATA.write_source_tables(
        {name: frame.iloc[::-1] for name, frame in tables.items()},
        analysis=_ANALYSIS,
        source_data_dir=tmp_path / "second",
    )
    assert all(first[name].read_bytes() == second[name].read_bytes() for name in SOURCE_FILENAMES)


def test_figure_contract_states_the_known_hr_comparator_frame_counts():
    """The ED Fig. 8 evidence line counts the comparable real frames the source holds."""
    import pandas as pd

    from hrgaming.paths import FIGURE_DATA, ROOT

    source = FIGURE_DATA / "extended_data_figure_5/edf5_known_hr_size_monotone_ratio.csv"
    if not source.is_file():
        pytest.skip("ED Fig. 8 source data are not built in this checkout")
    counts = (
        pd.read_csv(source).drop_duplicates("n").set_index("n")["real_kurtosis_frames"].to_dict()
    )
    words = {8: "eight", 12: "twelve"}
    contract = (ROOT / "docs/FIGURE_CONTRACT.md").read_text(encoding="utf-8")
    assert f"n = 1,000 has {words[int(counts[1000])]} comparable frames" in contract
    assert f"n = 3,000 {words[int(counts[3000])]} (" in contract
