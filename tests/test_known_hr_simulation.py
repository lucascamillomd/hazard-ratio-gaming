"""Known-HR simulation replicates, summaries and the parallel runner."""

from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hrgaming.configuration import AnalysisConfig, load_analysis
from hrgaming.core.gaming_methods import age_blend_score
from hrgaming.sensitivity import known_hr_simulation as simulation
from hrgaming.sensitivity.known_hr_dgp import SimulationCell, compute_truth, simulate_cohort
from hrgaming.sensitivity.known_hr_simulation import (
    REPLICATE_COLUMNS,
    SUMMARY_COLUMNS,
    TRUTH_COLUMNS,
    estimate_replicate,
    run_simulation,
    summarize,
)

ANALYSIS = load_analysis()
SMALL = replace(ANALYSIS.known_hr_simulation, truth_cohort_n=5000)
STATES = ("original", "monotone", "age_blend")
ESTIMATORS = ("standard", "robust")


def _cohort(n, true_hr, replicate=0):
    cell = SimulationCell(f"base-n{n}-hr{true_hr:.2f}", "base", n, true_hr, ("test",))
    truth = compute_truth(
        "base", true_hr, config=SMALL, robust_config=ANALYSIS.robust_hr, cox_fit=ANALYSIS.cox_fit
    )
    return cell, truth, simulate_cohort(cell, replicate, truth, config=SMALL)


def _row(rows, state, estimator):
    return next(r for r in rows if (r["score_state"], r["estimator"]) == (state, estimator))


def _truth_frame(cell_id="base-n300-hr1.50", true_hr=1.5):
    return pd.DataFrame(
        [
            {
                "cell_id": cell_id,
                "family": "base",
                "n": 300,
                "true_hr": true_hr,
                "sweeps": "effect;size",
                "standard_hr": true_hr,
                "standard_se_log": 0.01,
                "robust_hr": 1.4,
                "robust_se_log": 0.02,
            }
        ]
    )


def _replicate_rows(cell_id, specs):
    """Build replicate rows from (replicate, state, estimator, beta, ci, p, status) specs."""
    rows = [
        {
            "cell_id": cell_id,
            "family": "base",
            "n": 300,
            "true_hr": 1.5,
            "replicate": replicate,
            "score_state": state,
            "estimator": estimator,
            "hr": np.exp(beta),
            "beta": beta,
            "se": 0.1,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p": p,
            "n_events": 100,
            "fit_status": status,
            "error": "",
            "score_kurtosis": 0.5 + replicate,
            "max_abs_standardized_score": 3.0 + replicate,
        }
        for replicate, state, estimator, beta, ci, p, status in specs
    ]
    return pd.DataFrame(rows, columns=pd.Index(REPLICATE_COLUMNS))


def _group(summary, state, estimator):
    selected = summary[(summary["score_state"] == state) & (summary["estimator"] == estimator)]
    assert len(selected) == 1
    return selected.iloc[0]


def test_replicate_rows_shape_and_states():
    """One replicate gives six rows with the declared columns in state-estimator order."""
    cell, _, cohort = _cohort(300, 1.5)
    rows = estimate_replicate(cell, 0, cohort, analysis=ANALYSIS)
    assert len(rows) == 6
    assert REPLICATE_COLUMNS == (
        *("cell_id", "family", "n", "true_hr", "replicate", "score_state", "estimator"),
        *("hr", "beta", "se", "ci_low", "ci_high", "p", "n_events", "fit_status", "error"),
        *("score_kurtosis", "max_abs_standardized_score"),
    )
    assert all(list(row) == list(REPLICATE_COLUMNS) for row in rows)
    assert [(r["score_state"], r["estimator"]) for r in rows] == [
        (state, estimator) for state in STATES for estimator in ESTIMATORS
    ]
    assert all(r["cell_id"] == cell.cell_id and r["replicate"] == 0 for r in rows)
    monotone = _row(rows, "monotone", "standard")
    assert monotone["score_kurtosis"] > _row(rows, "original", "standard")["score_kurtosis"]


def test_robust_solver_error_is_recorded(monkeypatch):
    """A raised robust solver error becomes a solver_error row; the standard rows are kept."""
    cell, _, cohort = _cohort(300, 1.5)
    baseline = estimate_replicate(cell, 0, cohort, analysis=ANALYSIS)

    def _fail(*args, **kwargs):
        raise RuntimeError("lp")

    monkeypatch.setattr(simulation, "robust_hr", _fail)
    rows = estimate_replicate(cell, 0, cohort, analysis=ANALYSIS)
    for state in STATES:
        robust = _row(rows, state, "robust")
        assert robust["fit_status"] == "solver_error"
        assert robust["error"] == "lp"
        assert np.isnan([robust[k] for k in ("hr", "beta", "se", "ci_low", "ci_high", "p")]).all()
        assert _row(rows, state, "standard") == _row(baseline, state, "standard")


def test_age_blend_identities():
    """The robust age-blend HR equals the original; the standard ratio is the factor 1/a."""
    cell, _, cohort = _cohort(1000, 2.0)
    rows = estimate_replicate(cell, 0, cohort, analysis=ANALYSIS)
    robust_original = _row(rows, "original", "robust")["beta"]
    robust_blend = _row(rows, "age_blend", "robust")["beta"]
    assert abs(robust_blend - robust_original) < 1e-8

    def standardize(values):
        return (values - values.mean()) / values.std(ddof=0)

    blend = age_blend_score(cohort.score, cohort.age, ANALYSIS.fixed_attacks.age_blend_weight)
    design = np.column_stack([standardize(cohort.score), standardize(cohort.age), np.ones(cell.n)])
    coefficient = np.linalg.lstsq(design, standardize(blend), rcond=None)[0][0]
    ratio = _row(rows, "age_blend", "standard")["beta"] / _row(rows, "original", "standard")["beta"]
    assert abs(ratio - 1.0 / coefficient) < 1e-10


def test_huge_age_blend_hr_is_finite_in_logs():
    """Summaries take logs from beta, so an overflowing age-blend HR stays finite."""
    cell, truth, cohort = _cohort(300, 3.0)
    rows = pd.DataFrame(
        estimate_replicate(cell, 0, cohort, analysis=ANALYSIS), columns=pd.Index(REPLICATE_COLUMNS)
    )
    blend = (rows["score_state"] == "age_blend") & (rows["estimator"] == "standard")
    rows.loc[blend, ["hr", "ci_high"]] = np.inf
    truths = _truth_frame(cell.cell_id, 3.0).assign(
        standard_hr=truth.standard_hr, robust_hr=truth.robust_hr
    )
    summary = summarize(rows, truths, rejection_alpha=0.05)
    blend_row = _group(summary, "age_blend", "standard")
    expected = (
        rows.loc[blend, "beta"].iloc[0]
        - rows.loc[
            (rows["score_state"] == "original") & (rows["estimator"] == "standard"), "beta"
        ].iloc[0]
    )
    assert blend_row["n_paired"] == 1
    assert np.isfinite(blend_row["median_paired_log_ratio"])
    assert blend_row["median_paired_log_ratio"] == pytest.approx(expected, rel=1e-12)
    assert np.isfinite(_group(summary, "original", "standard")["median_log_bias"])


def test_summary_arithmetic():
    """Hand-built replicates give the expected counts, biases, rates and exact intervals."""
    cell_id = "base-n300-hr1.50"
    log_truth = np.log(1.5)
    specs = [
        (0, "original", "standard", log_truth + 0.1, (1.2, 1.8), 0.01, "ok"),
        (1, "original", "standard", log_truth - 0.2, (1.6, 2.0), 0.20, "weakly_identified"),
        (2, "original", "standard", log_truth + 0.3, (1.0, 1.5), 0.03, "ok"),
        (3, "original", "standard", np.nan, (np.nan, np.nan), np.nan, "nonestimable"),
        (0, "monotone", "standard", log_truth + 0.5, (1.0, 9.0), 0.01, "ok"),
        (1, "monotone", "standard", -0.4, (0.1, 1.0), 0.04, "ok"),
        (2, "monotone", "standard", np.nan, (np.nan, np.nan), np.nan, "fit_failed"),
        (3, "monotone", "standard", 0.7, (1.1, 3.0), 0.02, "ok"),
    ]
    summary = summarize(_replicate_rows(cell_id, specs), _truth_frame(), rejection_alpha=0.05)
    assert list(summary.columns) == list(SUMMARY_COLUMNS)
    original = _group(summary, "original", "standard")
    assert original["sweeps"] == "effect;size"
    assert (original["n_replicates"], original["n_estimable"]) == (4, 3)
    assert (original["n_weakly_identified"], original["n_nonestimable"]) == (1, 1)
    assert (original["n_fit_failed"], original["n_solver_error"]) == (0, 0)
    assert original["truth_hr"] == 1.5 and original["truth_se_log"] == 0.01
    biases = np.array([0.1, -0.2, 0.3])
    assert original["median_log_bias"] == pytest.approx(0.1)
    assert original["mean_log_bias"] == pytest.approx(biases.mean())
    assert original["mean_log_bias_mc_se"] == pytest.approx(
        np.sqrt(biases.var(ddof=1) / 3 + 0.01**2)
    )
    assert original["empirical_sd_log"] == pytest.approx(biases.std(ddof=1))
    assert original["rmse_log"] == pytest.approx(np.sqrt(np.mean(biases**2)))
    interval = stats.binomtest(2, 3).proportion_ci(method="exact")
    assert original["coverage"] == pytest.approx(2 / 3)
    assert original["coverage_ci_low"] == pytest.approx(interval.low)
    assert original["coverage_ci_high"] == pytest.approx(interval.high)
    assert original["rejection_rate"] == pytest.approx(2 / 3)
    assert original["rejection_ci_low"] == pytest.approx(interval.low)
    assert original["rejection_ci_high"] == pytest.approx(interval.high)
    assert original["median_hr"] == pytest.approx(np.exp(log_truth + 0.1))
    assert original["median_score_kurtosis"] == pytest.approx(1.5)
    assert original["n_paired"] == 0
    assert np.isnan(original["median_paired_log_ratio"])
    assert np.isnan(original["sign_flip_rate"])

    monotone = _group(summary, "monotone", "standard")
    assert (monotone["n_estimable"], monotone["n_fit_failed"]) == (3, 1)
    # Pairs exist where both states are estimable: replicates 0 and 1.
    ratios = np.array([0.5 - 0.1, -0.4 - (log_truth - 0.2)])
    assert monotone["n_paired"] == 2
    assert monotone["median_paired_log_ratio"] == pytest.approx(np.median(ratios))
    assert monotone["sign_flip_rate"] == pytest.approx(0.5)
    assert monotone["rejection_rate"] == pytest.approx(1.0)
    assert np.isnan(monotone["median_log_bias"]) and np.isnan(monotone["coverage"])
    robust = _group(summary, "original", "robust")
    assert robust["n_replicates"] == 0 and robust["truth_hr"] == 1.4


def test_small_cohort_nonestimable_counted():
    """Non-estimable rows are counted and excluded from every metric."""
    cell_id = "base-n300-hr1.50"
    log_truth = np.log(1.5)
    estimable = [
        (0, "original", "robust", log_truth + 0.1, (1.0, 2.0), 0.01, "ok"),
        (1, "original", "robust", log_truth - 0.1, (1.0, 2.0), 0.01, "ok"),
    ]
    failed = [
        (2, "original", "robust", 50.0, (0.5, 4.0), 0.9, "nonestimable"),
        (3, "original", "robust", -50.0, (0.5, 4.0), 0.9, "solver_error"),
    ]
    truths = _truth_frame().assign(robust_hr=1.5)
    clean = summarize(_replicate_rows(cell_id, estimable), truths, rejection_alpha=0.05)
    mixed = summarize(_replicate_rows(cell_id, estimable + failed), truths, rejection_alpha=0.05)
    clean_row = _group(clean, "original", "robust")
    mixed_row = _group(mixed, "original", "robust")
    assert (mixed_row["n_replicates"], mixed_row["n_estimable"]) == (4, 2)
    assert (mixed_row["n_nonestimable"], mixed_row["n_solver_error"]) == (1, 1)
    count_columns = {"n_replicates", "n_nonestimable", "n_solver_error"}
    metrics = [c for c in SUMMARY_COLUMNS if c not in count_columns]
    pd.testing.assert_series_equal(
        clean_row[metrics], mixed_row[metrics], check_names=False, check_dtype=False
    )


def test_results_independent_of_workers(monkeypatch):
    """One and two workers give identical tables, across replicate-chunk boundaries."""
    monkeypatch.setattr(simulation, "CHUNK_SIZE", 2)
    simulation_config = replace(
        ANALYSIS.known_hr_simulation,
        replicates=3,
        truth_cohort_n=5000,
        effect_sweep_true_hrs=(1.5,),
        size_sweep_ns=(100, 300),
    )
    sections = {field.name: getattr(ANALYSIS, field.name) for field in fields(AnalysisConfig)}
    sections["known_hr_simulation"] = simulation_config
    tiny = AnalysisConfig(**sections)
    serial = run_simulation(tiny, workers=1)
    parallel = run_simulation(tiny, workers=2)
    assert list(serial.truth.columns) == list(TRUTH_COLUMNS)
    assert list(serial.replicates.columns) == list(REPLICATE_COLUMNS)
    assert list(serial.summary.columns) == list(SUMMARY_COLUMNS)
    assert len(serial.truth) == 4
    assert len(serial.replicates) == 4 * 3 * 6
    assert len(serial.summary) == 4 * 6
    for name in ("truth", "replicates", "summary"):
        pd.testing.assert_frame_equal(getattr(serial, name), getattr(parallel, name))
