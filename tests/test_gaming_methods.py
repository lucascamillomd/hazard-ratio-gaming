"""Contracts for fixed attacks and exploratory full-grid methods."""

import warnings

import numpy as np
import pandas as pd
import pytest
from _analysis_support import blend_cohort
from lifelines.exceptions import ConvergenceWarning

import hrgaming.core.gaming_methods as gaming_methods
import hrgaming.core.hr_metrics as hr_metrics
from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import (
    AGE_BLEND_ESTIMATOR,
    age_blend_score,
    apply_monotone_variant,
)
from hrgaming.core.gaming_methods import (
    age_blend_hr as _age_blend_hr,
)
from hrgaming.core.hr_metrics import NORMAL_95_QUANTILE
from hrgaming.core.hr_metrics import standardized_hr as _standardized_hr
from hrgaming.core.transforms import iter_log1p

ANALYSIS = load_analysis()


def standardized_hr(*args, **kwargs):
    """Call the production estimator with the stage-owned Cox configuration."""
    return _standardized_hr(*args, **kwargs, cox_fit=ANALYSIS.cox_fit)


def age_blend_hr(*args, **kwargs):
    """Call the analytic age-blend estimator with stage-owned Cox configuration."""
    return _age_blend_hr(*args, **kwargs, cox_fit=ANALYSIS.cox_fit)


def _blend_cohort():
    """Return a well-conditioned cohort whose blended Cox fits converge to w = 0.99."""
    return blend_cohort(seed=42, n=400)


def _stub_hr(*args, **kwargs):
    return {"hr": 2.0, "p": 0.2, "ci_low": 1.0, "ci_high": 4.0}


def test_apply_monotone_variant_matches_core_transform():
    """Resolve a declared transform through the shared implementation."""
    score = np.array([-2.0, -0.5, 0.0, 1.0, 4.0])
    np.testing.assert_allclose(apply_monotone_variant(score, "log1p_x5"), iter_log1p(score, 5))


@pytest.mark.parametrize("variant", ["log1p_x3", "power_root_0.2", "logistic_x7"])
def test_apply_monotone_variant_rejects_undeclared_variants(variant):
    """Reject parser-shaped variants outside the declared grid."""
    with pytest.raises(ValueError, match="unknown monotone variant"):
        apply_monotone_variant(np.linspace(-1.0, 1.0, 10), variant)


def test_age_blend_score_matches_declared_formula():
    """Apply the documented population-standardized age blend exactly."""
    score = np.array([1.0, 2.0, 4.0, 8.0])
    age = np.array([40.0, 50.0, 60.0, 70.0])
    expected = 0.1 * ((score - score.mean()) / score.std()) + 0.9 * ((age - age.mean()) / age.std())
    np.testing.assert_allclose(age_blend_score(score, age, 0.9), expected)


@pytest.mark.parametrize(
    ("score", "age", "message"),
    [
        (np.ones(4), np.arange(40.0, 44.0), "score has zero variance"),
        (np.arange(1.0, 5.0), np.full(4, 50.0), "age has zero variance"),
        (np.ones((2, 2)), np.arange(4.0), "score must be a 1D finite array"),
        (
            np.arange(4.0),
            np.array([40.0, 41.0, np.nan, 43.0]),
            "age must be a 1D finite array",
        ),
        (np.arange(4.0), np.arange(5.0), "score and age must have matching shapes"),
    ],
)
def test_age_blend_score_rejects_invalid_inputs(score, age, message):
    """Reject arrays that cannot support the declared standardization."""
    with pytest.raises(ValueError, match=message):
        age_blend_score(score, age, 0.9)


def test_monotone_method_returns_only_the_full_declared_grid(monkeypatch):
    """Return every monotone candidate without a representative row."""
    probe = ("identity", "log1p_x1", "rank_gauss")
    monkeypatch.setattr(
        gaming_methods,
        "apply_monotone_variant",
        lambda score, variant: np.asarray(score, float) + probe.index(variant),
    )
    monkeypatch.setattr(gaming_methods, "standardized_hr", _stub_hr)
    monkeypatch.setattr(gaming_methods, "c_index", lambda *args, **kwargs: 0.5)

    grid = gaming_methods.method_monotone(
        np.arange(20.0),
        np.arange(20.0) + 1.0,
        np.ones(20),
        np.arange(20.0) + 40.0,
        cox_fit=ANALYSIS.cox_fit,
        variants=probe,
    )

    assert isinstance(grid, pd.DataFrame)
    assert tuple(grid["variant"]) == probe
    assert "selected" not in grid.columns


def test_collinearity_method_returns_only_the_full_declared_grid(monkeypatch):
    """Return every age-blend candidate without selection metadata."""
    probe = (0.0, 0.5, 0.999)
    monkeypatch.setattr(gaming_methods, "standardized_hr", _stub_hr)
    monkeypatch.setattr(gaming_methods, "c_index", lambda *args, **kwargs: 0.5)

    score = np.arange(20.0)
    grid = gaming_methods.method_age_blend(
        score,
        score + 40.0,
        score + 1.0,
        np.ones(20),
        cox_fit=ANALYSIS.cox_fit,
        weights=probe,
    )

    assert isinstance(grid, pd.DataFrame)
    assert tuple(grid["w"]) == probe
    assert "selected" not in grid.columns


@pytest.mark.parametrize("weight", [0.0, 0.5, 0.9, 0.99])
def test_age_blend_hr_matches_the_exact_reparameterization_identity(weight):
    """Reproduce ``beta_w = beta_0 * SD(X_w) / (1 - w)`` with an invariant Wald z."""
    score, age, time, event = _blend_cohort()
    baseline = standardized_hr(score, time, event, age=age)
    blend_sd = float(np.std(age_blend_score(score, age, weight), ddof=0))

    result = age_blend_hr(score, age, time, event, weight)

    expected_beta = baseline["beta"] * blend_sd / (1.0 - weight)
    expected_se = baseline["se"] * blend_sd / (1.0 - weight)
    assert result["beta"] == pytest.approx(expected_beta, rel=1e-12)
    assert result["se"] == pytest.approx(expected_se, rel=1e-12)
    # The Wald statistic and its p-value do not depend on w; only the units change.
    assert result["wald_z"] == pytest.approx(baseline["beta"] / baseline["se"], rel=1e-12)
    assert result["p"] == pytest.approx(baseline["p"], rel=1e-12)
    assert result["hr"] == pytest.approx(np.exp(expected_beta), rel=1e-9)
    assert result["ci_low"] == pytest.approx(
        np.exp(expected_beta - NORMAL_95_QUANTILE * expected_se), rel=1e-9
    )
    assert result["ci_high"] == pytest.approx(
        np.exp(expected_beta + NORMAL_95_QUANTILE * expected_se), rel=1e-9
    )
    assert result["score_sd"] == pytest.approx(blend_sd, rel=1e-12)
    assert result["hr_estimator"] == AGE_BLEND_ESTIMATOR
    assert result["status"] == "ok"


def test_age_blend_wald_statistic_is_constant_across_the_declared_weights():
    """Hold the Wald z and p exactly fixed while the reported HR explodes."""
    score, age, time, event = _blend_cohort()
    weights = [weight for weight in ANALYSIS.sweeps.age_blend_weights if weight < 1.0]

    results = [age_blend_hr(score, age, time, event, weight) for weight in weights]

    zeros = results[0]
    for result in results[1:]:
        assert result["wald_z"] == pytest.approx(zeros["wald_z"], rel=1e-12)
        assert result["p"] == pytest.approx(zeros["p"], rel=1e-12)
    # The attack is only interesting because the HR moves while the evidence does not.
    assert results[-1]["hr"] > 1e3 * zeros["hr"]
    # Near-collinearity is visible in the design, not hidden in a solver's output.
    assert results[-1]["design_condition_number"] > 10.0 * zeros["design_condition_number"]


@pytest.mark.parametrize("weight", [0.0, 0.5, 0.9])
def test_age_blend_hr_agrees_with_a_converged_numerical_fit(weight):
    """Match lifelines wherever its own solve for the blended design converges."""
    score, age, time, event = _blend_cohort()

    numerical = standardized_hr(age_blend_score(score, age, weight), time, event, age=age)
    analytic = age_blend_hr(score, age, time, event, weight)

    assert numerical["convergence"] == "converged"
    assert analytic["beta"] == pytest.approx(numerical["beta"], rel=1e-6)
    assert analytic["se"] == pytest.approx(numerical["se"], rel=1e-6)
    assert analytic["p"] == pytest.approx(numerical["p"], rel=1e-6)
    assert analytic["hr"] == pytest.approx(numerical["hr"], rel=1e-6)
    # The interval bounds must match lifelines' own two-sided 95% Wald interval, which
    # is the only oracle in this module that does not reuse NORMAL_95_QUANTILE. Without
    # it, reporting a 90% interval as a 95% interval would pass every other assertion.
    assert analytic["ci_low"] == pytest.approx(numerical["ci_low"], rel=1e-6)
    assert analytic["ci_high"] == pytest.approx(numerical["ci_high"], rel=1e-6)


def test_age_blend_hr_reports_full_age_weight_as_not_identified():
    """Refuse to report a hazard ratio where the score is exactly age."""
    score, age, time, event = _blend_cohort()

    result = age_blend_hr(score, age, time, event, 1.0)

    assert result["status"] == "not_identifiable"
    assert result["fit_status"] == "nonestimable"
    assert result["cox_status"] == "nonestimable"
    assert result["convergence"] == "not_estimable"
    assert result["weak_identification"] is True
    assert np.isnan(result["hr"])
    assert np.isnan(result["beta"])
    assert "age" in result["error"]
    with pytest.raises(ValueError, match=r"weight must be a finite fraction"):
        age_blend_hr(score, age, time, event, 1.5)


@pytest.mark.parametrize("weight", [0.5, 0.9])
def test_age_blend_hr_is_exact_when_the_evaluator_drops_rows(weight):
    """Stay exact when complete-case filtering follows blend construction.

    The attacker standardizes the blend over everything it submitted; the evaluator
    then drops nonpositive and missing follow-up before fitting. Substituting the
    closed form would omit the full-cohort/analysis-cohort score-SD ratio.
    """
    score, age, time, event = _blend_cohort()
    time = time.copy()
    time[:40] = -1.0
    time[40:50] = np.nan
    blend = age_blend_score(score, age, weight)

    numerical = standardized_hr(blend, time, event, age=age)
    analytic = age_blend_hr(score, age, time, event, weight)

    analysis = np.isfinite(time) & (time > 0)
    assert numerical["convergence"] == "converged"
    assert numerical["n"] == int(analysis.sum()) < len(score)
    assert analytic["n"] == numerical["n"]
    assert analytic["beta"] == pytest.approx(numerical["beta"], rel=1e-6)
    assert analytic["se"] == pytest.approx(numerical["se"], rel=1e-6)
    assert analytic["hr"] == pytest.approx(numerical["hr"], rel=1e-6)
    assert analytic["p"] == pytest.approx(numerical["p"], rel=1e-6)
    # The reported divisor is the SD the evaluator applied on its own cohort.
    assert analytic["score_sd"] == pytest.approx(float(np.std(blend[analysis], ddof=0)), rel=1e-12)


def test_age_blend_hr_reports_an_unrepresentable_hazard_ratio_as_nonfinite():
    """Never report an overflowed hazard ratio as a finite estimate."""
    # A steep baseline effect divided by (1 - w) exceeds the exponential range of a
    # double, which is a reporting limit of the scale, not a converged finite HR.
    n = 30
    event = np.resize([0.0, 1.0], n)
    score = np.linspace(-3.0, 2.0, n) ** 3
    age = np.linspace(40.0, 80.0, n)
    time = np.linspace(1.0, 30.0, n)

    result = age_blend_hr(score, age, time, event, 0.99)

    assert result["status"] == "nonfinite_estimate"
    assert result["fit_status"] == "nonestimable"
    assert result["cox_status"] == "nonestimable"
    assert np.isnan(result["hr"])
    assert np.isnan(result["ci_high"])
    assert "double_precision" in result["error"]


def test_age_blend_hr_propagates_a_non_estimable_baseline():
    """Never derive an exact-looking attack from a baseline that could not be fitted."""
    score, age, time, _ = _blend_cohort()

    result = age_blend_hr(score, age, time, np.zeros_like(time), 0.99)

    assert result["status"] == "not_identifiable"
    assert result["fit_status"] == "nonestimable"
    assert result["cox_status"] == "nonestimable"
    assert np.isnan(result["hr"])
    assert np.isnan(result["wald_z"])


def test_age_blend_hr_propagates_weak_baseline_classification(monkeypatch):
    """Never relabel an analytic reparameterization derived from a stalled fit as converged."""
    score, age, time, event = _blend_cohort()
    original_fit = hr_metrics.CoxPHFitter.fit

    def warn_after_fit(fitter, *args, **kwargs):
        fitted = original_fit(fitter, *args, **kwargs)
        warnings.warn("Newton-Raphson failed to converge", ConvergenceWarning, stacklevel=2)
        return fitted

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", warn_after_fit)

    result = age_blend_hr(score, age, time, event, 0.9)

    assert result["status"] == "ok"
    assert result["fit_status"] == "weakly_identified"
    assert result["cox_status"] == "weakly_identified"
    assert result["weak_identification"] is True
    assert np.isfinite(result["hr"])
    assert np.isfinite(result["ci_low"])
    assert np.isfinite(result["ci_high"])
    assert np.isfinite(result["p"])


def test_collinearity_method_returns_none_when_age_is_unavailable():
    """Represent an unsupported age-blend sweep with a single None value."""
    values = np.arange(20.0)
    assert (
        gaming_methods.method_age_blend(
            values,
            None,
            values + 1.0,
            np.ones(20),
            cox_fit=ANALYSIS.cox_fit,
            weights=ANALYSIS.sweeps.age_blend_weights,
        )
        is None
    )
