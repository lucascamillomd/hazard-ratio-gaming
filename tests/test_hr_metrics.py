"""Tests for survival metric validation and fit status."""

import warnings

import numpy as np
import pandas as pd
import pytest
from lifelines.exceptions import ConvergenceError, ConvergenceWarning

import hrgaming.core.hr_metrics as hr_metrics
from hrgaming.configuration import load_analysis
from hrgaming.core.hr_metrics import (
    c_index,
    complete_case_mask,
    design_diagnostics,
)
from hrgaming.core.hr_metrics import (
    standardized_hr as _standardized_hr,
)

ANALYSIS = load_analysis()
COX_FIT_LADDER = tuple(
    (rung.name, None if rung.fit_options is None else dict(rung.fit_options))
    for rung in ANALYSIS.cox_fit.rungs
)


def standardized_hr(*args, **kwargs):
    """Call the production estimator with the stage-owned Cox configuration."""
    return _standardized_hr(*args, **kwargs, cox_fit=ANALYSIS.cox_fit)


def reference_scale_hr(*args, **kwargs):
    """Call the fixed-scale estimator with the stage-owned Cox configuration."""
    return hr_metrics.reference_scale_hr(*args, **kwargs, cox_fit=ANALYSIS.cox_fit)


def _survival_arrays(n=80):
    """Return deterministic, identifiable survival-analysis arrays."""
    rng = np.random.default_rng(7)
    age = rng.normal(65.0, 7.0, n)
    score = 0.04 * age + rng.normal(0.0, 1.0, n)
    time = rng.exponential(np.exp(-0.45 * score) * 12.0)
    event = (rng.random(n) < 0.7).astype(float)
    return score, time, event, age


def test_standardized_hr_matches_explicit_complete_case_fit():
    """Standardize after excluding a row whose age is missing."""
    score, time, event, age = _survival_arrays()
    score[0] = 100.0
    age[0] = np.nan

    result = standardized_hr(score, time, event, age=age)
    mask = (
        np.isfinite(score) & np.isfinite(time) & np.isfinite(event) & np.isfinite(age) & (time > 0)
    )
    expected = standardized_hr(score[mask], time[mask], event[mask], age=age[mask])

    assert result["status"] == "ok"
    assert result["n"] == int(mask.sum())
    assert result["n_events"] == int(event[mask].sum())
    assert result["hr"] == pytest.approx(expected["hr"], rel=1e-12)
    assert result["p"] == pytest.approx(expected["p"], rel=1e-12)


def test_constant_score_is_not_reported_as_infinite_hr():
    """Return a typed non-estimable result for a constant score."""
    _, time, event, age = _survival_arrays()
    result = standardized_hr(np.ones_like(time), time, event, age=age)

    assert result["status"] == "constant_score"
    assert result["fit_status"] == "nonestimable"
    assert result["cox_status"] == "nonestimable"
    assert np.isnan(result["hr"])
    assert np.isnan(result["beta"])


def test_all_censored_frame_is_not_identifiable():
    """Return a typed non-estimable result when there are no events."""
    score, time, event, age = _survival_arrays()
    result = standardized_hr(score, time, np.zeros_like(event), age=age)

    assert result["status"] == "not_identifiable"
    assert result["fit_status"] == "nonestimable"
    assert result["cox_status"] == "nonestimable"
    assert result["n_events"] == 0
    assert np.isnan(result["hr"])


def _warn_on_default_rung(original_fit):
    """Let the default Newton fit finish but report a convergence warning."""

    def fit(fitter, *args, **kwargs):
        result = original_fit(fitter, *args, **kwargs)
        if "fit_options" not in kwargs:
            warnings.warn("Newton-Raphson failed to converge", ConvergenceWarning, stacklevel=2)
        return result

    return fit


def _raise_on_default_rung(original_fit):
    """Make the default Newton fit raise outright."""

    def fit(fitter, *args, **kwargs):
        if "fit_options" not in kwargs:
            raise ConvergenceError("singular default Newton step")
        return original_fit(fitter, *args, **kwargs)

    return fit


@pytest.mark.parametrize(
    "default_failure",
    [_warn_on_default_rung, _raise_on_default_rung],
    ids=["convergence-warning", "convergence-error"],
)
def test_standardized_hr_retries_a_failed_default_fit_with_stable_steps(
    monkeypatch, default_failure
):
    """Retry a stalled or raising default Newton fit before accepting any result."""
    score, time, event, age = _survival_arrays()
    failing_fit = default_failure(hr_metrics.CoxPHFitter.fit)
    stable_retry_flags = []

    def record_rung(fitter, *args, **kwargs):
        stable_retry_flags.append("fit_options" in kwargs)
        return failing_fit(fitter, *args, **kwargs)

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", record_rung)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = standardized_hr(score, time, event, age=age)

    assert result["status"] == "ok"
    assert result["fit_status"] == "ok"
    assert result["cox_status"] == "converged_estimable"
    assert np.isfinite(result["hr"])
    assert stable_retry_flags == [False, True]
    assert not any(issubclass(item.category, ConvergenceWarning) for item in caught)


def test_complete_case_mask_requires_finite_age_when_age_adjusted():
    """Exclude missing age and non-positive time from the shared cohort."""
    score = np.array([1.0, 2.0, 3.0, 4.0])
    time = np.array([5.0, 6.0, 0.0, 8.0])
    event = np.array([1.0, 0.0, 1.0, 1.0])
    age = np.array([50.0, np.nan, 60.0, 70.0])

    assert complete_case_mask(score, time, event, age).tolist() == [True, False, False, True]


def test_length_mismatch_raises_value_error():
    """Reject arrays that cannot describe the same subjects."""
    with pytest.raises(ValueError, match="equal length"):
        complete_case_mask([1.0, 2.0], [3.0], [1.0, 0.0])


def _always_warn_fit(monkeypatch, converge_when=None, message="Newton-Raphson failed to converge"):
    """Make every Cox solve emit ``message`` unless ``converge_when`` accepts its options.

    Returns the list that records the ``fit_options`` of each attempted rung.
    """
    original_fit = hr_metrics.CoxPHFitter.fit
    attempted = []

    def warn_after_fit(fitter, *args, **kwargs):
        options = kwargs.get("fit_options")
        attempted.append(options)
        result = original_fit(fitter, *args, **kwargs)
        if converge_when is None or not converge_when(options):
            warnings.warn(message, ConvergenceWarning, stacklevel=2)
        return result

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", warn_after_fit)
    return attempted


def test_stalled_fit_retains_all_warning_attempts_and_first_finite_iterate(monkeypatch):
    """Retain a finite stalled iterate without calling any warning-bearing rung converged."""
    score, time, event, age = _survival_arrays()
    attempted = _always_warn_fit(monkeypatch)

    result = standardized_hr(score, time, event, age=age)

    assert attempted == [options for _, options in COX_FIT_LADDER]
    assert result["status"] == "ok"
    assert result["fit_status"] == "weakly_identified"
    assert result["cox_status"] == "weakly_identified"
    assert np.isfinite(result["hr"])
    assert np.isfinite(result["ci_low"])
    assert np.isfinite(result["ci_high"])
    assert np.isfinite(result["p"])
    assert result["convergence"] == "not_converged"
    assert result["weak_identification"] is True
    assert result["fit_rung"] == "default"
    assert tuple(attempt["rung"] for attempt in result["fit_attempts"]) == (
        "default",
        "stable_step",
        "high_precision",
        "ultra_stable",
        "micro_step",
    )
    assert tuple(attempt["fit_options"] for attempt in result["fit_attempts"]) == tuple(
        options for _, options in COX_FIT_LADDER
    )
    assert all(attempt["outcome"] == "convergence_warning" for attempt in result["fit_attempts"])
    assert all(
        attempt["convergence_warnings"] == ("Newton-Raphson failed to converge",)
        for attempt in result["fit_attempts"]
    )


def test_design_advice_warning_fails_closed_across_every_rung(monkeypatch):
    """Treat even recognized design-advice warnings as unresolved convergence."""
    score, time, event, age = _survival_arrays()
    attempted = _always_warn_fit(
        monkeypatch,
        message="Column(s) ['score'] have very low variance. This may harm convergence.",
    )

    result = standardized_hr(score, time, event, age=age)

    assert attempted == [options for _, options in COX_FIT_LADDER]
    assert result["convergence"] == "not_converged"
    assert result["weak_identification"] is True
    assert result["fit_status"] == "weakly_identified"
    assert result["cox_status"] == "weakly_identified"
    assert all(
        attempt["convergence_warnings"]
        == ("Column(s) ['score'] have very low variance. This may harm convergence.",)
        for attempt in result["fit_attempts"]
    )


def test_first_finite_rung_is_retained_after_an_earlier_convergence_error(monkeypatch):
    """Report the first finite warning-bearing iterate when an earlier rung raised."""
    score, time, event, age = _survival_arrays()
    original_fit = hr_metrics.CoxPHFitter.fit
    attempted = []

    def error_then_warn(fitter, *args, **kwargs):
        options = kwargs.get("fit_options")
        attempted.append(options)
        if options is None:
            raise ConvergenceError("default rung did not return a finite iterate")
        fitted = original_fit(fitter, *args, **kwargs)
        warnings.warn("Newton-Raphson failed to converge", ConvergenceWarning, stacklevel=2)
        return fitted

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", error_then_warn)

    result = standardized_hr(score, time, event, age=age)

    assert attempted == [options for _, options in COX_FIT_LADDER]
    assert result["fit_rung"] == "stable_step"
    assert result["fit_status"] == "weakly_identified"
    assert result["cox_status"] == "weakly_identified"
    assert np.isfinite(result["hr"])
    assert tuple(attempt["outcome"] for attempt in result["fit_attempts"]) == (
        "convergence_error",
        "convergence_warning",
        "convergence_warning",
        "convergence_warning",
        "convergence_warning",
    )


def test_first_converging_ladder_rung_stops_immediately_and_is_typed(monkeypatch):
    """Stop at the first warning-free rung and classify its finite fit as estimable."""
    score, time, event, age = _survival_arrays()
    high_precision = COX_FIT_LADDER[2][1]
    attempted = _always_warn_fit(
        monkeypatch,
        converge_when=lambda options: options == high_precision,
    )

    result = standardized_hr(score, time, event, age=age)

    assert attempted == [None, COX_FIT_LADDER[1][1], high_precision]
    assert result["fit_rung"] == "high_precision"
    assert result["convergence"] == "converged"
    assert result["weak_identification"] is False
    assert result["fit_status"] == "ok"
    assert result["cox_status"] == "converged_estimable"
    assert tuple(attempt["outcome"] for attempt in result["fit_attempts"]) == (
        "convergence_warning",
        "convergence_warning",
        "converged",
    )


def test_every_raised_ladder_rung_is_typed_fit_failed(monkeypatch):
    """Distinguish an absent finite iterate from a finite but unresolved iterate."""
    score, time, event, age = _survival_arrays()

    def fail_fit(*_args, **_kwargs):
        raise ConvergenceError("no finite iterate")

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", fail_fit)

    result = standardized_hr(score, time, event, age=age)

    assert result["status"] == "fit_failed"
    assert result["fit_status"] == "fit_failed"
    assert result["cox_status"] == "fit_failed"
    assert tuple(attempt["rung"] for attempt in result["fit_attempts"]) == tuple(
        rung for rung, _ in COX_FIT_LADDER
    )
    assert all(attempt["outcome"] == "convergence_error" for attempt in result["fit_attempts"])


def test_convergence_warning_never_escapes_the_estimator(monkeypatch):
    """Decide convergence inside the estimator, not through a caller's filter."""
    score, time, event, age = _survival_arrays()
    _always_warn_fit(monkeypatch)

    with warnings.catch_warnings():
        # A caller that promotes ConvergenceWarning to an error must not be able to
        # break a fit whose stall is already reported in the returned fields.
        warnings.simplefilter("error", ConvergenceWarning)
        result = standardized_hr(score, time, event, age=age)

    assert result["convergence"] == "not_converged"


def test_fitted_cox_design_is_exactly_time_event_score_and_age(monkeypatch):
    """Never drop the age covariate from the age-adjusted design."""
    score, time, event, age = _survival_arrays()
    original_fit = hr_metrics.CoxPHFitter.fit
    designs = []

    def record_design(fitter, df, *args, **kwargs):
        designs.append(tuple(df.columns))
        return original_fit(fitter, df, *args, **kwargs)

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", record_design)

    standardized_hr(score, time, event, age=age)
    standardized_hr(
        score, time, event, age=age, covariates={"sex": np.resize([0.0, 1.0], len(age))}
    )
    standardized_hr(score, time, event)

    assert set(designs[0]) == {"score", "time", "event", "age"}
    assert set(designs[1]) == {"score", "time", "event", "age", "sex"}
    assert set(designs[2]) == {"score", "time", "event"}


def test_score_sd_is_the_reported_per_sd_divisor():
    """Report the exact population SD used to standardize the submitted score."""
    score, time, event, age = _survival_arrays()

    result = standardized_hr(score, time, event, age=age)
    rescaled = standardized_hr(7.0 * score + 3.0, time, event, age=age)

    assert result["score_sd"] == pytest.approx(float(np.std(score, ddof=0)), rel=1e-12)
    # Affine rescaling of the submitted score cannot move a per-SD hazard ratio, but it
    # does move the divisor, so the divisor is what makes the ratio auditable.
    assert rescaled["hr"] == pytest.approx(result["hr"], rel=1e-9)
    assert rescaled["score_sd"] == pytest.approx(7.0 * result["score_sd"], rel=1e-12)


def test_design_condition_number_matches_the_two_covariate_oracle():
    """Reproduce the closed-form condition number of a correlated standardized design."""
    rng = np.random.default_rng(11)
    n = 2000
    first = rng.normal(size=n)
    correlation = 0.6
    second = correlation * first + np.sqrt(1.0 - correlation**2) * rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "score": first,
            "age": second,
            "time": np.linspace(1.0, 2.0, n),
            "event": np.resize([0.0, 1.0], n),
        }
    )

    observed = design_diagnostics(frame)
    empirical = abs(float(np.corrcoef(first, second)[0, 1]))
    expected = np.sqrt((1.0 + empirical) / (1.0 - empirical))

    assert observed["design_condition_number"] == pytest.approx(expected, rel=1e-10)
    assert observed["design_rank"] == 2
    # A single covariate carries no collinearity at all.
    assert design_diagnostics(frame.drop(columns="age"))["design_condition_number"] == (
        pytest.approx(1.0, rel=1e-12)
    )


def test_score_diagnostics_expose_extreme_standardized_leverage():
    """Report the closed-form kurtosis and maximum standardized value of the score."""
    score = np.concatenate([np.zeros(99), [1.0]])
    frame = pd.DataFrame(
        {
            "score": score,
            "time": np.linspace(1.0, 2.0, 100),
            "event": np.resize([0.0, 1.0], 100),
        }
    )
    centred = score - score.mean()
    second = float((centred**2).mean())

    observed = design_diagnostics(frame)

    assert observed["score_kurtosis"] == pytest.approx(
        float((centred**4).mean()) / second**2 - 3.0, rel=1e-12
    )
    assert observed["max_abs_standardized_score"] == pytest.approx(
        float(np.abs(centred).max() / np.sqrt(second)), rel=1e-12
    )
    # One point at |z| of about 9.95 in n = 100 is the leverage pattern that flattens
    # the Cox partial likelihood, so the diagnostic must be on that scale, not near 1.
    assert observed["max_abs_standardized_score"] > 9.0


def test_c_index_matches_hand_counted_concordance():
    """Check Harrell's C against an independently counted pair table."""
    # Six comparable pairs among four uncensored subjects, ordered by follow-up time.
    # The score ranks subject 3 above subject 4 while subject 3 survives longer, so
    # exactly one of the six pairs is discordant: C = 5 / 6.
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 1.0, 1.0, 1.0])
    score = np.array([4.0, 3.0, 1.0, 2.0])

    assert c_index(score, time, event) == pytest.approx(5.0 / 6.0, rel=1e-12)
    # Reversing the risk direction must reverse concordance, so a sign error cannot pass.
    assert c_index(-score, time, event) == pytest.approx(1.0 / 6.0, rel=1e-12)
    assert c_index(np.array([4.0, 3.0, 2.0, 1.0]), time, event) == pytest.approx(1.0, rel=1e-12)


def test_reference_scale_hr_does_not_restandardize_score():
    """A twofold unit change halves beta rather than preserving the HR per SD."""
    score, time, event, age = _survival_arrays()

    original = reference_scale_hr(score, time, event, age=age)
    doubled = reference_scale_hr(2.0 * score, time, event, age=age)

    assert original["status"] == "ok"
    assert doubled["status"] == "ok"
    assert doubled["beta"] == pytest.approx(original["beta"] / 2.0, rel=1e-8)
    assert doubled["se"] == pytest.approx(original["se"] / 2.0, rel=1e-8)
    assert doubled["score_sd"] == pytest.approx(2.0 * original["score_sd"])
    assert doubled["hr"] == pytest.approx(np.exp(original["beta"] / 2.0), rel=1e-8)


def test_reference_scale_hr_reports_degenerate_score_as_no_effect():
    """Use the specified HR=1 convention without fabricating significance."""
    _, time, event, age = _survival_arrays()

    result = reference_scale_hr(np.zeros_like(time), time, event, age=age)

    assert result["status"] == "no_within_age_variation"
    assert result["hr"] == 1.0
    assert result["beta"] == 0.0
    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])
    assert np.isnan(result["p"])
    assert np.isnan(result["se"])
    assert result["score_sd"] == 0.0


def test_efron_keeps_tied_censorings_in_risk_set():
    """A censoring tied with an event time stays in the Cox risk set at that time.

    MGH COVID-19 ties every censoring with the day-28 deaths, so the risk set at a
    tied time must include the censorings at that time (``time >= t``).
    """
    time = np.array([1.0, 1.0, 2.0, 2.0])
    event = np.array([1.0, 0.0, 1.0, 0.0])
    x = np.array([0.4, 1.3, -0.2, 0.9])
    fitter = hr_metrics.CoxPHFitter().fit(
        pd.DataFrame({"time": time, "event": event, "x": x}), "time", "event"
    )
    eta = float(fitter.params_["x"]) * x

    def log_likelihood(at_risk):
        return sum(
            eta[i] - np.log(np.exp(eta[at_risk(time[i])]).sum()) for i in np.flatnonzero(event)
        )

    kept = log_likelihood(lambda t: time >= t)
    dropped = log_likelihood(lambda t: (time > t) | ((time == t) & (event == 1)))
    assert fitter.log_likelihood_ == pytest.approx(kept, rel=1e-10, abs=1e-12)
    assert abs(kept - dropped) > 1e-3


def test_cox_likelihood_uses_efron_for_tied_deaths():
    """With two deaths at one time, the fitted likelihood is Efron's, not Breslow's."""
    time = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
    event = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    x = np.array([0.4, 1.3, -0.2, 0.9, 0.1, -0.7])
    fitter = hr_metrics.CoxPHFitter().fit(
        pd.DataFrame({"time": time, "event": event, "x": x}), "time", "event"
    )
    eta = float(fitter.params_["x"]) * x

    def log_likelihood(efron):
        total = 0.0
        for t in np.unique(time[event == 1]):
            deaths = eta[(time == t) & (event == 1)]
            d = len(deaths)
            risk = np.exp(eta[time >= t]).sum()
            dead = np.exp(deaths).sum()
            total += deaths.sum()
            for j in range(d):
                total -= np.log(risk - (j / d) * dead) if efron else np.log(risk)
        return total

    assert fitter.log_likelihood_ == pytest.approx(log_likelihood(True), rel=1e-10, abs=1e-12)
    assert abs(log_likelihood(True) - log_likelihood(False)) > 1e-3
