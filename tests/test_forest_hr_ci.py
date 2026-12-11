"""Tests that forest intervals use exact fixed score states."""

from runpy import run_path

import numpy as np
import pytest
from _analysis_support import blend_cohort, cubic_frame, synthetic_frame

from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import AGE_BLEND_ESTIMATOR
from hrgaming.producers.forest import _coherent_fit
from hrgaming.selected_states import score_states

ANALYSIS = load_analysis()


def _frame():
    return cubic_frame(-3.0, 2.0)


@pytest.fixture
def forest_script():
    """Execute the Stage 04 forest adapter; tests patch its producer globals."""
    return run_path("scripts/04_analysis/calculate_forest_hr_ci.py")


_SUCCESSFUL_FIT = {
    "hr": 1.5,
    "ci_low": 1.1,
    "ci_high": 1.9,
    "p": 0.02,
    "status": "ok",
    "error": "",
}


def test_finite_weak_forest_fit_keeps_status_and_exact_estimates():
    """Preserve finite estimates while marking the current Cox status as weak."""
    result = {
        **_SUCCESSFUL_FIT,
        "fit_status": "weakly_identified",
        "weak_identification": True,
        "convergence": "not_converged",
    }

    fitted = _coherent_fit(result)

    assert fitted["fit_status"] == "weakly_identified"
    assert fitted["fit_error"] == ""
    assert fitted["weak_identification"] is True
    assert fitted["convergence"] == "not_converged"
    assert tuple(fitted[name] for name in ("hr", "ci_low", "ci_high", "p")) == (
        result["hr"],
        result["ci_low"],
        result["ci_high"],
        result["p"],
    )


def test_contradictory_weak_forest_diagnostics_cannot_be_called_ok():
    """Reject a nominally ok status with explicit weak-fit diagnostics."""
    result = {
        **_SUCCESSFUL_FIT,
        "fit_status": "ok",
        "weak_identification": True,
        "convergence": "not_converged",
    }

    with pytest.raises(ValueError, match=r"fit status.*weak|weak.*fit status"):
        _coherent_fit(result)


def _patch_estimators(monkeypatch, namespace, fit):
    """Stub both state estimators; the age-blend state has its own algebraic one."""
    globals_ = namespace["forest_rows"].__globals__
    monkeypatch.setitem(globals_, "standardized_hr", fit)
    monkeypatch.setitem(
        globals_,
        "age_blend_hr",
        lambda score, age, time, event, _weight, **_kwargs: fit(score, time, event, age=age),
    )


def test_forest_rows_fit_exact_shared_states_without_selection(monkeypatch, forest_script):
    """Fit the exact fixed vectors from the shared constructor, never a selected candidate."""
    namespace = forest_script
    fitted = []
    blend_calls = []

    def fake_fit(score, *_args, **_kwargs):
        fitted.append(np.asarray(score).copy())
        return dict(_SUCCESSFUL_FIT)

    def fake_blend_fit(score, age, time, event, weight, **_kwargs):
        blend_calls.append((np.asarray(score).copy(), np.asarray(age).copy(), float(weight)))
        return dict(_SUCCESSFUL_FIT)

    globals_ = namespace["forest_rows"].__globals__
    monkeypatch.setitem(globals_, "standardized_hr", fake_fit)
    monkeypatch.setitem(globals_, "age_blend_hr", fake_blend_fit)
    rows = namespace["forest_rows"](_frame(), ANALYSIS)
    frame = _frame()
    shared = score_states(frame, ANALYSIS.fixed_attacks)

    assert [row["score_state"] for row in rows] == ["original", "monotone", "age_blend"]
    assert [row["candidate"] for row in rows] == ["identity", "log1p_x50", "w=0.99"]
    assert not any("selected" in column for row in rows for column in row)
    # The original and monotone states are fitted as submitted.
    for actual, state in zip(fitted, shared[:2], strict=True):
        np.testing.assert_array_equal(actual, state["score"])
    # The age-blend state is derived from the w = 0 fit, so it receives the raw score,
    # age, and the declared weight rather than the pre-built blend.
    assert len(blend_calls) == 1
    np.testing.assert_array_equal(blend_calls[0][0], frame.score)
    np.testing.assert_array_equal(blend_calls[0][1], frame.age)
    assert blend_calls[0][2] == ANALYSIS.fixed_attacks.age_blend_weight


def _realistic_frame():
    """Return a frame whose blended hazard ratio at w = 0.99 stays representable."""
    score, age, time, event = blend_cohort(seed=3, n=300)
    return synthetic_frame(score, time=time, event=event, age=age)


def test_forest_age_blend_state_uses_the_algebraic_estimator(forest_script):
    """Report the age-collinearity interval from the exact reparameterization."""
    namespace = forest_script

    rows = namespace["forest_rows"](_realistic_frame(), ANALYSIS)

    estimators = {row["score_state"]: row["hr_estimator"] for row in rows}
    assert estimators == {
        "original": "cox_newton_raphson",
        "monotone": "cox_newton_raphson",
        "age_blend": AGE_BLEND_ESTIMATOR,
    }
    age_blend = next(row for row in rows if row["score_state"] == "age_blend")
    original = next(row for row in rows if row["score_state"] == "original")
    assert age_blend["fit_status"] == "ok"
    # The blend rescales the units but not the evidence, so the p-value does not change.
    assert age_blend["p"] == pytest.approx(original["p"], rel=1e-12)
    assert age_blend["hr"] > original["hr"]
    assert age_blend["design_condition_number"] > original["design_condition_number"]
    assert np.isfinite(age_blend["score_sd"])


def test_failed_forest_attack_is_explicit_and_not_original_copy(monkeypatch, forest_script):
    """Persist failed attacks as NaNs rather than original estimates."""
    namespace = forest_script
    calls = 0

    def fake_fit(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "hr": 2.0,
                "ci_low": 1.5,
                "ci_high": 2.5,
                "p": 0.01,
                "status": "ok",
                "error": "",
            }
        return {
            "hr": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p": np.nan,
            "status": "fit_failed",
            "error": "failed fixed fit",
        }

    _patch_estimators(monkeypatch, namespace, fake_fit)
    rows = namespace["forest_rows"](_frame(), ANALYSIS)

    assert rows[0]["hr"] == 2.0
    assert all(np.isnan(row["hr"]) for row in rows[1:])
    assert all(row["fit_status"] == "fit_failed" for row in rows[1:])


def test_malformed_successful_forest_fit_is_invalid(monkeypatch, forest_script):
    """Reject nonpositive, unordered, and out-of-range Cox results."""
    namespace = forest_script
    _patch_estimators(
        monkeypatch,
        namespace,
        lambda *_a, **_k: {
            "hr": 1.0,
            "ci_low": 1.5,
            "ci_high": 0.5,
            "p": 1.2,
            "status": "ok",
            "error": "",
        },
    )

    rows = namespace["forest_rows"](_frame(), ANALYSIS)

    assert all(row["fit_status"] == "invalid_result" for row in rows)
    assert all(np.isnan(row["hr"]) for row in rows)
