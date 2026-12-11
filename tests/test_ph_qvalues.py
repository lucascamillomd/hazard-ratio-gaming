"""Tests for the long fixed-state PH table and its BH display family."""

from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _analysis_support import cubic_frame
from lifelines.exceptions import ConvergenceError
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import repository_frame_keys, repository_frame_modalities
from hrgaming.configuration import load_analysis
from hrgaming.core.diagnostics import add_display_family_qvalues
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
)

P_COLUMNS = ["ph_p"]
Q_COLUMNS = ["q_p"]
FIXED_STATES = (
    ("original", "original", "identity"),
    ("monotone", "monotone", "log1p_x50"),
    ("age_blend", "age_blend", "w=0.99"),
)


@pytest.fixture(scope="module")
def ph_script():
    """Execute the Stage 04 PH adapter once; tests patch its producer globals."""
    return run_path("scripts/04_analysis/calculate_ph_tests.py")


def _ph_arrays(score=None):
    """Return a 30-subject PH input with a nonconstant score unless one is given."""
    return (
        np.linspace(-2.0, 2.0, 30) if score is None else score,
        np.linspace(1.0, 30.0, 30),
        np.tile([0.0, 1.0], 15),
        np.linspace(50.0, 80.0, 30),
    )


def _long_ph_rows(frame_key, p_value):
    """Return the three fixed-state long rows the PH producer emits for one frame."""
    dataset, clock = frame_key
    return [
        {
            "dataset": dataset,
            "modality": repository_frame_modalities()[frame_key],
            "clock": clock,
            "primary_endpoint": "OS",
            "n": 100,
            "n_events": 50,
            "score_state": state,
            "attack_method": method,
            "candidate": candidate,
            "ph_representation": (
                "analytic_age_blend_reparameterization"
                if state == "age_blend"
                else "direct_score_age"
            ),
            "ph_p": p_value(offset),
            "ph_status": "ok",
            "ph_error": "",
        }
        for offset, (state, method, candidate) in enumerate(FIXED_STATES)
    ]


def test_qvalues_match_one_flat_benjamini_hochberg_family():
    """Adjust every finite long-table p-value as one display family."""
    frame = pd.DataFrame({"row_id": ["a", "b", "c"], "ph_p": [0.01, 0.20, 0.04]})

    result = add_display_family_qvalues(frame, P_COLUMNS)
    expected = multipletests(frame["ph_p"], method="fdr_bh")[1]

    np.testing.assert_allclose(result["q_p"], expected)
    assert list(result.columns) == ["row_id", "ph_p", "q_p"]


def test_qvalues_restore_nan_positions_without_mutating_input():
    """Keep unavailable tests unavailable and leave the input untouched."""
    frame = pd.DataFrame({"ph_p": [0.01, np.nan, 0.3]}, index=[11, 3, 8])
    original = frame.copy(deep=True)

    result = add_display_family_qvalues(frame, P_COLUMNS)

    pd.testing.assert_frame_equal(frame, original)
    assert result.index.equals(frame.index)
    assert result["q_p"].isna().tolist() == frame["ph_p"].isna().tolist()


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, -0.001, 1.001, "0.05", True])
def test_qvalues_reject_invalid_values(bad_value):
    """Reject malformed p-values instead of silently coercing them."""
    with pytest.raises((TypeError, ValueError)):
        add_display_family_qvalues(pd.DataFrame({"ph_p": [0.1, bad_value]}), P_COLUMNS)


def test_qvalues_allow_an_all_nan_display_family():
    """An unavailable family remains unavailable."""
    result = add_display_family_qvalues(pd.DataFrame({"ph_p": [np.nan, np.nan]}), P_COLUMNS)
    assert result["q_p"].isna().all()


def test_ph_producer_writes_declared_long_rows_and_one_q_column(tmp_path, monkeypatch):
    """Persist the analysis table and the exact long ED8 source projection."""
    from hrgaming.producers import ph as ph_producer

    validated: list[pd.DataFrame] = []
    monkeypatch.setattr(
        ph_producer,
        "validate_ph_source",
        lambda frame, **_scope: validated.append(frame.copy(deep=True)) or frame,
    )

    def fake_rows(frame_key, _analysis):
        frame_index = repository_frame_keys().index(frame_key)
        return _long_ph_rows(frame_key, lambda offset: (frame_index * 3 + offset + 1) / 500)

    monkeypatch.setattr(ph_producer, "ph_rows", fake_rows)
    table, source = ph_producer.calculate_ph_outputs(repository_frame_keys(), load_analysis())
    source_path = tmp_path / "extended_data_figure_8/extended_data_figure_8_ph.csv"
    source_path.parent.mkdir()
    ph_producer._write_output_pair(
        table,
        source,
        table_path=tmp_path / "ph_assumption_tests.csv",
        source_path=source_path,
    )

    written = pd.read_csv(tmp_path / "ph_assumption_tests.csv")
    ed8 = pd.read_csv(tmp_path / "extended_data_figure_8/extended_data_figure_8_ph.csv")
    assert len(written) == len(repository_frame_keys()) * 3
    assert written.groupby(["dataset", "clock"]).size().eq(3).all()
    assert set(written["score_state"]) == {"original", "monotone", "age_blend"}
    assert [column for column in written if column.startswith("q_")] == Q_COLUMNS
    assert tuple(ed8.columns) == ED8_PH_COLUMNS
    # The in-repository family; the merge step recomputes the published 132-test family.
    assert set(ed8.multiplicity_planned_n) == {len(repository_frame_keys()) * 3}
    assert set(ed8.multiplicity_estimable_n) == {len(repository_frame_keys()) * 3}
    assert set(ed8.multiplicity_failed_n) == {0}
    assert set(ed8.multiplicity_adjustment_policy) == {ED8_ADJUSTMENT_POLICY}
    pd.testing.assert_frame_equal(
        ed8,
        written.rename(columns={"primary_endpoint": "endpoint"}).loc[:, ED8_PH_COLUMNS],
    )
    assert len(validated) == 1
    persisted = ed8.copy(deep=True)
    persisted["ph_error"] = persisted["ph_error"].fillna("")
    pd.testing.assert_frame_equal(validated[0], persisted)
    assert len(table) == len(repository_frame_keys()) * 3


def test_ph_producer_validates_ed8_projection_before_writing(tmp_path, monkeypatch):
    """Reject a malformed publication source before either output is persisted."""
    from hrgaming.producers import ph as ph_producer

    monkeypatch.setattr(
        ph_producer, "ph_rows", lambda frame_key, _analysis: _long_ph_rows(frame_key, lambda _: 0.5)
    )
    monkeypatch.setattr(
        ph_producer,
        "validate_ph_source",
        lambda _frame, **_scope: (_ for _ in ()).throw(ValueError("invalid ED8 projection")),
    )

    with pytest.raises(ValueError, match="invalid ED8 projection"):
        ph_producer.calculate_ph_outputs(repository_frame_keys(), load_analysis())

    assert not (tmp_path / "ph_assumption_tests.csv").exists()
    assert not (tmp_path / "extended_data_figure_8/extended_data_figure_8_ph.csv").exists()


def test_ph_result_reports_expected_convergence_failure(monkeypatch, ph_script):
    """Expose expected lifelines failures with status and error."""

    def fail_fit(*_args, **_kwargs):
        raise ConvergenceError("forced convergence failure")

    monkeypatch.setattr(ph_script["CoxPHFitter"], "fit", fail_fit)

    result = ph_script["ph_test_result"](*_ph_arrays())

    assert np.isnan(result["p"])
    assert result["status"] == "fit_failed"
    assert "ConvergenceError" in result["error"]
    assert np.isnan(ph_script["ph_p"](*_ph_arrays()))


def test_ph_result_propagates_unexpected_programming_errors(monkeypatch, ph_script):
    """Do not convert unexpected defects into anonymous missing values."""

    def fail_fit(*_args, **_kwargs):
        raise RuntimeError("programmer defect")

    monkeypatch.setattr(ph_script["CoxPHFitter"], "fit", fail_fit)
    with pytest.raises(RuntimeError, match="programmer defect"):
        ph_script["ph_test_result"](*_ph_arrays())


def test_ph_result_reports_nonidentifiable_precheck(ph_script):
    """Distinguish deterministic nonidentifiability from fit failure."""
    result = ph_script["ph_test_result"](*_ph_arrays(np.ones(30)))
    assert np.isnan(result["p"])
    assert result["status"] == "not_identifiable"
    assert result["error"] == "score_has_no_finite_variation"


@pytest.mark.parametrize("bad_p", [np.nan, np.inf, -np.inf])
def test_ph_result_converts_nonfinite_test_p_to_invalid(monkeypatch, ph_script, bad_p):
    """Never return a nonfinite p-value with successful status."""
    monkeypatch.setattr(ph_script["CoxPHFitter"], "fit", lambda *_a, **_k: object())
    monkeypatch.setitem(
        ph_script["ph_test_result"].__globals__,
        "proportional_hazard_test",
        lambda *_a, **_k: SimpleNamespace(summary=pd.DataFrame({"p": [bad_p]}, index=["score"])),
    )
    result = ph_script["ph_test_result"](*_ph_arrays())
    assert np.isnan(result["p"])
    assert result["status"] == "invalid_result"
    assert result["error"] == "nonfinite_p_value"


def test_ph_rows_normalize_incoherent_worker_result(monkeypatch, ph_script):
    """Defend long-row construction from an incoherent worker triplet."""
    monkeypatch.setitem(
        ph_script["ph_rows"].__globals__,
        "ph_test_result",
        lambda *_a: {"p": np.inf, "status": "ok", "error": ""},
    )
    rows = ph_script["ph_rows"](cubic_frame(-2.0, 3.0), ph_script["load_analysis"]())
    assert all(np.isnan(row["ph_p"]) for row in rows)
    assert all(row["ph_status"] == "invalid_result" for row in rows)
    assert all(row["ph_error"] == "nonfinite_p_value" for row in rows)


def test_ph_table_coherence_validator_rejects_nonfinite_ok_triplet(ph_script):
    """Block persistence if incoherent long rows bypass normalization."""
    frame = pd.DataFrame({"ph_p": [np.nan], "ph_status": ["ok"], "ph_error": [""]})
    with pytest.raises(RuntimeError, match="incoherent PH"):
        ph_script["_validate_ph_result_coherence"](frame)


@pytest.mark.parametrize("failure", [False, True])
def test_age_blend_ph_uses_stable_original_representation(monkeypatch, failure):
    """Near-collinear blended refits cannot manufacture a new PH result."""
    from hrgaming.producers import ph

    calls = []
    expected = (
        {"p": np.nan, "status": "fit_failed", "error": "singular"}
        if failure
        else {"p": 0.576, "status": "ok", "error": ""}
    )

    def diagnostic(*args):
        calls.append(args[0])
        return expected

    monkeypatch.setattr(ph, "ph_test_result", diagnostic)
    rows = ph.ph_rows(cubic_frame(-2.0, 3.0), load_analysis())
    assert len(calls) == 2
    original, _, blend = rows
    for key in ("ph_p", "ph_status", "ph_error"):
        if key == "ph_p" and failure:
            assert pd.isna(blend[key])
        else:
            assert blend[key] == original[key]
    assert original["ph_representation"] == "direct_score_age"
    assert blend["ph_representation"] == "analytic_age_blend_reparameterization"


def test_scaled_schoenfeld_score_test_is_blend_invariant():
    """A moderate blend rescales residuals and SE equally, preserving the test."""
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    rng = np.random.default_rng(731)
    age = rng.normal(60, 10, 300)
    score = 0.4 * (age - 60) / 10 + rng.normal(size=300)
    score = (score - score.mean()) / score.std()
    blend = 0.7 * score + 0.3 * (age - age.mean()) / age.std()
    factor = blend.std() / 0.7
    time = rng.exponential(np.exp(-0.2 * score - 0.03 * (age - 60)))
    frames = [
        pd.DataFrame(
            {"score": values, "age": age, "time": time, "event": rng.uniform(size=300) > 0.2}
        )
        for values in (score, (blend - blend.mean()) / blend.std())
    ]
    frames[1]["event"] = frames[0]["event"]
    fits = [
        CoxPHFitter().fit(frame, "time", "event", fit_options={"precision": 1e-12})
        for frame in frames
    ]
    residuals = [
        fit.compute_residuals(frame, "scaled_schoenfeld")["score"]
        for fit, frame in zip(fits, frames, strict=True)
    ]
    np.testing.assert_allclose(residuals[1] / factor, residuals[0], atol=1e-9)
    p = [
        proportional_hazard_test(fit, frame, time_transform="rank").summary.loc["score", "p"]
        for fit, frame in zip(fits, frames, strict=True)
    ]
    assert p[1] == pytest.approx(p[0], abs=1e-10)
