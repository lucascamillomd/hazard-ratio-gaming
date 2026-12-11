"""Tests that PH diagnostics use exact fixed score states."""

from runpy import run_path

import numpy as np
from _analysis_support import cubic_frame

from hrgaming.configuration import load_analysis
from hrgaming.selected_states import score_states

ANALYSIS = load_analysis()


def test_ph_rows_fit_exact_shared_states_without_selection(monkeypatch):
    """Fit the exact fixed vectors from the shared constructor, never a selected candidate."""
    namespace = run_path("scripts/04_analysis/calculate_ph_tests.py")
    fitted = []

    def fake_test(score, *_args):
        fitted.append(np.asarray(score).copy())
        return {"p": 0.4, "status": "ok", "error": ""}

    monkeypatch.setitem(namespace["ph_rows"].__globals__, "ph_test_result", fake_test)
    frame = cubic_frame(-2.0, 3.0)
    rows = namespace["ph_rows"](frame, ANALYSIS)
    shared = score_states(frame, ANALYSIS.fixed_attacks)

    assert [row["score_state"] for row in rows] == ["original", "monotone", "age_blend"]
    assert [row["candidate"] for row in rows] == ["identity", "log1p_x50", "w=0.99"]
    assert not any("selected" in column for row in rows for column in row)
    for actual, state in zip(fitted, shared[:2], strict=True):
        np.testing.assert_array_equal(actual, state["score"])
