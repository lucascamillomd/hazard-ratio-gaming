"""Fixed score-state construction and frame validation."""

from dataclasses import replace

import numpy as np
import pytest
from _analysis_support import synthetic_frame

from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import apply_fixed_attacks
from hrgaming.selected_states import score_states

ANALYSIS = load_analysis()


@pytest.fixture
def frame():
    """Return one valid synthetic canonical frame."""
    rng = np.random.default_rng(810)
    n = 120
    score = rng.normal(size=n)
    age = rng.uniform(40.0, 82.0, size=n)
    event = (rng.random(n) < 0.78).astype(float)
    time = rng.exponential(np.exp(-0.4 * score) * 10.0) + 0.05
    return synthetic_frame(
        score, time=time, event=event, age=age, dataset="SYNTHETIC", clock="clock_a"
    )


def test_score_states_returns_exact_fixed_vectors_and_metadata(frame):
    """Expose exact order, labels, candidates, vectors, and no selection flag."""
    expected = apply_fixed_attacks(frame.score, frame.age, ANALYSIS.fixed_attacks)

    states = score_states(frame, ANALYSIS.fixed_attacks)

    assert [state["score_state"] for state in states] == [
        "original",
        "monotone",
        "age_blend",
    ]
    assert [(state["attack_method"], state["candidate"]) for state in states] == [
        ("original", "identity"),
        ("monotone", "log1p_x50"),
        ("age_blend", "w=0.99"),
    ]
    assert all("selected" not in state for state in states)
    for state in states:
        np.testing.assert_array_equal(state["score"], expected[state["score_state"]])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"score": np.ones((12, 10))}, r"^AnalysisFrame score must be one-dimensional$"),
        ({"time": np.r_[np.ones(119), 0.0]}, "strictly positive"),
        ({"event": np.r_[np.zeros(119), 2.0], "n_events": 2}, "0 or 1"),
        ({"n": 121}, "frame.n"),
        ({"n_events": -1}, "frame.n_events"),
        ({"orientation": 0.0}, "orientation"),
    ],
)
def test_score_states_preserves_frame_validation(frame, changes, message):
    """Reject malformed frame arrays and inconsistent metadata before state extraction."""
    with pytest.raises(ValueError, match=message):
        score_states(replace(frame, **changes), ANALYSIS.fixed_attacks)
