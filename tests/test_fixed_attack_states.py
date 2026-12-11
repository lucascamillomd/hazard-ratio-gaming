"""Contract tests for the fixed primary score attacks."""

import numpy as np
import pytest

import hrgaming.core.gaming_methods as gaming_methods
from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import (
    age_blend_score,
    apply_monotone_variant,
)

ANALYSIS = load_analysis()


def test_apply_fixed_attacks_returns_exact_vectors_in_declared_order():
    """Construct copied and transformed vectors without sweep selection."""
    score = np.array([1.0, 2.0, 4.0, 8.0])
    age = np.array([40.0, 50.0, 60.0, 70.0])
    expected_monotone = apply_monotone_variant(score, "log1p_x50")
    expected_age_blend = age_blend_score(score, age, 0.99)

    states = gaming_methods.apply_fixed_attacks(score, age, ANALYSIS.fixed_attacks)

    assert tuple(states) == ("original", "monotone", "age_blend")
    np.testing.assert_array_equal(states["original"], score)
    assert not np.shares_memory(states["original"], score)
    np.testing.assert_array_equal(states["monotone"], expected_monotone)
    np.testing.assert_array_equal(states["age_blend"], expected_age_blend)
    assert all(np.isfinite(values).all() for values in states.values())
    np.testing.assert_array_equal(np.argsort(states["monotone"]), np.argsort(score))
    assert np.all(np.diff(states["monotone"]) > 0.0)
    assert not np.array_equal(states["monotone"], states["original"])
    assert not np.array_equal(states["age_blend"], states["original"])


@pytest.mark.parametrize(
    ("score", "age", "message"),
    [
        (np.ones(4), np.arange(40.0, 44.0), "score has zero variance"),
        (np.arange(1.0, 5.0), np.full(4, 50.0), "age has zero variance"),
    ],
)
def test_apply_fixed_attacks_rejects_zero_variance_inputs(score, age, message):
    """Reject undefined fixed age blends with an input-specific error."""
    with pytest.raises(ValueError, match=message):
        gaming_methods.apply_fixed_attacks(score, age, ANALYSIS.fixed_attacks)


def test_fixed_attack_labels_follow_configuration():
    """Producers and the Stage 06 validator derive fixed labels from configuration."""
    from test_figure_source_data import _gaming_results

    from hrgaming.configuration import FixedAttacksConfig
    from hrgaming.figures.common.source_data import build_effect_points

    configured = FixedAttacksConfig(monotone_variant="log1p_x20", age_blend_weight=0.95)
    assert dict(gaming_methods.fixed_attack_labels(configured)) == {
        "monotone": "log1p_x20",
        "age_blend": "w=0.95",
    }
    rows = _gaming_results()
    rows["attacked_variant"] = rows["method"].map({"monotone": "log1p_x20", "age_blend": "w=0.95"})
    accepted = build_effect_points(rows, configured)
    assert set(accepted["candidate"]) == {"log1p_x20", "w=0.95"}

    rows.loc[rows["method"].eq("age_blend"), "attacked_variant"] = "w=0.99"
    with pytest.raises(ValueError, match="fixed candidate"):
        build_effect_points(rows, configured)
