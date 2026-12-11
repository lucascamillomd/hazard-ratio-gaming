"""Tests for deterministic linear age residualization."""

import numpy as np
import pytest

from hrgaming.core.age_residualization import residualize_on_age


def test_residualize_on_age_removes_intercept_and_linear_age_component():
    """The OLS projection must remove both the mean and the linear age component."""
    age = np.linspace(40.0, 80.0, 101)
    nonlinear = np.sin(age / 5.0)
    score = 3.0 + 1.7 * age + nonlinear

    residual = residualize_on_age(score, age)

    assert residual.mean() == pytest.approx(0.0, abs=1e-14)
    assert np.corrcoef(residual, age)[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert np.std(residual, ddof=0) > 0.0


@pytest.mark.parametrize(
    ("score", "age", "message"),
    [
        ([1.0, 2.0], [40.0, 50.0], "at least three"),
        ([1.0, 2.0, 3.0], [40.0, 50.0], "matching shapes"),
        ([1.0, np.nan, 3.0], [40.0, 50.0, 60.0], "finite"),
        ([1.0, 1.0, 1.0], [40.0, 50.0, 60.0], "score must have positive"),
        ([1.0, 2.0, 3.0], [40.0, 40.0, 40.0], "age must have positive"),
    ],
)
def test_residualize_on_age_rejects_invalid_inputs(score, age, message):
    """Malformed or non-identifiable projections must fail explicitly."""
    with pytest.raises(ValueError, match=message):
        residualize_on_age(score, age)
