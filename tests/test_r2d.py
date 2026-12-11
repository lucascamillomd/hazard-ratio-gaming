"""Tests for the Royston-Sauerbrei D and R2_D estimator."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from hrgaming.configuration import load_analysis
from hrgaming.core.hr_metrics import NOT_ESTIMABLE
from hrgaming.core.r2d import KAPPA, blom_scores, null_floor, r2d_from_d, royston_d

COX_FIT = load_analysis().cox_fit
R2_AT_KAPPA = 1 / (math.pi**2 / 6 + 1)


def _cohort(n=4000, seed=20261022):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    time = rng.exponential(1.0 / np.exp(1.0 * x))
    return x, time, np.ones(n)


def test_blom_scores_use_average_ranks_for_ties():
    """Tied scores share the Blom score of their average rank, (r - 3/8) / (n + 1/4)."""
    got = blom_scores([1.0, 1.0, 2.0])
    assert got[0] == got[1] == pytest.approx(norm.ppf((1.5 - 0.375) / 3.25))
    assert got[2] == pytest.approx(norm.ppf((3 - 0.375) / 3.25))


def test_r2d_formula_limits():
    """R2_D is 0 at D = 0, 1/(1 + pi^2/6) at D = kappa, tends to 1, and ignores sign."""
    assert r2d_from_d(0.0) == 0.0
    assert r2d_from_d(KAPPA) == pytest.approx(R2_AT_KAPPA)
    assert r2d_from_d(50.0) > 0.99
    assert r2d_from_d(-1.3) == r2d_from_d(1.3)


def test_null_floor():
    """The null floor is 1 / (1 + d * pi^2/6) for d events."""
    assert null_floor(34) == pytest.approx(1 / (1 + 34 * math.pi**2 / 6))


def test_recovers_known_effect():
    """A unit log-hazard per SD of a normal score recovers D near kappa and its R2_D."""
    x, time, event = _cohort()
    res = royston_d(x, time, event, cox_fit=COX_FIT)
    assert res["fit_status"] == "ok"
    assert res["D"] == pytest.approx(KAPPA * 1.0, abs=0.12)
    assert res["R2_D"] == pytest.approx(R2_AT_KAPPA, abs=0.03)


def test_monotone_invariance_is_exact():
    """A strictly monotone transform leaves D bitwise unchanged, since only ranks enter."""
    x, time, event = _cohort(n=500)
    a = royston_d(x, time, event, cox_fit=COX_FIT)
    b = royston_d(np.exp(3 * x), time, event, cox_fit=COX_FIT)
    assert a["D"] == b["D"]


def test_sign():
    """Negating the score flips D and signed R2_D but leaves R2_D unchanged."""
    x, time, event = _cohort(n=500)
    a = royston_d(x, time, event, cox_fit=COX_FIT)
    b = royston_d(-x, time, event, cox_fit=COX_FIT)
    assert b["D"] == pytest.approx(-a["D"])
    assert b["signed_R2_D"] == pytest.approx(-a["signed_R2_D"])
    assert b["R2_D"] == pytest.approx(a["R2_D"])
    assert a["signed_R2_D"] == pytest.approx(a["R2_D"])


def test_constant_score():
    """A constant score reports D = R2_D = 0, constant_score, and no fit convergence."""
    _, time, event = _cohort(n=200)
    res = royston_d(np.full(200, 3.0), time, event, cox_fit=COX_FIT)
    assert res["D"] == 0.0
    assert res["R2_D"] == 0.0
    assert res["signed_R2_D"] == 0.0
    assert res["fit_status"] == "constant_score"
    # No Cox model is fitted, so convergence uses the not-run value, not "converged".
    assert res["convergence"] == NOT_ESTIMABLE
    assert res["weak_identification"] is False


def test_too_few_events_is_not_estimable():
    """A frame below the Cox fit's event minimum reports NaN with not_estimable."""
    x, time, _ = _cohort(n=200)
    event = np.zeros(200)
    event[:4] = 1
    res = royston_d(x, time, event, cox_fit=COX_FIT)
    assert math.isnan(res["D"])
    assert math.isnan(res["R2_D"])
    assert res["fit_status"] == "not_estimable"
