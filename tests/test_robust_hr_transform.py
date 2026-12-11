"""Scientific and numerical contracts for pooled conditional percentiles."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog
from sklearn.linear_model import QuantileRegressor

from hrgaming.configuration import load_analysis
from hrgaming.core.hr_metrics import reference_scale_hr
from hrgaming.core.robust_hr_transform import (
    conditional_percentile_details,
    quadratic_age_design,
    robust_hr,
    robust_transform,
    robust_transform_diagnostics,
    robust_transform_matrix,
)

ANALYSIS = load_analysis()
CONFIG = ANALYSIS.robust_hr


def _frame(n=105):
    rng = np.random.default_rng(8812)
    age = rng.uniform(40, 82, n) + np.arange(n) * 1e-6
    score = 0.006 * (age - 60) ** 2 + rng.normal(0, 1, n)
    time = rng.exponential(4.0 * np.exp(-0.4 * score))
    event = (rng.random(n) < 0.9).astype(float)
    return score, age, time, event


def test_displayed_quantiles_are_actual_fits_and_preserve_transform():
    """Illustration details expose the fitted model, never substitute curves."""
    score, age, _, _ = _frame(39)
    fit = conditional_percentile_details(score, age, config=CONFIG)
    np.testing.assert_array_equal(
        np.sqrt(12) * (fit.percentiles - 0.5), robust_transform(score, age, config=CONFIG)
    )
    design = np.column_stack((age, age**2))
    expected = np.column_stack(
        [
            QuantileRegressor(quantile=tau, alpha=0, solver="highs")
            .fit(design, score)
            .predict(design)
            for tau in fit.levels
        ]
    )
    np.testing.assert_allclose(fit.quantiles, np.sort(expected, axis=1), atol=2e-5)
    assert len(fit.knots) == len(score)
    for values, probabilities in zip(fit.knots, fit.knot_levels, strict=True):
        assert np.all(np.diff(values) > 0)
        assert np.all(np.diff(probabilities) > 0)


def test_quantile_transform_is_bounded_and_keeps_fixed_unit():
    """Percentiles respect configured tails; final score keeps a fixed scale."""
    score, age, _, _ = _frame()
    z = robust_transform(score, age, config=CONFIG)
    diagnostics = robust_transform_diagnostics(score, age, config=CONFIG)
    assert np.isfinite(z).all()
    assert z.min() >= np.sqrt(12) * (CONFIG.quantile_min - 0.5) - 1e-12
    assert z.max() <= np.sqrt(12) * (CONFIG.quantile_max - 0.5) + 1e-12
    assert diagnostics["quantile_count"] == 39
    assert diagnostics["age_basis_degree"] == 2
    assert diagnostics["robust_transform_sd"] == pytest.approx(np.std(z))
    assert not np.isclose(np.std(z), 1.0, rtol=0, atol=1e-3)


def test_positive_scale_and_quadratic_age_shift_are_numerically_invariant():
    """Equivalent score representations preserve the conditional percentile."""
    score, age, _, _ = _frame()
    original = robust_transform(score, age, config=CONFIG)
    shifted = robust_transform(3.5 * score + 2.0 + 0.3 * age + 0.015 * age**2, age, config=CONFIG)
    np.testing.assert_allclose(shifted, original, rtol=0, atol=3e-5)
    matrix = robust_transform_matrix(np.column_stack((score, score * 3.5)), age, config=CONFIG)
    np.testing.assert_allclose(matrix[:, 0], matrix[:, 1], rtol=0, atol=3e-5)


@pytest.mark.parametrize("score_kind", ["constant", "quadratic"])
def test_degenerate_score_has_no_fabricated_hr(score_kind):
    """Pure fitted-age scores have no estimable score coefficient."""
    _, age, time, event = _frame()
    score = np.full(len(age), 3.0) if score_kind == "constant" else 1 + age + 0.02 * age**2
    z = robust_transform(score, age, config=CONFIG)
    np.testing.assert_array_equal(z, np.zeros(len(age)))
    result = robust_hr(score, time, event, age, config=CONFIG, cox_fit=ANALYSIS.cox_fit)
    assert result["status"] == "no_within_age_variation"
    assert result["inference_status"] == "not_applicable"
    assert all(np.isnan(result[key]) for key in ("hr", "ci_low", "ci_high", "p"))


def test_underdetermined_age_design_fails_without_downgrade():
    """A two-age support cannot identify a quadratic age basis."""
    score = np.arange(20.0)
    with pytest.raises(ValueError, match="rank-deficient"):
        robust_transform(score, np.repeat([50.0, 60.0], 10), config=CONFIG)


def test_tied_scores_and_nonunique_quantiles_are_finite():
    """Tied score inversion still returns finite bounded percentiles."""
    _, age, _, _ = _frame(100)
    score = np.repeat([1.0, 2.0, 3.0, 4.0], 25)
    z = robust_transform(score, age, config=CONFIG)
    assert np.isfinite(z).all()
    assert robust_transform_diagnostics(score, age, config=CONFIG)["score_tied_row_fraction"] > 0


def test_dual_lp_matches_primal_check_loss_optimum_including_ties():
    """The fast dual LP solves the same unpenalized objective as primal QR."""
    score, age, _, _ = _frame(80)
    for response in (score, np.round(score, 1)):
        design = quadratic_age_design(age, config=CONFIG)
        residual = response - design @ np.linalg.lstsq(design, response, rcond=None)[0]
        y = residual / np.std(residual)
        for tau in (0.025, 0.5, 0.975):
            dual = linprog(
                -y,
                A_eq=design.T,
                b_eq=(1 - tau) * design.sum(axis=0),
                bounds=(0, 1),
                method="highs",
                options={
                    "dual_feasibility_tolerance": CONFIG.solver_tolerance,
                    "primal_feasibility_tolerance": CONFIG.solver_tolerance,
                },
            )
            assert dual.success
            fit = design @ -dual.eqlin.marginals
            primal_fit = (
                QuantileRegressor(
                    quantile=tau,
                    alpha=0,
                    fit_intercept=False,
                    solver="highs",
                    solver_options={
                        "dual_feasibility_tolerance": CONFIG.solver_tolerance,
                        "primal_feasibility_tolerance": CONFIG.solver_tolerance,
                    },
                )
                .fit(design, y)
                .predict(design)
            )
            loss = np.sum(np.maximum(tau * (y - fit), (tau - 1) * (y - fit)))
            primal_loss = np.sum(np.maximum(tau * (y - primal_fit), (tau - 1) * (y - primal_fit)))
            assert loss == pytest.approx(primal_loss, abs=1e-7)


def test_cox_uses_unstandardized_z_and_quadratic_age():
    """The wrapper matches the direct Cox fit on the generated fixed-unit Z."""
    score, age, time, event = _frame()
    result = robust_hr(score, time, event, age, config=CONFIG, cox_fit=ANALYSIS.cox_fit)
    z = robust_transform(score, age, config=CONFIG)
    design = quadratic_age_design(age, config=CONFIG)
    direct = reference_scale_hr(
        z,
        time,
        event,
        covariates={"age_linear": design[:, 1], "age_quadratic": design[:, 2]},
        cox_fit=ANALYSIS.cox_fit,
    )
    assert result["status"] == direct["status"] == "ok"
    for key in ("beta", "hr", "ci_low", "ci_high", "p"):
        assert result[key] == pytest.approx(direct[key], abs=1e-12)
    assert result["hr"] == pytest.approx(np.exp(result["beta"]))
    assert result["inference_status"] == "working_model_generated_covariate"


@pytest.mark.parametrize(
    "field,value",
    [
        ("age_basis_degree", 1),
        ("age_basis_degree", True),
        ("quantile_count", 2),
        ("quantile_count", 3.5),
        ("quantile_min", 0),
        ("quantile_max", 1),
        ("quantile_min", 0.99),
        ("solver_tolerance", 0),
        ("plateau_tolerance", float("nan")),
        ("degeneracy_tolerance", -1),
    ],
)
def test_invalid_config_rejected(field, value):
    """Direct construction rejects invalid numerical estimator settings."""
    with pytest.raises(ValueError):
        replace(CONFIG, **{field: value})


def test_malformed_inputs_fail_explicitly():
    """Shape and nonfinite violations cannot silently drop subjects."""
    score, age, _, _ = _frame()
    with pytest.raises(ValueError, match="matching"):
        robust_transform(score[:-1], age, config=CONFIG)
    with pytest.raises(ValueError, match="finite"):
        robust_transform(np.where(np.arange(len(score)) == 0, np.nan, score), age, config=CONFIG)
