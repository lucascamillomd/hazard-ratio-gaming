"""The fixed-attack comparison is an exact grid over the declared frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from atomic_fixtures import atomic_role
from conftest import requires_committed_results
from contracts import repository_inventory as inventory
from figure_fixtures import age_residualization_source, intervals
from test_main_figure_2_data import robust as synthetic_robust

from hrgaming.analysis_frames import declared_frame_keys
from hrgaming.figures.estimator_comparison import (
    build_estimator_comparison,
    comparison_frame_keys,
)
from hrgaming.figures.estimator_comparison_panel import validate_comparison_source
from hrgaming.paths import ROOT


def _inputs():
    age = age_residualization_source()
    primary = synthetic_robust()
    standard = intervals().rename(
        columns={
            "method": "attack_method",
            "HR": "hr",
            "CI_low": "ci_low",
            "CI_high": "ci_high",
            "p": "p",
        }
    )
    standard["hr_estimator"] = "cox_newton_raphson"
    standard.loc[standard.score_state.eq("age_blend"), "hr_estimator"] = (
        "analytic_age_blend_reparameterization"
    )
    return age, primary, standard


def _published_comparison() -> pd.DataFrame:
    """Reassemble the two accepted attack panels without internal intermediates."""
    return pd.concat(
        [
            atomic_role(
                "extended_data_figure_6", "edf6_monotone_estimator_comparison", "comparison"
            ),
            atomic_role(
                "extended_data_figure_6", "edf6_age_blend_estimator_comparison", "comparison"
            ),
        ],
        ignore_index=True,
    )


def test_comparison_grid_and_primary_identity():
    """All declared frames retain their exact primary ratios."""
    age, primary, standard = _inputs()
    comparison = build_estimator_comparison(age, primary, standard)
    assert len(comparison) == len(inventory.PUBLICATION_FRAME_KEYS) * 3 * 2
    assert len(comparison) == len(comparison_frame_keys()) * 3 * 2
    assert comparison.duplicated(["dataset", "clock", "score_state", "estimator"]).sum() == 0
    assert set(comparison.estimator) == {
        "standard",
        "residualized",
        "robust",
    }
    assert set(comparison.score_state) == {"monotone", "age_blend"}
    actual = comparison.loc[comparison.estimator.eq("robust")].sort_values(
        ["dataset", "clock", "score_state"]
    )
    compared = set(comparison_frame_keys())
    expected = primary.loc[
        primary.score_state.ne("original")
        & np.array([key in compared for key in zip(primary.dataset, primary.clock, strict=True)])
    ].sort_values(["dataset", "clock", "score_state"])
    np.testing.assert_array_equal(actual.hr_ratio.to_numpy(), expected.robust_hr_ratio.to_numpy())
    validate_comparison_source(comparison)


@requires_committed_results
def test_standard_age_blend_uses_published_analytic_fit():
    """The standard comparator must retain the primary analytic age-blend HR."""
    comparison = _published_comparison()
    standard = pd.read_csv(ROOT / "results/tables/forest_hr_ci.csv")
    row = comparison.loc[
        comparison.dataset.eq("GSE224218")
        & comparison.clock.eq("altumage")
        & comparison.score_state.eq("age_blend")
        & comparison.estimator.eq("standard")
    ].iloc[0]
    published = standard.loc[
        standard.dataset.eq("GSE224218")
        & standard.clock.eq("altumage")
        & standard.score_state.eq("age_blend")
    ].iloc[0]
    assert row.attacked_hr == published.hr
    assert row.attacked_fit_algorithm == "analytic_age_blend_reparameterization"
    assert row.attacked_hr > 1e12


@requires_committed_results
def test_standard_ratios_match_primary_gaming_effects():
    """Every standard ratio uses the same original and attacked HR as Stage 04."""
    comparison = _published_comparison()
    effects = pd.read_csv(ROOT / "results/tables/all_gaming_results.csv")
    current = comparison.loc[comparison.estimator.eq("standard")].copy()
    joined = current.merge(
        effects,
        left_on=["dataset", "modality", "clock", "attack_method", "candidate"],
        right_on=["dataset", "modality", "clock", "method", "attacked_variant"],
        validate="one_to_one",
    )
    # The grid holds both fixed attacks under all three estimators for every
    # in-repository frame, and for an external frame once its delivery includes the
    # age-residualized fits.
    assert len(joined) == 2 * len(comparison_frame_keys())
    assert len(effects) == 2 * len(declared_frame_keys())
    # The comparison panels serialize ratios with 16 significant digits while
    # the Stage 04 table writes shortest round-trip text (0.0031828843220046
    # vs 0.003182884322004666), so the two files agree only to about 1e-13 relative
    # under exact parsing. pandas' default parser hides part of that gap, and
    # hides a different part on Linux than on macOS, so the test checks the
    # identity at the tolerance the ratio check below already uses.
    np.testing.assert_allclose(
        joined.original_hr.to_numpy(), joined.original_HR.to_numpy(), rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        joined.attacked_hr.to_numpy(), joined.attacked_HR.to_numpy(), rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        joined.hr_ratio.to_numpy(),
        joined.attacked_HR.to_numpy() / joined.original_HR.to_numpy(),
        rtol=1e-12,
        atol=0,
    )


def test_comparison_preserves_unavailable_state():
    """Failed primary fits remain visible as unavailable comparisons."""
    age, primary, standard = _inputs()
    mask = primary.score_state.eq("monotone")
    primary.loc[mask, ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_hr_ratio"]] = np.nan
    primary.loc[mask, "robust_fit_status"] = "fit_failed"
    comparison = build_estimator_comparison(age, primary, standard)
    unavailable = comparison.loc[
        comparison.estimator.eq("robust") & comparison.score_state.eq("monotone")
    ]
    assert len(unavailable) == len(inventory.PUBLICATION_FRAME_KEYS)
    assert unavailable.status.eq("unavailable").all()
    assert unavailable.hr_ratio.isna().all()


def test_comparison_rejects_missing_frame():
    """A partial source cannot silently reduce figure coverage."""
    age, primary, standard = _inputs()
    with pytest.raises(ValueError, match="coverage"):
        build_estimator_comparison(age.iloc[1:], primary, standard)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("hr_unit", "per year", "unit"),
        ("age_covariates", "linear age", "covariates"),
        ("n_events", 999999, "sample/event"),
        ("hr_ratio", 999.0, "ratio"),
        ("status", "unavailable", "unavailable"),
    ],
)
def test_comparison_validator_rejects_contract_drift(column, value, message):
    """Figure data fail closed on scientific or population metadata drift."""
    age, primary, standard = _inputs()
    comparison = build_estimator_comparison(age, primary, standard)
    target = comparison.estimator.eq("robust") & comparison.score_state.eq("monotone")
    comparison.loc[target, column] = value
    with pytest.raises(ValueError, match=message):
        validate_comparison_source(comparison)


def test_comparison_cannot_hide_an_available_fit():
    """Availability is derived from both fits, never from its displayed label."""
    comparison = build_estimator_comparison(*_inputs())
    comparison.loc[0, ["status", "hr_ratio"]] = ["unavailable", np.nan]
    with pytest.raises(ValueError, match=r"status|available"):
        validate_comparison_source(comparison)


def test_comparison_rejects_unknown_underlying_status():
    """A made-up failure label cannot excuse missing scientific estimates."""
    comparison = build_estimator_comparison(*_inputs())
    comparison.loc[0, "attacked_fit_status"] = "invented_failure"
    comparison.loc[0, ["attacked_hr", "attacked_ci_low", "attacked_ci_high", "hr_ratio"]] = np.nan
    comparison.loc[0, "status"] = "unavailable"
    with pytest.raises(ValueError, match="fit status"):
        validate_comparison_source(comparison)
