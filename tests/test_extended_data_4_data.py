"""Injected tests for the six-column HR P-value family."""
# ruff: noqa: D103

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results
from contracts import repository_inventory as inventory
from figure_fixtures import intervals
from statsmodels.stats.multitest import multipletests
from test_main_figure_2_data import robust as primary_robust

from hrgaming.analysis_frames import declared_frame_keys
from hrgaming.figures.atomic_data import read_atomic_figure_payload
from hrgaming.figures.extended_data_figure_4.data import (
    ED4_ADJUSTMENT_POLICY,
    ED4_ESTIMATOR_ORDER,
    ED4_STATE_ORDER,
    ed3_planned_family_n,
    hr_pvalue_matrix,
    hr_value_matrix,
    validate_hr_pvalue_sources,
)
from hrgaming.figures.extended_data_figure_7.data import ED7_INTERVAL_COLUMNS
from hrgaming.figures.extended_data_figure_7.panels import extended_data_7_part_specs
from hrgaming.figures.main_figure_2.data import (
    EFFECTS_COLUMNS,
    ROBUST_COLUMNS,
    validate_robust_source,
)
from hrgaming.paths import FIGURE_DATA


def sources():
    """Build uniform synthetic sources for projection and shape contracts."""
    return intervals(), primary_robust()


@pytest.fixture
def real_sources():
    """Return the real, complete committed standard and robust rows."""
    committed_intervals = pd.concat(
        [
            read_atomic_figure_payload(
                FIGURE_DATA / "extended_data_figure_7" / f"{key}.csv",
                roles={"intervals": ED7_INTERVAL_COLUMNS},
            )["intervals"]
            for key in extended_data_7_part_specs()
        ],
        ignore_index=True,
    )
    committed_diagnostics = read_atomic_figure_payload(
        FIGURE_DATA / "main_figure_2" / "mf2_robust_hr_comparison.csv",
        roles={"effects": EFFECTS_COLUMNS, "robust": ROBUST_COLUMNS},
    )["robust"]
    return committed_intervals, committed_diagnostics


@requires_committed_results
def test_bh_families_are_per_estimator_and_not_pooled(real_sources):
    """Distinct real P values expose a pooled-family BH calculation."""
    result = validate_hr_pvalue_sources(*real_sources)
    finite = result.raw_p.notna().to_numpy()
    pooled = np.full(len(result), np.nan)
    pooled[finite] = multipletests(result.loc[finite, "raw_p"], method="fdr_bh")[1]
    assert np.nanmax(np.abs(result.q_p.to_numpy() - pooled)) > 1e-3
    for estimator in ED4_ESTIMATOR_ORDER:
        rows = result.loc[result.estimator.eq(estimator) & result.raw_p.notna()]
        expected = multipletests(rows.raw_p, method="fdr_bh")[1]
        np.testing.assert_allclose(rows.q_p, expected, rtol=0, atol=1e-14)


@requires_committed_results
def test_cross_source_check_catches_a_disagreement_only_it_can_see(real_sources):
    """Reject estimator arms with different cohort event counts."""
    interval_source, diagnostic_source = real_sources
    dataset, clock = declared_frame_keys()[0]
    mask = diagnostic_source.dataset.eq(dataset) & diagnostic_source.clock.eq(clock)
    diagnostic_source.loc[mask, "n_events"] += 1
    # Each source remains internally valid; the mismatch is only cross-source.
    validate_robust_source(diagnostic_source)
    with pytest.raises(ValueError, match="standard and robust frame metadata"):
        validate_hr_pvalue_sources(interval_source, diagnostic_source)


def test_sources_project_to_two_estimators_by_three_states():
    standard, robust = sources()
    result = validate_hr_pvalue_sources(standard, robust)
    assert len(result) == len(inventory.PUBLICATION_FRAME_KEYS) * 6
    assert tuple(result.estimator.drop_duplicates()) == ED4_ESTIMATOR_ORDER
    assert tuple(result.score_state.drop_duplicates()) == ED4_STATE_ORDER
    observed = result[["dataset", "clock"]].drop_duplicates().itertuples(index=False, name=None)
    assert list(observed) == list(declared_frame_keys())
    assert set(result.loc[result.estimator.eq("robust"), "hr_unit"]) == {
        "fixed_uniform_sd_reference"
    }
    matrix = hr_pvalue_matrix(standard, robust)
    assert matrix.shape == (len(inventory.PUBLICATION_FRAME_KEYS), 12)
    assert list(matrix.columns[-6:]) == [
        ("standard", "original"),
        ("standard", "monotone"),
        ("standard", "age_blend"),
        ("robust", "original"),
        ("robust", "monotone"),
        ("robust", "age_blend"),
    ]
    hr_matrix = hr_value_matrix(standard, robust)
    assert hr_matrix.shape == (len(inventory.PUBLICATION_FRAME_KEYS), 12)
    projected = result.set_index(["dataset", "clock", "estimator", "score_state"])
    first_dataset, first_clock = declared_frame_keys()[0]
    assert (
        hr_matrix.loc[0, ("standard", "original")]
        == projected.loc[(first_dataset, first_clock, "standard", "original"), "hr"]
    )
    assert (
        hr_matrix.loc[0, ("robust", "age_blend")]
        == projected.loc[(first_dataset, first_clock, "robust", "age_blend"), "hr"]
    )


def test_bh_is_recomputed_as_two_complete_estimator_families():
    standard, robust = sources()
    result = validate_hr_pvalue_sources(standard, robust)
    for estimator in ED4_ESTIMATOR_ORDER:
        rows = result.loc[result.estimator.eq(estimator)]
        assert len(rows) == (len(inventory.PUBLICATION_FRAME_KEYS) * 3)
        expected = multipletests(rows.raw_p, method="fdr_bh")[1]
        np.testing.assert_allclose(rows.q_p, expected, rtol=0, atol=1e-14)
        assert set(rows.multiplicity_planned_n) == {len(inventory.PUBLICATION_FRAME_KEYS) * 3}
        assert set(rows.multiplicity_estimable_n) == {len(inventory.PUBLICATION_FRAME_KEYS) * 3}
        assert set(rows.multiplicity_failed_n) == {0}
        assert set(rows.multiplicity_adjustment_policy) == {ED4_ADJUSTMENT_POLICY}


@pytest.mark.parametrize("estimator", ED4_ESTIMATOR_ORDER)
def test_failed_planned_test_stays_in_183_test_family_without_displayed_q(estimator):
    standard, robust = sources()
    standard["p"] = np.linspace(0.0001, 0.9, ed3_planned_family_n())
    robust.loc[:, "robust_p"] = np.linspace(0.0002, 0.95, ed3_planned_family_n())

    if estimator == "standard":
        failed_index = standard.index[0]
        standard.loc[failed_index, ["HR", "CI_low", "CI_high", "p"]] = np.nan
        standard.loc[failed_index, "fit_status"] = "fit_failed"
        standard.loc[failed_index, "fit_error"] = "injected failure"
    else:
        failed_index = robust.index[robust.score_state.eq("monotone")][0]
        robust.loc[
            failed_index,
            ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p", "robust_hr_ratio"],
        ] = np.nan
        robust.loc[failed_index, "robust_fit_status"] = "fit_failed"
        robust.loc[failed_index, "robust_fit_error"] = "injected failure"

    rows = validate_hr_pvalue_sources(standard, robust).loc[lambda x: x.estimator.eq(estimator)]
    failed = rows.loc[rows.fit_status.eq("fit_failed")]
    assert len(rows) == ed3_planned_family_n()
    assert len(failed) == 1
    assert failed.raw_p.isna().all()
    assert failed.q_p.isna().all()
    assert set(failed.fit_error) == {"injected failure"}

    internal_p = rows.raw_p.fillna(1.0).to_numpy()
    expected = multipletests(internal_p, method="fdr_bh")[1]
    estimable = rows.raw_p.notna().to_numpy()
    np.testing.assert_allclose(rows.loc[estimable, "q_p"], expected[estimable], rtol=0, atol=1e-14)
    dropped = multipletests(rows.loc[estimable, "raw_p"], method="fdr_bh")[1]
    assert np.max(np.abs(expected[estimable] - dropped)) > 1e-6
    assert set(rows.multiplicity_planned_n) == {ed3_planned_family_n()}
    assert set(rows.multiplicity_estimable_n) == {ed3_planned_family_n() - 1}
    assert set(rows.multiplicity_failed_n) == {1}
    assert set(rows.multiplicity_adjustment_policy) == {ED4_ADJUSTMENT_POLICY}
    assert (
        rows.multiplicity_planned_n == rows.multiplicity_estimable_n + rows.multiplicity_failed_n
    ).all()
