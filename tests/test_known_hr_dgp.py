"""Known-HR simulation data generation, seeding and truths."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from hrgaming.configuration import load_analysis
from hrgaming.core.robust_hr_transform import robust_transform
from hrgaming.sensitivity.known_hr_dgp import (
    CellTruth,
    SimulationCell,
    compute_truth,
    design_cells,
    replicate_seed,
    simulate_cohort,
    standardized_noise,
    true_percentiles,
    truth_seed,
)

ANALYSIS = load_analysis()
CONFIG = ANALYSIS.known_hr_simulation
ROBUST = ANALYSIS.robust_hr
COX_FIT = ANALYSIS.cox_fit
SMALL = replace(CONFIG, truth_cohort_n=5000)


def _truth(family, true_hr, truth_cohort_n):
    return compute_truth(
        family,
        true_hr,
        config=replace(CONFIG, truth_cohort_n=truth_cohort_n),
        robust_config=ROBUST,
        cox_fit=COX_FIT,
    )


def _large_misspecified_cohort():
    """Return one 200,000-subject misspecified replicate under the small-truth design."""
    cell = SimulationCell("misspecified-n200000-hr1.50", "misspecified", 200_000, 1.5, ())
    return simulate_cohort(cell, 0, _truth("misspecified", 1.5, 5000), config=SMALL)


def test_design_cells_order_and_ids():
    """The ten cells keep the declared order, ids and sweep labels."""
    cells = design_cells(CONFIG)
    assert [cell.cell_id for cell in cells] == [
        "base-n300-hr1.00",
        "base-n300-hr1.25",
        "base-n300-hr1.50",
        "base-n300-hr2.00",
        "base-n300-hr3.00",
        "base-n100-hr1.50",
        "base-n1000-hr1.50",
        "base-n3000-hr1.50",
        "high_collinearity-n300-hr1.50",
        "misspecified-n300-hr1.50",
    ]
    by_id = {cell.cell_id: cell for cell in cells}
    assert by_id["base-n300-hr1.50"].sweeps == ("effect", "size")
    assert by_id["base-n300-hr2.00"].sweeps == ("effect",)
    assert by_id["base-n1000-hr1.50"].sweeps == ("size",)
    assert by_id["misspecified-n300-hr1.50"].sweeps == ("stress",)
    assert by_id["base-n1000-hr1.50"] == SimulationCell(
        "base-n1000-hr1.50", "base", 1000, 1.5, ("size",)
    )


def test_replicate_stream_independent_of_other_cells_and_count():
    """A replicate's data ignore the replicate count and the other cells."""
    variants = (
        SMALL,
        replace(SMALL, replicates=10),
        replace(SMALL, effect_sweep_true_hrs=(*SMALL.effect_sweep_true_hrs, 4.0)),
    )
    cohorts = []
    for config in variants:
        cell = next(c for c in design_cells(config) if c.cell_id == "base-n1000-hr1.50")
        truth = compute_truth("base", 1.5, config=config, robust_config=ROBUST, cox_fit=COX_FIT)
        cohorts.append(simulate_cohort(cell, 7, truth, config=config))
    for cohort in cohorts[1:]:
        for name in ("age", "score", "time", "event"):
            np.testing.assert_array_equal(getattr(cohort, name), getattr(cohorts[0], name))
    cell = next(c for c in design_cells(SMALL) if c.cell_id == "base-n1000-hr1.50")
    other = simulate_cohort(cell, 8, _truth("base", 1.5, 5000), config=SMALL)
    assert not np.array_equal(other.score, cohorts[0].score)
    assert len(cohorts[0].score) == 1000
    assert replicate_seed(cell, 7, SMALL).spawn_key == (1, 7)


def test_truth_shared_across_sizes():
    """The four size cells share one truth stream keyed by family and HR."""
    cells = [cell for cell in design_cells(CONFIG) if "size" in cell.sweeps]
    assert [cell.n for cell in cells] == [300, 100, 1000, 3000]
    assert {(cell.family, cell.true_hr) for cell in cells} == {("base", 1.5)}
    assert len({(cell.family, cell.true_hr) for cell in design_cells(CONFIG)}) == 7
    states = [truth_seed(cell.family, cell.true_hr, CONFIG).generate_state(4) for cell in cells]
    for state in states[1:]:
        np.testing.assert_array_equal(state, states[0])
    resized = replace(CONFIG, size_sweep_ns=(300, 5000), replicates=3)
    np.testing.assert_array_equal(truth_seed("base", 1.5, resized).generate_state(4), states[0])
    replicate_states = {tuple(replicate_seed(c, 0, CONFIG).generate_state(4)) for c in cells}
    assert len(replicate_states) == len(cells)
    assert truth_seed("base", 1.5, CONFIG).spawn_key == (0,)
    assert not np.array_equal(truth_seed("base", 2.0, CONFIG).generate_state(4), states[0])


def test_standard_truth_recovers_beta():
    """The correctly specified standard truth recovers exp(beta)."""
    truth = _truth("base", 2.0, 50_000)
    assert isinstance(truth, CellTruth)
    assert truth.truth_n == 50_000
    assert abs(np.log(truth.standard_hr) - np.log(2.0)) < 3 * truth.standard_se_log
    assert np.isfinite(truth.robust_hr) and np.isfinite(truth.robust_oracle_unclipped_hr)
    assert truth.robust_se_log > 0 and truth.robust_oracle_unclipped_se_log > 0


def test_grid_oracle_matches_estimator():
    """The grid oracle matches the shipped estimator's percentiles."""
    cell = SimulationCell("base-n20000-hr1.50", "base", 20_000, 1.5, ())
    cohort = simulate_cohort(cell, 0, _truth("base", 1.5, 5000), config=SMALL)
    grid, unclipped = true_percentiles(
        "base", cohort.age, cohort.score, config=SMALL, robust_config=ROBUST
    )
    estimated = robust_transform(cohort.score, cohort.age, config=ROBUST) / np.sqrt(12.0) + 0.5
    assert float(np.mean(np.abs(grid - estimated))) < 0.01
    assert grid.min() >= ROBUST.quantile_min and grid.max() <= ROBUST.quantile_max
    assert unclipped.min() < ROBUST.quantile_min and unclipped.max() > ROBUST.quantile_max


def test_event_fraction_and_correlation():
    """Censoring hits the target event fraction; correlations match the spec."""
    base = _truth("base", 1.5, 50_000)
    high = _truth("high_collinearity", 1.5, 50_000)
    for truth in (base, high):
        assert abs(truth.truth_event_fraction - CONFIG.target_event_fraction) < 0.01
        assert truth.censor_time > 0 and truth.sigma_s > 0
    assert abs(base.score_age_correlation - 0.69) < 0.03
    assert abs(high.score_age_correlation - 0.94) < 0.03


def test_misspecified_noise_is_standardized_and_skewed():
    """The misspecified noise is standardized and right-skewed."""
    cohort = _large_misspecified_cohort()
    noise = standardized_noise("misspecified", cohort.age, cohort.score, config=SMALL)
    assert abs(float(np.mean(noise))) < 0.01
    assert abs(float(np.std(noise)) - 1.0) < 0.01
    assert float(stats.skew(noise)) > 1.0
    assert cohort.age.min() >= CONFIG.age_min and cohort.age.max() <= CONFIG.age_max


def test_misspecified_true_percentiles_are_uniform():
    """The misspecified conditional CDF maps scores to uniform percentiles."""
    cohort = _large_misspecified_cohort()
    grid, unclipped = true_percentiles(
        "misspecified", cohort.age, cohort.score, config=SMALL, robust_config=ROBUST
    )
    deciles = np.quantile(unclipped, np.linspace(0.1, 0.9, 9))
    assert np.max(np.abs(deciles - np.linspace(0.1, 0.9, 9))) < 0.005
    inside = (unclipped > ROBUST.quantile_min) & (unclipped < ROBUST.quantile_max)
    assert np.max(np.abs(grid[inside] - unclipped[inside])) < 0.01


def test_truth_rejects_unknown_family_and_mismatched_cell():
    """Unknown families and truths of another cell fail closed."""
    with pytest.raises(ValueError, match="family"):
        truth_seed("nonsense", 1.5, CONFIG)  # ty: ignore[invalid-argument-type]
    truth = _truth("base", 1.5, 5000)
    cell = next(c for c in design_cells(CONFIG) if c.cell_id == "base-n300-hr2.00")
    with pytest.raises(ValueError, match="truth"):
        simulate_cohort(cell, 0, truth, config=SMALL)
