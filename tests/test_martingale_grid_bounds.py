"""The martingale grid-end bounds never reject a grid that real scores produce.

Every expected value here comes from ground truth. The synthetic scores have quantiles
computed with ``numpy.quantile`` exactly as the producer computes them, and the rejected grid
ends are impossible by construction (outside the scores' own range, or forcing more within-bin
variation than standardized scores have).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hrgaming.core.diagnostics import _tie_preserving_bin_assignment
from hrgaming.figures.extended_data_figure_9.grid_bounds import (
    Bins,
    grid_ends_possible,
    quantile_bounds,
    within_bin_ss_available,
    within_bin_ss_required,
)


def _summaries(
    sorted_scores: np.ndarray, assignment: np.ndarray, *, withheld: bool, standardized: bool
) -> Bins:
    labels = np.unique(assignment)
    groups = [sorted_scores[assignment == label] for label in labels]
    return Bins(
        counts=np.array([len(group) for group in groups]),
        means=np.array([float(group.mean()) for group in groups]),
        low=None if withheld else np.array([float(group.min()) for group in groups]),
        high=None if withheld else np.array([float(group.max()) for group in groups]),
        standardized=standardized,
    )


def _random_partition(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return contiguous bins of arbitrary (skewed, possibly single-score) sizes."""
    bins = int(rng.integers(2, min(25, n) + 1))
    cuts = np.sort(rng.choice(np.arange(1, n), size=bins - 1, replace=False))
    return np.repeat(np.arange(bins), np.diff(np.r_[0, cuts, n]))


_GENERATORS = {
    "normal": lambda rng, n: rng.normal(size=n),
    "skewed": lambda rng, n: rng.exponential(size=n) ** 2,
    "heavy_tail": lambda rng, n: rng.standard_cauchy(size=n),
    "lognormal": lambda rng, n: rng.lognormal(sigma=2.0, size=n),
    "heavy_ties": lambda rng, n: rng.integers(0, 4, size=n).astype(float),
    "few_values": lambda rng, n: rng.choice([-1.0, 0.0, 2.5], size=n, p=[0.2, 0.7, 0.1]),
    "close_spacing": lambda rng, n: (
        np.sort(rng.integers(0, max(n // 5, 2), size=n)) + 1e-7 * rng.integers(0, 5, size=n)
    ),
    "tiny_scale": lambda rng, n: 1e3 + 1e-9 * rng.normal(size=n),
    "huge_scale": lambda rng, n: 1e9 * rng.normal(size=n),
    "offset_small_spread": lambda rng, n: 5e5 + rng.uniform(size=n),
}


def _frames(seed: int, count: int):
    rng = np.random.default_rng(seed)
    names = list(_GENERATORS)
    for index in range(count):
        name = names[index % len(names)]
        n = int(rng.choice([12, 25, 60, 100, 333, 1000, 3000]))
        scores = _GENERATORS[name](rng, n)
        standardized = bool(rng.integers(0, 2)) and float(scores.std()) > 0
        if standardized:
            scores = (scores - scores.mean()) / scores.std(ddof=0)
        scores = np.sort(scores)
        if index % 2 == 0 and len(np.unique(scores)) >= 2 and n >= 10:
            assignment, _ = _tie_preserving_bin_assignment(scores, 20)
        else:
            assignment = _random_partition(rng, n)
        probabilities = sorted(rng.uniform(size=2))
        if index % 3 == 0:
            probabilities = [0.02, 0.98]
        yield name, scores, assignment, standardized, probabilities


@pytest.mark.parametrize("seed", range(6))
def test_true_quantile_grids_are_always_accepted(seed: int) -> None:
    """The real grid ends pass on thousands of random and adversarial frames."""
    checked = 0
    for name, scores, assignment, standardized, (low, high) in _frames(seed, 600):
        start, stop = np.quantile(scores, [low, high])
        for withheld in (False, True):
            bins = _summaries(scores, assignment, withheld=withheld, standardized=standardized)
            for value, probability in ((start, low), (stop, high)):
                lower, upper = quantile_bounds(bins, probability)
                assert lower <= value <= upper, (name, withheld, probability, value, lower, upper)
            assert grid_ends_possible(bins, start, stop, low, high), (name, withheld, low, high)
            # The producer's fallback grid at the score extremes is also a true grid.
            assert grid_ends_possible(bins, scores[0], scores[-1], 0.0, 1.0), (name, withheld)
            checked += 1
    assert checked == 1200


def test_closely_spaced_scores_are_accepted() -> None:
    """Accept 100 scores i + j * 1e-7 in 20 bins of five."""
    scores = np.sort(np.array([i + j * 1e-7 for i in range(20) for j in range(5)]))
    z = (scores - scores.mean()) / scores.std(ddof=0)
    assignment, bins_used = _tie_preserving_bin_assignment(z, 20)
    assert bins_used == 20
    start, stop = np.quantile(z, [0.02, 0.98])
    for withheld in (False, True):
        bins = _summaries(z, assignment, withheld=withheld, standardized=True)
        assert grid_ends_possible(bins, start, stop, 0.02, 0.98)


def test_impossible_grid_ends_are_rejected() -> None:
    """Grid ends below the smallest score, or that force too much within-bin variation, fail."""
    rng = np.random.default_rng(7)
    z = np.sort(rng.normal(size=2000))
    z = (z - z.mean()) / z.std(ddof=0)
    assignment, _ = _tie_preserving_bin_assignment(z, 20)
    start, stop = np.quantile(z, [0.02, 0.98])
    published = _summaries(z, assignment, withheld=False, standardized=True)
    withheld = _summaries(z, assignment, withheld=True, standardized=True)
    # A quantile can never lie outside the scores' own range.
    assert not grid_ends_possible(published, z[0] - 1e-3, stop, 0.02, 0.98)
    assert not grid_ends_possible(published, start, z[-1] + 1e-3, 0.02, 0.98)
    # Standardized scores lie within plus or minus sqrt(n - 1).
    support = math.sqrt(len(z) - 1)
    assert not grid_ends_possible(withheld, -support - 1.0, stop, 0.02, 0.98)
    # A start this far below its bin's mean forces more within-bin sum of squares than the
    # standardized frame has in total (n minus the bins' between-bin share).
    available = within_bin_ss_available(withheld)
    first_mean = float(withheld.means[0])
    deep = first_mean - 10.0
    assert sum(within_bin_ss_required(withheld, deep, 0.02).values()) > available
    assert not grid_ends_possible(withheld, deep, stop, 0.02, 0.98)
