"""Tests for survival diagnostic alignment."""

import signal
import time
from functools import partial

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter
from statsmodels.nonparametric.smoothers_lowess import lowess

from hrgaming.configuration import load_analysis
from hrgaming.core.diagnostics import (
    _lowess_interpolate as _configured_lowess_interpolate,
)
from hrgaming.core.diagnostics import (
    _partition_tie_group_counts,
    aligned_martingale_residuals,
)

_TEST_MARTINGALE = load_analysis().martingale
_lowess_interpolate = partial(_configured_lowess_interpolate, config=_TEST_MARTINGALE)
LOWESS_FRACTION = _TEST_MARTINGALE.lowess_fraction
LOWESS_ROBUST_ITERATIONS = _TEST_MARTINGALE.lowess_robust_iterations
LOWESS_DELTA_FRACTION = _TEST_MARTINGALE.lowess_delta_fraction


def _slow_partition_tie_group_counts(counts, bin_count, minimum_size):
    """Return the exact quadratic-DP answer used as a test oracle."""
    group_count = len(counts)
    prefix = [0]
    for count in counts:
        prefix.append(prefix[-1] + int(count))
    total = prefix[-1]
    costs = [[None] * (group_count + 1) for _ in range(bin_count + 1)]
    previous = [[-1] * (group_count + 1) for _ in range(bin_count + 1)]
    costs[0][0] = 0
    for completed_bins in range(1, bin_count + 1):
        for end_group in range(completed_bins, group_count + 1):
            for start_group in range(completed_bins - 1, end_group):
                prior_cost = costs[completed_bins - 1][start_group]
                if prior_cost is None:
                    continue
                size = prefix[end_group] - prefix[start_group]
                if size < minimum_size:
                    continue
                candidate_cost = prior_cost + (size * bin_count - total) ** 2
                current_cost = costs[completed_bins][end_group]
                if current_cost is None or candidate_cost < current_cost:
                    costs[completed_bins][end_group] = candidate_cost
                    previous[completed_bins][end_group] = start_group
    if costs[bin_count][group_count] is None:
        return None, None

    boundaries = []
    end_group = group_count
    for completed_bins in range(bin_count, 0, -1):
        boundaries.append(end_group)
        end_group = previous[completed_bins][end_group]
    boundaries.reverse()
    return boundaries, costs[bin_count][group_count]


def _partition_cost(counts, boundaries):
    """Calculate the integer imbalance objective for returned boundaries."""
    if boundaries is None:
        return None
    bin_count = len(boundaries)
    prefix = [0]
    for count in counts:
        prefix.append(prefix[-1] + int(count))
    total = prefix[-1]
    starts = [0, *boundaries[:-1]]
    return sum(
        ((prefix[end] - prefix[start]) * bin_count - total) ** 2
        for start, end in zip(starts, boundaries, strict=True)
    )


def _run_within(seconds, call):
    """Return ``call()`` and its elapsed time, interrupting it after ``seconds``."""

    def fail_if_slow(_signal_number, _frame):
        raise TimeoutError(f"call exceeded {seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, fail_if_slow)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    started = time.perf_counter()
    try:
        result = call()
    finally:
        elapsed = time.perf_counter() - started
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
    return result, elapsed


def test_martingale_residuals_are_reindexed_to_input_subjects():
    """Return residuals in the same subject order as the fitted frame."""
    rng = np.random.default_rng(11)
    n = 60
    frame = pd.DataFrame(
        {
            "time": rng.uniform(1.0, 20.0, n),
            "event": (rng.random(n) < 0.7).astype(float),
            "age": rng.normal(65.0, 8.0, n),
        },
        index=[f"subject-{index}" for index in range(n)],
    )
    cph = CoxPHFitter().fit(frame, "time", "event")

    result = aligned_martingale_residuals(cph, frame)
    raw = cph.compute_residuals(frame, kind="martingale")["martingale"]

    assert result.index.equals(frame.index)
    assert np.allclose(result.to_numpy(), raw.reindex(frame.index).to_numpy())


def _direct_delta_lowess_reference(x, y, grid):
    """Evaluate the declared statsmodels LOWESS definition directly."""
    fitted = lowess(
        y,
        x,
        frac=LOWESS_FRACTION,
        it=LOWESS_ROBUST_ITERATIONS,
        delta=LOWESS_DELTA_FRACTION * float(grid[-1] - grid[0]),
        is_sorted=False,
        missing="raise",
        return_sorted=True,
    )
    fitted_x = fitted[:, 0]
    fitted_y = fitted[:, 1]
    interpolation_x, inverse = np.unique(fitted_x, return_inverse=True)
    interpolation_y = np.zeros(len(interpolation_x), dtype=float)
    counts = np.zeros(len(interpolation_x), dtype=int)
    np.add.at(interpolation_y, inverse, fitted_y)
    np.add.at(counts, inverse, 1)
    interpolation_y /= counts
    return np.interp(
        grid,
        interpolation_x,
        interpolation_y,
        left=interpolation_y[0],
        right=interpolation_y[-1],
    )


def _exact_lowess(x, y, grid):
    """Evaluate delta-zero LOWESS with the declared controls on the displayed grid."""
    exact = lowess(
        y,
        x,
        frac=LOWESS_FRACTION,
        it=LOWESS_ROBUST_ITERATIONS,
        delta=0.0,
        is_sorted=False,
        missing="raise",
        return_sorted=True,
    )
    return np.interp(grid, exact[:, 0], exact[:, 1])


def test_mean_lowess_tracks_asymmetric_martingale_like_residuals():
    """Keep legitimate positive event residuals in the conditional-mean trend."""
    # The martingale diagnostic smooths the conditional mean, so event residuals are
    # never robustly downweighted.
    assert LOWESS_ROBUST_ITERATIONS == 0
    rng = np.random.default_rng(51)
    x = np.sort(rng.uniform(-2.0, 2.0, 4_000))
    event_probability = 0.06 + 0.16 / (1.0 + np.exp(-2.0 * x))
    event = rng.random(len(x)) < event_probability
    residual = 0.05 * x - event_probability + event.astype(float)
    grid = np.linspace(np.quantile(x, 0.02), np.quantile(x, 0.98), 80)
    truth = 0.05 * grid

    mean_smooth = _lowess_interpolate(x, residual, grid)
    robust_fitted = lowess(
        residual,
        x,
        frac=LOWESS_FRACTION,
        it=1,
        delta=LOWESS_DELTA_FRACTION * float(grid[-1] - grid[0]),
        is_sorted=True,
        missing="raise",
        return_sorted=True,
    )
    robust_smooth = np.interp(grid, robust_fitted[:, 0], robust_fitted[:, 1])

    mean_rmse = float(np.sqrt(np.mean((mean_smooth - truth) ** 2)))
    robust_rmse = float(np.sqrt(np.mean((robust_smooth - truth) ** 2)))
    assert mean_rmse < 0.02
    assert mean_rmse < robust_rmse / 5.0


def test_lowess_interpolation_matches_declared_statsmodels_delta_reference():
    """Use the public documented delta shortcut without changing other LOWESS controls."""
    rng = np.random.default_rng(812)
    x = np.round(rng.normal(size=600), 2)
    y = np.sin(x) + rng.normal(scale=0.2, size=len(x))
    grid = np.linspace(np.quantile(x, 0.02), np.quantile(x, 0.98), 80)

    assert np.array_equal(
        _lowess_interpolate(x, y, grid),
        _direct_delta_lowess_reference(x, y, grid),
    )


def _smooth_normal_case():
    rng = np.random.default_rng(391)
    x = np.sort(rng.normal(size=2_000))
    return x, np.sin(x) + rng.normal(scale=0.3, size=len(x))


def _outlier_or_skew_case(x):
    rng = np.random.default_rng(142)
    return x, np.sin(2.0 * np.clip(x, -4.0, 4.0)) + rng.normal(scale=0.1, size=len(x))


def _high_frequency_case():
    rng = np.random.default_rng(813)
    x = np.sort(rng.uniform(-3.0, 3.0, size=2_000))
    return x, np.sin(6.0 * x) + rng.normal(scale=0.08, size=len(x))


@pytest.mark.parametrize(
    ("case", "grid_size", "max_error", "rms_error"),
    [
        (_smooth_normal_case, 80, 0.001, 0.00025),
        (
            lambda: _outlier_or_skew_case(
                np.concatenate((np.linspace(-3.0, 3.0, 1_996), [-1_000.0, -400.0, 500.0, 1_200.0]))
            ),
            80,
            0.025,
            0.003,
        ),
        (
            lambda: _outlier_or_skew_case(np.exp(np.linspace(-4.0, 4.0, 2_000))),
            80,
            0.025,
            0.003,
        ),
        (_high_frequency_case, 160, 0.002, 0.0005),
    ],
    ids=("smooth-normal", "extreme-outliers", "strong-right-skew", "higher-frequency-curvature"),
)
def test_lowess_delta_stays_within_fixed_accuracy_envelope(case, grid_size, max_error, rms_error):
    """Bound the central-grid delta shortcut against exact delta-zero LOWESS."""
    x, y = case()
    grid = np.linspace(np.quantile(x, 0.02), np.quantile(x, 0.98), grid_size)

    difference = np.abs(_lowess_interpolate(x, y, grid) - _exact_lowess(x, y, grid))

    assert difference.max() < max_error
    assert np.sqrt(np.mean(difference**2)) < rms_error


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires POSIX interval timers")
def test_lowess_delta_scales_to_thirty_thousand_observations():
    """Keep one NHANES-sized robust smooth practical under the declared shortcut."""
    rng = np.random.default_rng(944)
    x = np.sort(rng.normal(size=30_000))
    y = np.sin(x) + rng.normal(scale=0.2, size=len(x))
    grid = np.linspace(np.quantile(x, 0.02), np.quantile(x, 0.98), 80)

    result, elapsed = _run_within(2.0, lambda: _lowess_interpolate(x, y, grid))

    assert np.isfinite(result).all()
    assert elapsed < 2.0


def test_tie_group_partition_matches_exact_slow_dp_on_random_small_inputs():
    """Preserve feasibility, objective, boundaries, and first-start tie breaks."""
    rng = np.random.default_rng(20260714)
    cases = [
        (rng.integers(1, 12, size=group_count), bin_count, minimum_size)
        for group_count in range(1, 11)
        for bin_count in range(1, 7)
        for minimum_size in range(1, 10)
        for _ in range(3)
    ]

    for counts, bin_count, minimum_size in cases:
        expected_boundaries, expected_cost = _slow_partition_tie_group_counts(
            counts,
            bin_count,
            minimum_size,
        )
        actual_boundaries = _partition_tie_group_counts(counts, bin_count, minimum_size)

        assert actual_boundaries == expected_boundaries, (
            counts.tolist(),
            bin_count,
            minimum_size,
        )
        assert _partition_cost(counts, actual_boundaries) == expected_cost


@pytest.mark.parametrize(
    ("counts", "bin_count", "minimum_size", "expected"),
    [
        (np.array([100, 1]), 2, 5, None),
        (np.ones(8, dtype=int), 3, 2, [2, 5, 8]),
        (
            np.array([2**62, 2**62 - 1, 2**62 - 2, 2**62 - 3], dtype=np.int64),
            2,
            1,
            [2, 4],
        ),
    ],
)
def test_tie_group_partition_handles_edge_feasibility_ties_and_large_counts(
    counts,
    bin_count,
    minimum_size,
    expected,
):
    """Cover infeasibility, leftmost ties, and arithmetic beyond int64."""
    assert _partition_tie_group_counts(counts, bin_count, minimum_size) == expected


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires POSIX interval timers")
def test_tie_group_partition_scales_to_thirty_thousand_unique_scores():
    """Keep exact tie-preserving binning practical for NHANES-sized inputs."""
    counts = np.ones(30_000, dtype=int)

    boundaries, elapsed = _run_within(5.0, lambda: _partition_tie_group_counts(counts, 20, 5))

    assert boundaries == [1_500 * index for index in range(1, 21)]
    assert elapsed < 5.0
