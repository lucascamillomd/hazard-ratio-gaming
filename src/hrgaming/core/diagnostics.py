"""BH q-values for displayed p-values and the martingale-residual functional-form diagnostic."""

import warnings
from collections import deque
from collections.abc import Sequence
from decimal import Decimal

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import (
    ConvergenceError,
    ProportionalHazardAssumptionError,
    StatError,
)
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests

from hrgaming.arrays import is_strict_integer
from hrgaming.configuration import MartingaleConfig

MIN_BIN_SIZE = 5
CENTER_DEFINITION = "full_sample_lowess_with_central_grid_delta_interpolation"
BOOTSTRAP_CONDITIONING = "single_fitted_age_only_cox_model"
COX_REFIT_PER_BOOTSTRAP = False
FAILURE_REASON_NONE = "none"


def _percent(value: float, *, scale: int = 1) -> str:
    """Format ``value * scale`` exactly, so distinct settings never share a label.

    The function scales the float's shortest round-trip decimal in decimal arithmetic.
    As a result, 97.5 and 97.50001, or 0.98 and 0.9800001, give different labels, and
    0.02 * 100 gives ``2``.
    """
    exact = (Decimal(repr(float(value))) * scale).normalize()
    return format(exact, "f")


def lowess_delta_basis(config: MartingaleConfig) -> str:
    """Return the LOWESS delta-basis label, the grid span between the configured percentiles."""
    low = _percent(config.grid_probability_min, scale=100)
    high = _percent(config.grid_probability_max, scale=100)
    return f"central_plotting_grid_span_{low}_{high}_percentile"


def interval_definition(config: MartingaleConfig) -> str:
    """Return the band label, a pointwise bootstrap percentile interval with configured bounds."""
    low = _percent(config.bootstrap_interval_min)
    high = _percent(config.bootstrap_interval_max)
    return f"pointwise_pair_bootstrap_percentile_{low}_{high}"


FAILURE_REASON_COX_FIT_OR_RESIDUAL = "cox_fit_or_residual_failure"
_EXPECTED_COX_FAILURES = (
    ConvergenceError,
    ProportionalHazardAssumptionError,
    StatError,
    np.linalg.LinAlgError,
    FloatingPointError,
    OverflowError,
    ZeroDivisionError,
)

MARTINGALE_BIN_COLUMNS = [
    "bin_index",
    "n_bin",
    "z_mean",
    "z_min",
    "z_max",
    "residual_mean",
    "residual_se",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "status",
    "failure_reason",
]
MARTINGALE_SMOOTH_COLUMNS = [
    "x_grid",
    "center",
    "low",
    "high",
    "center_definition",
    "interval_definition",
    "bootstrap_conditioning",
    "cox_refit_per_bootstrap",
    "lowess_fraction",
    "lowess_robust_iterations",
    "lowess_delta_fraction",
    "lowess_delta_basis",
    "n",
    "n_events",
    "n_boot",
    "seed",
    "status",
    "failure_reason",
]


def add_display_family_qvalues(
    frame: pd.DataFrame,
    p_columns: Sequence[str],
) -> pd.DataFrame:
    """Add Benjamini-Hochberg q-values computed over one family that holds every displayed p-value.

    A missing p-value gets a missing q-value and stays out of the family. The
    function does not modify the input frame.

    Args:
        frame: Table containing the displayed p-value columns.
        p_columns: Nonempty unique p-value column names. Names beginning with
            ``ph_`` map to output names beginning with ``q_``.

    Returns:
        pd.DataFrame: A deep copy with one corresponding q-value column per
        p-value column.

    Raises:
        TypeError: If a displayed p-value column is not numeric.
        ValueError: If the column list is empty or repeats a name, a derived
            q-value column name collides with another column, a p-value column is
            missing, or a p-value is infinite or outside the closed unit interval.
    """
    if isinstance(p_columns, (str, bytes)):
        raise ValueError("p_columns must be a nonempty sequence of column names")
    columns = list(p_columns)
    if not columns:
        raise ValueError("p_columns must be nonempty")
    if len(set(columns)) != len(columns):
        raise ValueError("p_columns contains duplicate column names")
    q_columns = [f"q_{column.removeprefix('ph_')}" for column in columns]
    if len(set(q_columns)) != len(q_columns):
        raise ValueError("derived q-value column name collision")
    existing_q_columns = [column for column in q_columns if column in frame.columns]
    if existing_q_columns:
        raise ValueError(f"existing input q-value column collision: {existing_q_columns}")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing p-value columns: {missing}")

    arrays: list[np.ndarray] = []
    for column in columns:
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(
            series.dtype
        ):
            raise TypeError(f"p-value column {column!r} must be numeric")
        values = series.to_numpy(dtype=float, na_value=np.nan)
        invalid_nonfinite = ~np.isfinite(values) & ~np.isnan(values)
        if invalid_nonfinite.any():
            raise ValueError(f"p-value column {column!r} contains infinite values")
        finite = np.isfinite(values)
        if ((values[finite] < 0.0) | (values[finite] > 1.0)).any():
            raise ValueError(f"p-value column {column!r} contains values outside [0, 1]")
        arrays.append(values)

    p_values = np.column_stack(arrays)
    finite_mask = np.isfinite(p_values)
    q_values = np.full(p_values.shape, np.nan, dtype=float)
    if finite_mask.any():
        q_values[finite_mask] = multipletests(
            p_values[finite_mask],
            method="fdr_bh",
        )[1]

    result = frame.copy(deep=True)
    for index, q_column in enumerate(q_columns):
        result[q_column] = q_values[:, index]
    return result


def aligned_martingale_residuals(cph, fit_frame):
    """Return martingale residuals in the input frame's subject order.

    Args:
        cph (lifelines.CoxPHFitter): Fitted Cox model.
        fit_frame (pd.DataFrame): The frame passed to the fit.

    Returns:
        pd.Series: Martingale residuals indexed like ``fit_frame``.
    """
    residuals = cph.compute_residuals(fit_frame, kind="martingale")["martingale"]
    return residuals.reindex(fit_frame.index)


def _numeric_vector(values, name: str) -> np.ndarray:
    """Return a one-dimensional numeric array as float, rejecting non-numeric dtypes."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional numeric vector")
    if not (
        np.issubdtype(array.dtype, np.number)
        or (name == "event" and np.issubdtype(array.dtype, np.bool_))
    ):
        raise TypeError(f"{name} must be numeric")
    return array.astype(float, copy=False)


def _positive_integer(value, name: str, *, minimum: int = 1) -> int:
    """Return an integer control parameter, not a bool, that is at least ``minimum``."""
    if not is_strict_integer(value):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


def _lowess_interpolate(
    x: np.ndarray, y: np.ndarray, grid: np.ndarray, config: MartingaleConfig
) -> np.ndarray:
    """Fit LOWESS with the configured delta, average fits at tied x, and interpolate to the grid."""
    unique_x = np.unique(x)
    if len(unique_x) == 1:
        return np.full(len(grid), float(np.mean(y)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fitted = lowess(
            y,
            x,
            frac=config.lowess_fraction,
            it=config.lowess_robust_iterations,
            delta=config.lowess_delta_fraction * float(grid[-1] - grid[0]),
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
    if not np.isfinite(interpolation_y).all():
        raise RuntimeError("LOWESS produced nonfinite fitted values")
    return np.interp(
        grid,
        interpolation_x,
        interpolation_y,
        left=interpolation_y[0],
        right=interpolation_y[-1],
    )


def _add_hull_line(
    hull: deque[tuple[int, int, int]],
    slope: int,
    intercept: int,
    start_group: int,
) -> None:
    """Add a line of decreasing slope to the convex hull, keeping the earlier start on ties."""
    while hull and hull[-1][0] == slope:
        if hull[-1][1] <= intercept:
            return
        hull.pop()
    while len(hull) >= 2:
        first_slope, first_intercept, _ = hull[-2]
        second_slope, second_intercept, _ = hull[-1]
        if (second_intercept - first_intercept) * (second_slope - slope) < (
            intercept - second_intercept
        ) * (first_slope - second_slope):
            break
        hull.pop()
    hull.append((slope, intercept, start_group))


def _partition_tie_group_counts(
    counts: np.ndarray,
    bin_count: int,
    minimum_size: int,
) -> list[int] | None:
    """Split whole tie groups into ``bin_count`` bins with the least size imbalance.

    The function returns exclusive tie-group boundaries, or ``None`` if no split
    gives every bin at least ``minimum_size`` subjects. A dynamic program
    minimizes the squared deviation of the bin sizes from equal size while keeping
    that privacy floor.
    """
    group_count = len(counts)
    prefix = [0]
    for count in counts:
        prefix.append(prefix[-1] + int(count))
    total = prefix[-1]

    # For a fixed number of completed bins, each transition has the form
    #
    #   prior[i] + (bin_count * (prefix[j] - prefix[i]) - total) ** 2.
    #
    # With x = bin_count * prefix[j] - total, the i-dependent part is a
    # line evaluated at x. Tie-group counts are positive, so both inserted
    # slopes and queried x values are monotone. A deque therefore gives the
    # exact minimum in amortized O(1) time, and the full dynamic program runs in
    # O(bins * groups).
    costs: list[int | None] = [None] * (group_count + 1)
    costs[0] = 0
    previous = [[-1] * (group_count + 1) for _ in range(bin_count + 1)]
    for completed_bins in range(1, bin_count + 1):
        current_costs: list[int | None] = [None] * (group_count + 1)
        hull: deque[tuple[int, int, int]] = deque()
        next_start = completed_bins - 1

        for end_group in range(completed_bins, group_count + 1):
            largest_start_prefix = prefix[end_group] - minimum_size
            while next_start < end_group and prefix[next_start] <= largest_start_prefix:
                prior_cost = costs[next_start]
                if prior_cost is not None:
                    scaled_prefix = bin_count * prefix[next_start]
                    _add_hull_line(
                        hull,
                        -2 * scaled_prefix,
                        prior_cost + scaled_prefix**2,
                        next_start,
                    )
                next_start += 1

            if hull:
                x = bin_count * prefix[end_group] - total
                while len(hull) >= 2 and hull[1][0] * x + hull[1][1] < hull[0][0] * x + hull[0][1]:
                    hull.popleft()
                slope, intercept, start_group = hull[0]
                current_costs[end_group] = x**2 + slope * x + intercept
                previous[completed_bins][end_group] = start_group
        costs = current_costs

    if costs[group_count] is None:
        return None

    boundaries = []
    end_group = group_count
    for completed_bins in range(bin_count, 0, -1):
        boundaries.append(end_group)
        end_group = previous[completed_bins][end_group]
    boundaries.reverse()
    return boundaries


def _tie_preserving_bin_assignment(
    z: np.ndarray,
    requested_bins: int,
) -> tuple[np.ndarray, int]:
    """Assign sorted scores to bins of near-equal size without splitting tied scores.

    The function uses fewer bins than requested when whole tie groups cannot give
    every bin at least :data:`MIN_BIN_SIZE` subjects.
    """
    _, counts = np.unique(z, return_counts=True)
    target_bins = min(requested_bins, len(z) // MIN_BIN_SIZE, len(counts))
    target_bins = max(2, target_bins)
    for actual_bins in range(target_bins, 0, -1):
        boundaries = _partition_tie_group_counts(counts, actual_bins, MIN_BIN_SIZE)
        if boundaries is not None:
            break
    else:
        raise RuntimeError("validated score could not form a privacy-preserving bin")

    group_prefix = np.concatenate(([0], np.cumsum(counts, dtype=int)))
    assignment = np.empty(len(z), dtype=int)
    start_group = 0
    for bin_index, end_group in enumerate(boundaries, start=1):
        assignment[group_prefix[start_group] : group_prefix[end_group]] = bin_index
        start_group = end_group
    return assignment, actual_bins


def _empty_martingale_result() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return empty tables with the output columns, used when the Cox fit or residual fails."""
    return (
        pd.DataFrame(columns=MARTINGALE_BIN_COLUMNS),  # ty: ignore[invalid-argument-type]
        pd.DataFrame(columns=MARTINGALE_SMOOTH_COLUMNS),  # ty: ignore[invalid-argument-type]
        "fit_failed",
    )


def martingale_source(
    score,
    time,
    event,
    age,
    *,
    config: MartingaleConfig,
    n_boot: int,
    seed: int,
    n_bins: int,
    x_grid_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build aggregate martingale-residual bins and a bootstrapped LOWESS band.

    The function standardizes the score over the validated input rows. The
    martingale residuals come from a Cox model with age as the only covariate, so
    the score stays out of the fitted model and the output checks the functional
    form for adding that score. The subject-pair bootstrap conditions on this one
    fitted model and resamples pairs of standardized score and residual without
    refitting the Cox model. The function returns no subject-level values. LOWESS
    uses the configured fraction and robust iteration count. Its delta is
    ``config.lowess_delta_fraction`` times the span of the central plotting grid,
    which runs between the ``config.grid_probability_min`` and
    ``config.grid_probability_max`` quantiles of the standardized score.

    Args:
        score: Candidate score values.
        time: Strictly positive follow-up times.
        event: Binary event indicators.
        age: Chronological-age covariate values.
        config: LOWESS, grid and interval settings from the versioned config.
        n_boot: Number of subject-pair bootstrap smooths, at least 20.
        seed: Nonnegative seed for a local NumPy generator.
        n_bins: Requested number of near-equal-frequency bins, at least two.
            Every output bin holds at least five subjects and tied scores stay
            together, so the function can return fewer bins.
        x_grid_size: Number of grid points between the configured lower and
            upper quantiles of the standardized score.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, str]: Bin summaries, fixed-grid LOWESS
        summaries, and either ``"ok"`` or ``"fit_failed"``. The function returns
        empty tables and ``"fit_failed"`` only when the lifelines Cox fit or the
        residual computation fails.

    Raises:
        TypeError: If an array is not numeric or a control parameter is not an
            integer.
        ValueError: If the arrays differ in length or hold invalid values, or if
            the sample size, event count, number of distinct scores or a control
            parameter is below its minimum.
    """
    n_boot = _positive_integer(n_boot, "n_boot", minimum=20)
    n_bins = _positive_integer(n_bins, "n_bins", minimum=2)
    x_grid_size = _positive_integer(x_grid_size, "x_grid_size", minimum=2)
    if not is_strict_integer(seed):
        raise TypeError("seed must be an integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    vectors = {
        "score": _numeric_vector(score, "score"),
        "time": _numeric_vector(time, "time"),
        "event": _numeric_vector(event, "event"),
        "age": _numeric_vector(age, "age"),
    }
    lengths = {len(vector) for vector in vectors.values()}
    if len(lengths) != 1:
        raise ValueError("score, time, event, and age must have equal length")
    n = lengths.pop()
    if n < 10:
        raise ValueError("martingale diagnostic requires at least 10 observations")
    for name, vector in vectors.items():
        if not np.isfinite(vector).all():
            raise ValueError(f"{name} must contain only finite values")
    if (vectors["time"] <= 0.0).any():
        raise ValueError("time must contain only positive values")
    if not np.isin(vectors["event"], [0.0, 1.0]).all():
        raise ValueError("event must contain only binary 0/1 values")
    n_events = int(vectors["event"].sum())
    if n_events < 5:
        raise ValueError("martingale diagnostic requires at least 5 events")
    if np.unique(vectors["score"]).size < 5:
        raise ValueError("score must contain at least 5 distinct values")

    canonical_order = np.lexsort(
        (
            vectors["age"],
            vectors["event"],
            vectors["time"],
            vectors["score"],
        )
    )
    vectors = {name: vector[canonical_order] for name, vector in vectors.items()}

    score_mean = float(vectors["score"].mean())
    score_sd = float(vectors["score"].std(ddof=0))
    if not np.isfinite(score_sd) or score_sd <= 0.0:
        raise ValueError("score must have positive finite variation")
    z = (vectors["score"] - score_mean) / score_sd

    fit_frame = pd.DataFrame(
        {
            "time": vectors["time"],
            "event": vectors["event"],
            "age": vectors["age"],
        }
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph = CoxPHFitter().fit(fit_frame, "time", "event")
            residuals = aligned_martingale_residuals(cph, fit_frame).to_numpy(dtype=float)
    except _EXPECTED_COX_FAILURES:
        return _empty_martingale_result()
    if len(residuals) != n or not np.isfinite(residuals).all():
        return _empty_martingale_result()

    pair_order = np.lexsort((residuals, z))
    z = z[pair_order]
    residuals = residuals[pair_order]
    bin_assignment, actual_bins = _tie_preserving_bin_assignment(z, n_bins)
    bin_rows = []
    for bin_index in range(1, actual_bins + 1):
        in_bin = bin_assignment == bin_index
        bin_z = z[in_bin]
        bin_residuals = residuals[in_bin]
        n_bin = int(in_bin.sum())
        residual_se = float(bin_residuals.std(ddof=1) / np.sqrt(n_bin)) if n_bin > 1 else 0.0
        bin_rows.append(
            {
                "bin_index": bin_index,
                "n_bin": n_bin,
                "z_mean": float(bin_z.mean()),
                "z_min": float(bin_z.min()),
                "z_max": float(bin_z.max()),
                "residual_mean": float(bin_residuals.mean()),
                "residual_se": residual_se,
                "n": n,
                "n_events": n_events,
                "n_boot": n_boot,
                "seed": seed,
                "status": "ok",
                "failure_reason": FAILURE_REASON_NONE,
            }
        )
    bins = pd.DataFrame(bin_rows, columns=MARTINGALE_BIN_COLUMNS)  # ty: ignore[invalid-argument-type]

    grid_low, grid_high = np.quantile(z, [config.grid_probability_min, config.grid_probability_max])
    if not grid_low < grid_high:
        grid_low, grid_high = float(z.min()), float(z.max())
    x_grid = np.linspace(grid_low, grid_high, x_grid_size)
    center = _lowess_interpolate(z, residuals, x_grid, config)
    rng = np.random.default_rng(seed)
    bootstrap_smooths = np.empty((n_boot, x_grid_size), dtype=float)
    for bootstrap_index in range(n_boot):
        sampled = rng.integers(0, n, size=n)
        bootstrap_smooths[bootstrap_index] = _lowess_interpolate(
            z[sampled],
            residuals[sampled],
            x_grid,
            config,
        )
    low, high = np.percentile(
        bootstrap_smooths, [config.bootstrap_interval_min, config.bootstrap_interval_max], axis=0
    )
    smooth = pd.DataFrame(
        {
            "x_grid": x_grid,
            "center": center,
            "low": low,
            "high": high,
            "center_definition": CENTER_DEFINITION,
            "interval_definition": interval_definition(config),
            "bootstrap_conditioning": BOOTSTRAP_CONDITIONING,
            "cox_refit_per_bootstrap": COX_REFIT_PER_BOOTSTRAP,
            "lowess_fraction": config.lowess_fraction,
            "lowess_robust_iterations": config.lowess_robust_iterations,
            "lowess_delta_fraction": config.lowess_delta_fraction,
            "lowess_delta_basis": lowess_delta_basis(config),
            "n": n,
            "n_events": n_events,
            "n_boot": n_boot,
            "seed": seed,
            "status": "ok",
            "failure_reason": FAILURE_REASON_NONE,
        },
        columns=MARTINGALE_SMOOTH_COLUMNS,  # ty: ignore[invalid-argument-type]
    )
    return bins, smooth, "ok"
