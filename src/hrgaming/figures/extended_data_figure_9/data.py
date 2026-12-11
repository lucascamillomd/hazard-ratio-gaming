"""Strict paired-source validation for Extended Data Figure 9.

These checks run whenever a panel is rendered, independently of ``make verify``, which
compares reproduced outputs and would reproduce a deterministic error unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
    external_frame_keys,
    repository_frame_keys,
)
from hrgaming.configuration import MartingaleConfig
from hrgaming.core.diagnostics import (
    BOOTSTRAP_CONDITIONING,
    CENTER_DEFINITION,
    COX_REFIT_PER_BOOTSTRAP,
    FAILURE_REASON_COX_FIT_OR_RESIDUAL,
    FAILURE_REASON_NONE,
    MIN_BIN_SIZE,
    interval_definition,
    lowess_delta_basis,
)
from hrgaming.external_frames import external_martingale_min_bin_size, external_martingale_seed
from hrgaming.figures.common.validation import (
    finite_real_series,
    integer_series,
    string_columns,
)
from hrgaming.figures.extended_data_figure_9.grid_bounds import (
    Bins,
    grid_ends_possible,
    quantile_bounds,
)

ED9_BIN_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "orientation",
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
)
ED9_SMOOTH_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "orientation",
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
)
ED9_FRAME_METADATA = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "orientation",
    "status",
    "failure_reason",
    "n",
    "n_events",
    "n_boot",
    "seed",
)
ED9_FIT_STATUSES = ("ok", "fit_failed")
_BIN_EVIDENCE_COLUMNS = (
    "bin_index",
    "n_bin",
    "z_mean",
    "z_min",
    "z_max",
    "residual_mean",
    "residual_se",
)
_SMOOTH_EVIDENCE_COLUMNS = ("x_grid", "center", "low", "high")
_SCORE_BOUND_COLUMNS = ("z_min", "z_max")
"""Smallest and largest standardized score in each bin.

These are single participants' values, so an external delivery withholds them and both
columns stay missing in every bin of an external frame.
"""
_INTEGER_COLUMNS = ("n", "n_events", "n_boot", "seed")
# The moment identities below are exact algebra on the producer's reported bins, so only
# floating-point summation order, not estimator noise, limits agreement.
_INVARIANT_TOLERANCE = 1e-10
_MAX_ABS_RESIDUAL_DISPLAY = 1e6


def _real_or_missing(series: pd.Series, name: str) -> pd.Series:
    """Normalize finite real evidence while retaining explicit failed sentinels."""
    try:
        return finite_real_series(series, name, missing=True)
    except ValueError as exc:
        raise ValueError(f"{name} must contain finite real values or missing sentinels") from exc


def _integer(series: pd.Series, name: str, *, positive: bool = False) -> pd.Series:
    try:
        return integer_series(series, name, positive=positive)
    except ValueError as exc:
        qualifier = "positive " if positive else "nonnegative "
        raise ValueError(f"{name} must contain {qualifier}integer values") from exc


def _check_schema(bins: pd.DataFrame, smooths: pd.DataFrame) -> None:
    # Without this check, a non-DataFrame fails later with an unhelpful AttributeError.
    if not isinstance(bins, pd.DataFrame) or not isinstance(smooths, pd.DataFrame):
        raise ValueError("martingale sources must be DataFrames")
    if tuple(bins.columns) != ED9_BIN_COLUMNS:
        raise ValueError("bin source columns must match the exact schema")
    if tuple(smooths.columns) != ED9_SMOOTH_COLUMNS:
        raise ValueError("smooth source columns must match the exact schema")


def _normalize(
    bin_source: pd.DataFrame,
    smooth_source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bins = bin_source.copy(deep=True)
    smooths = smooth_source.copy(deep=True)
    string_columns(
        bins,
        ("dataset", "modality", "clock", "endpoint", "status", "failure_reason"),
        role="bin source",
    )
    string_columns(
        smooths,
        (
            "dataset",
            "modality",
            "clock",
            "endpoint",
            "center_definition",
            "interval_definition",
            "bootstrap_conditioning",
            "lowess_delta_basis",
            "status",
            "failure_reason",
        ),
        role="smooth source",
    )
    # Recompute the modality from the declaration. This catches a mislabelled cohort,
    # which would pool incomparable endpoints.
    modalities = declared_frame_modalities()
    expected_bins = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(bins["dataset"], bins["clock"], strict=True)
    ]
    expected_smooths = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(smooths["dataset"], smooths["clock"], strict=True)
    ]
    if (
        not bins["modality"].eq(expected_bins).all()
        or not smooths["modality"].eq(expected_smooths).all()
    ):
        raise ValueError("modality must match the declared dataset")
    endpoints = declared_dataset_endpoints()
    if (
        not bins["endpoint"].eq(bins["dataset"].map(endpoints)).all()
        or not smooths["endpoint"].eq(smooths["dataset"].map(endpoints)).all()
    ):
        raise ValueError("endpoint must match the declared frame")
    if (
        not bins["status"].isin(ED9_FIT_STATUSES).all()
        or not smooths["status"].isin(ED9_FIT_STATUSES).all()
    ):
        raise ValueError("martingale fit status is invalid")

    bins["orientation"] = finite_real_series(bins["orientation"], "orientation")
    smooths["orientation"] = finite_real_series(smooths["orientation"], "orientation")
    smooths["lowess_fraction"] = finite_real_series(smooths["lowess_fraction"], "lowess_fraction")
    smooths["lowess_robust_iterations"] = _integer(
        smooths["lowess_robust_iterations"],
        "lowess_robust_iterations",
    )
    smooths["lowess_delta_fraction"] = finite_real_series(
        smooths["lowess_delta_fraction"], "lowess_delta_fraction"
    )
    for field in _BIN_EVIDENCE_COLUMNS:
        bins[field] = _real_or_missing(bins[field], field)
    for field in _SMOOTH_EVIDENCE_COLUMNS:
        smooths[field] = _real_or_missing(smooths[field], field)
    for field in _INTEGER_COLUMNS:
        bins[field] = _integer(bins[field], field, positive=field in {"n", "n_boot"})
        smooths[field] = _integer(smooths[field], field, positive=field in {"n", "n_boot"})
    # The 2.5th and 97.5th percentiles are order statistics of the replicates. With fewer
    # than about 20 replicates the band reduces to the two most extreme draws.
    if bins["n_boot"].lt(20).any() or smooths["n_boot"].lt(20).any():
        raise ValueError("n_boot must be at least 20 for percentile bootstrap bands")
    # The producer requires at least 5 events per frame. Apply the same rule to failed frames.
    if bins["n_events"].lt(5).any() or smooths["n_events"].lt(5).any():
        raise ValueError("n_events must be at least 5 for martingale diagnostics")
    # Events are a subset of the sample. This catches a join that multiplied rows.
    if (bins["n_events"] > bins["n"]).any() or (smooths["n_events"] > smooths["n"]).any():
        raise ValueError("n_events must not exceed n")
    if (
        not bins["orientation"].isin((-1.0, 1.0)).all()
        or not smooths["orientation"].isin((-1.0, 1.0)).all()
    ):
        raise ValueError("orientation must be -1 or 1")
    return bins, smooths


def _check_declared_definitions(smooths: pd.DataFrame, config: MartingaleConfig) -> None:
    # Each smooth row restates the settings that define the band. A row that differs from
    # core/diagnostics.py came from a method the legend does not describe.
    definitions = {
        "center_definition": CENTER_DEFINITION,
        "interval_definition": interval_definition(config),
        "bootstrap_conditioning": BOOTSTRAP_CONDITIONING,
        "cox_refit_per_bootstrap": COX_REFIT_PER_BOOTSTRAP,
        "lowess_fraction": config.lowess_fraction,
        "lowess_robust_iterations": config.lowess_robust_iterations,
        "lowess_delta_fraction": config.lowess_delta_fraction,
        "lowess_delta_basis": lowess_delta_basis(config),
    }
    for field, expected in definitions.items():
        # The `type(value) is type(expected)` test is needed because
        # cox_refit_per_bootstrap is False and 0 == False, so plain equality would accept
        # an integer 0. The lambda runs within this iteration, so the loop variable is
        # safe to capture.
        if (
            not smooths[field]
            .map(lambda value: type(value) is type(expected) and value == expected)  # noqa: B023
            .all()
        ):
            raise ValueError(f"{field} must match the declared diagnostic definition")


def _withholds_bounds(frame_key: tuple[str, str]) -> bool:
    """Return whether a frame is external, so its bin score bounds are withheld."""
    return frame_key in external_frame_keys()


def _bin_floor(frame_key: tuple[str, str]) -> int:
    """Return a frame's smallest permitted bin size, the provider's declared floor if external."""
    declared = external_martingale_min_bin_size(frame_key)
    return MIN_BIN_SIZE if declared is None else max(MIN_BIN_SIZE, declared)


def _check_frame_fit_state(
    bin_frame: pd.DataFrame, smooth_frame: pd.DataFrame, *, withheld: bool = False
) -> bool:
    """Require one status across a frame's paired blocks and return whether it is estimable.

    ``withheld`` marks an external frame: its bin score bounds must be missing in every
    bin and are excluded from the evidence that must be finite.
    """
    if withheld and bin_frame[list(_SCORE_BOUND_COLUMNS)].notna().any(axis=None):
        raise ValueError("an external frame's withheld bin score bounds must be missing")
    bin_evidence = [
        column
        for column in _BIN_EVIDENCE_COLUMNS
        if not (withheld and column in _SCORE_BOUND_COLUMNS)
    ]
    bin_statuses = tuple(pd.unique(bin_frame["status"]))
    smooth_statuses = tuple(pd.unique(smooth_frame["status"]))
    # A frame is fit as a whole, so its bins and smooth rows share one outcome.
    if len(bin_statuses) != 1 or bin_statuses != smooth_statuses:
        raise ValueError("paired frame status blocks must be exact and coherent")
    bin_reasons = tuple(pd.unique(bin_frame["failure_reason"]))
    smooth_reasons = tuple(pd.unique(smooth_frame["failure_reason"]))
    expected_reason = (
        FAILURE_REASON_COX_FIT_OR_RESIDUAL
        if bin_statuses[0] == "fit_failed"
        else FAILURE_REASON_NONE
    )
    if bin_reasons != (expected_reason,) or smooth_reasons != (expected_reason,):
        raise ValueError("failure_reason must match the coherent frame status")
    if bin_statuses[0] == "fit_failed":
        # This catches a producer that swallowed an exception and emitted evidence anyway.
        # A stale band on a failed frame would plot as a real diagnostic.
        if (
            not bin_frame[bin_evidence].isna().all().all()
            or not smooth_frame[list(_SMOOTH_EVIDENCE_COLUMNS)].isna().all().all()
        ):
            raise ValueError("failed frame evidence fields must be missing sentinels")
        return False
    if (
        bin_frame[bin_evidence].isna().any().any()
        or smooth_frame[list(_SMOOTH_EVIDENCE_COLUMNS)].isna().any().any()
    ):
        raise ValueError("successful frame evidence must be finite")
    return True


def _check_bin_partition(
    bin_frame: pd.DataFrame,
    config: MartingaleConfig,
    *,
    withheld: bool = False,
    min_bin_size: int = MIN_BIN_SIZE,
) -> None:
    bin_index = bin_frame["bin_index"].to_numpy(float)
    n_bin = bin_frame["n_bin"].to_numpy(float)
    if not np.equal(bin_index, np.floor(bin_index)).all() or not np.array_equal(
        bin_index.astype(int), np.arange(1, config.n_bins + 1)
    ):
        raise ValueError("bin_index must be the exact ordered sequence 1 through 20")
    # This is a disclosure floor, because a bin of one publishes one participant's score
    # and residual. External frames use the provider's larger floor
    # (config/external_frames.yaml).
    if not np.equal(n_bin, np.floor(n_bin)).all() or (n_bin < min_bin_size).any():
        raise ValueError(f"n_bin must contain integers of at least {min_bin_size}")
    # The bins must partition the frame. This catches bins built on a filtered subset
    # while n still reports the whole cohort, which would reweight every moment identity
    # below.
    if int(n_bin.sum()) != int(bin_frame["n"].iloc[0]):
        raise ValueError("n_bin must sum to frame n")
    z_mean = bin_frame["z_mean"].to_numpy(float)
    support_bound = math.sqrt(float(bin_frame["n"].iloc[0]) - 1.0) + 1e-9
    if withheld:
        # Without the bounds, ordered bins still have strictly increasing means within
        # the finite support.
        if not (np.diff(z_mean) > 0).all() or np.abs(z_mean).max() > support_bound:
            raise ValueError("bin score means must increase within their finite support")
        return
    z_min = bin_frame["z_min"].to_numpy(float)
    z_max = bin_frame["z_max"].to_numpy(float)
    if not (z_min <= z_mean).all() or not (z_mean <= z_max).all():
        raise ValueError("z_mean must lie within each bin's score bounds")
    # Overlap would count a participant twice; strictness also makes z_mean strictly
    # increasing, which the second-moment lower bound below relies on.
    if not (z_max[:-1] < z_min[1:]).all():
        raise ValueError("bin score bounds must be ordered and nonoverlapping")
    # A z standardized over n values has |z| <= sqrt(n - 1). A value beyond that means
    # the standardization used the wrong denominator or never ran.
    if np.abs(np.concatenate((z_min, z_max))).max() > support_bound:
        raise ValueError("standardized score bounds exceed their finite support")


def _check_bin_moment_identities(bin_frame: pd.DataFrame) -> None:
    """Recompute the frame's moments from its own bin summaries and check them."""
    # This is the main check. Each identity is rebuilt from n_bin and the reported bin
    # means, independently of how core/diagnostics.py formed them. Each is exact algebra
    # rather than an estimate, so the tolerance is 1e-10.
    #
    # The identities must be weighted by bin size. The bins from core/diagnostics.py are
    # nearly but not exactly equal in size (they respect tie groups and MIN_BIN_SIZE), so
    # an unweighted mean of means is off by about 2e-2. That error looks plausible and is
    # deterministic, so make verify would reproduce it unchanged.
    n_bin = bin_frame["n_bin"].to_numpy(float)
    weights = n_bin / n_bin.sum()
    z_mean = bin_frame["z_mean"].to_numpy(float)
    # z is standardized over the frame, so its grand mean is 0 by construction and the
    # bin means must reproduce it. This catches a z centred on the wrong subset.
    if abs(float(np.dot(weights, z_mean))) > _INVARIANT_TOLERANCE:
        raise ValueError("weighted standardized z_mean must equal zero")
    # By the law of total variance, total variance is between-bin plus within-bin
    # variance. A standardized z has total variance 1, so sum(w * z_mean^2) cannot exceed
    # 1 for any correctly standardized score. This catches a z scaled by the wrong SD. The
    # sum cannot be 0 either, because the bins are strictly ordered with weighted mean 0.
    # Twenty quantile bins leave only about 1-10% of the variance within bins, so real
    # data falls just under 1.
    second_moment = float(np.dot(weights, z_mean**2))
    if not 0.0 < second_moment <= 1.0 + _INVARIANT_TOLERANCE:
        raise ValueError("weighted standardized z_mean second moment is invalid")
    # Martingale residuals from a fitted Cox model sum to zero. This follows from the
    # first-order condition of the partial likelihood, not from these data. A nonzero
    # total means the residuals came from a different model or from an unconverged fit.
    # The ED9 panels depend on this, because the smooth is read as a departure from zero.
    residual_mean = bin_frame["residual_mean"].to_numpy(float)
    if abs(float(np.dot(weights, residual_mean))) > _INVARIANT_TOLERANCE:
        raise ValueError("weighted martingale residual_mean must equal zero")


def _check_display_bounds(bin_frame: pd.DataFrame, smooth_frame: pd.DataFrame) -> None:
    residual_fields = np.concatenate(
        (
            bin_frame["residual_mean"].to_numpy(float),
            bin_frame["residual_se"].to_numpy(float),
            smooth_frame[["center", "low", "high"]].to_numpy(float).ravel(),
        )
    )
    # Finite but huge values pass every check above and then collapse the plotted axis
    # onto one line. This catches an SE from a singular fit.
    if np.abs(residual_fields).max() > _MAX_ABS_RESIDUAL_DISPLAY:
        raise ValueError("martingale display values exceed safe finite bounds")
    # This catches a variance computed as a difference of means and left unsquared.
    if (bin_frame["residual_se"] < 0).any():
        raise ValueError("residual_se must be nonnegative")


def _check_smooth_geometry(
    bin_frame: pd.DataFrame, smooth_frame: pd.DataFrame, *, withheld: bool = False
) -> None:
    # A repeated or backwards grid point folds the ribbon back over itself.
    if not (np.diff(smooth_frame["x_grid"].to_numpy(float)) > 0).all():
        raise ValueError("x_grid must be unique and strictly increasing within each frame")
    x_grid = smooth_frame["x_grid"].to_numpy(float)
    if not np.allclose(x_grid, np.linspace(x_grid[0], x_grid[-1], len(x_grid)), rtol=0, atol=1e-10):
        raise ValueError("smooth x_grid must be an equidistant declared grid")
    if not (
        smooth_frame["low"].le(smooth_frame["center"])
        & smooth_frame["center"].le(smooth_frame["high"])
    ).all():
        raise ValueError("smooth rows require low <= center <= high")
    if withheld:
        # Without the bin score bounds there is nothing to check the grid range against.
        return
    # A grid that runs past the observed score range would plot LOWESS extrapolation as
    # if it were fitted.
    z_min = bin_frame["z_min"].to_numpy(float)
    z_max = bin_frame["z_max"].to_numpy(float)
    x_grid = smooth_frame["x_grid"].to_numpy(float)
    if (
        x_grid[0] < z_min.min() - _INVARIANT_TOLERANCE
        or x_grid[-1] > z_max.max() + _INVARIANT_TOLERANCE
    ):
        raise ValueError("smooth x_grid must lie within standardized score support")


def _frame_bins(bin_frame: pd.DataFrame, *, withheld: bool) -> Bins:
    """Return one frame's bin summaries for the grid-bound checks."""
    return Bins(
        counts=bin_frame["n_bin"].to_numpy(dtype=float).astype(int),
        means=bin_frame["z_mean"].to_numpy(dtype=float),
        low=None if withheld else bin_frame["z_min"].to_numpy(dtype=float),
        high=None if withheld else bin_frame["z_max"].to_numpy(dtype=float),
        standardized=True,
    )


def _quantile_bracket(
    bin_frame: pd.DataFrame, probability: float, *, withheld: bool
) -> tuple[float, float]:
    """Return provably valid bounds on the score quantile at ``probability``.

    See :func:`hrgaming.figures.extended_data_figure_9.grid_bounds.quantile_bounds`.
    """
    return quantile_bounds(_frame_bins(bin_frame, withheld=withheld), probability)


def _check_grid_against_bins(
    bin_frame: pd.DataFrame,
    smooth_frame: pd.DataFrame,
    config: MartingaleConfig,
    *,
    withheld: bool = False,
) -> None:
    """Require the smooth grid ends to be possible quantiles of the frame's scores.

    The producer sets the grid ends at the configured grid probabilities, or at the score
    extremes when those two quantiles coincide. Each end must lie within the closed-form
    bounds the bins imply, and together they must not force more within-bin sum of squares
    than the standardized frame has (:mod:`~hrgaming.figures.extended_data_figure_9.grid_bounds`).
    The extremes are accepted only if the bounds let the configured quantiles coincide. The
    checks are sound: a grid computed from any scores consistent with the bins passes.
    """
    values = smooth_frame[list(_SMOOTH_EVIDENCE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("smooth grid, center and band must be finite")
    x_grid = smooth_frame["x_grid"].to_numpy(dtype=float)
    bins = _frame_bins(bin_frame, withheld=withheld)
    low, high = config.grid_probability_min, config.grid_probability_max
    configured = grid_ends_possible(bins, x_grid[0], x_grid[-1], low, high)
    may_coincide = quantile_bounds(bins, high)[0] <= quantile_bounds(bins, low)[1]
    extremes = may_coincide and grid_ends_possible(bins, x_grid[0], x_grid[-1], 0.0, 1.0)
    if not configured and not extremes:
        raise ValueError(
            "smooth x_grid ends must be the configured score quantiles implied by the bins"
        )


def _check_frame_seed(
    bin_frame: pd.DataFrame,
    smooth_frame: pd.DataFrame,
    config: MartingaleConfig,
    frame_key: tuple[str, str],
) -> None:
    """Require the frame's reported bootstrap seed to be its declared one.

    In-repository frame k (in repository order) uses ``base_seed + k``; an external frame
    uses the provider's seed declared in ``config/external_frames.yaml``. A reported seed is
    metadata: it is checked against the declaration, which does not prove the draws.
    """
    repository = repository_frame_keys()
    if frame_key in repository:
        expected = config.base_seed + repository.index(frame_key)
    else:
        declared = external_martingale_seed(frame_key)
        if declared is None:
            raise ValueError(f"martingale frame {frame_key} has no declared bootstrap seed")
        expected = declared
    if not bin_frame["seed"].eq(expected).all() or not smooth_frame["seed"].eq(expected).all():
        raise ValueError(
            f"martingale frame {frame_key} reports seed other than its declared {expected}"
        )


def _check_paired_metadata(bins: pd.DataFrame, smooths: pd.DataFrame) -> None:
    # Bins and smooths are two views of one fit, so their per-frame metadata must be the
    # same table. Extra distinct rows mean the metadata varies within a frame. A mismatch
    # between the two roles means the bins and the band came from different cohorts.
    expected_frames = len(declared_frame_keys())
    bin_metadata = bins[list(ED9_FRAME_METADATA)].drop_duplicates().reset_index(drop=True)
    smooth_metadata = smooths[list(ED9_FRAME_METADATA)].drop_duplicates().reset_index(drop=True)
    if (
        len(bin_metadata) != expected_frames
        or len(smooth_metadata) != expected_frames
        or not bin_metadata.equals(smooth_metadata)
    ):
        raise ValueError("paired martingale frame metadata must match exactly")
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        expected = {clock for cohort, clock in declared_frame_keys() if cohort == dataset}
        tcga = bin_metadata.loc[bin_metadata["dataset"].eq(dataset)]
        if set(tcga["clock"]) != expected or any(
            tcga[column].nunique(dropna=False) != 1 for column in ("n", "n_events")
        ):
            raise ValueError(f"{dataset} martingale frames must share one patient and event count")


def _order_frames(frame: pd.DataFrame, role: str, within: str) -> pd.DataFrame:
    observed = tuple(
        frame[["dataset", "clock"]].drop_duplicates().itertuples(index=False, name=None)
    )
    expected_keys = declared_frame_keys()
    if set(observed) != set(expected_keys):
        raise ValueError(f"{role} frame inventory must match the exact declared keys")
    order = {key: index for index, key in enumerate(expected_keys)}
    frame = frame.assign(
        _frame_order=[
            order[(dataset, clock)]
            for dataset, clock in frame[["dataset", "clock"]].itertuples(index=False, name=None)
        ]
    )
    return (
        frame.sort_values(["_frame_order", within], kind="mergesort")
        .drop(columns="_frame_order")
        .reset_index(drop=True)
    )


def validate_martingale_sources(
    bins: pd.DataFrame,
    smooths: pd.DataFrame,
    config: MartingaleConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return validated copies of the paired sources in canonical order.

    Args:
        bins: The raw martingale bin-summary source table.
        smooths: The raw martingale LOWESS smooth source table.
        config: Declared smoother and grid settings.

    Returns:
        The validated pair, ordered by declared frame and then by bin_index or x_grid.

    Raises:
        ValueError: If any schema, definition, moment, geometry, or coverage contract
            is violated.
    """
    _check_schema(bins, smooths)
    bins, smooths = _normalize(bins, smooths)
    _check_declared_definitions(smooths, config)
    bins = _order_frames(bins, "bin source", "bin_index")
    smooths = _order_frames(smooths, "smooth source", "x_grid")
    # Coverage is checked against declared_frame_keys() and a fixed block size per frame,
    # not a hardcoded row total. Together they imply the row totals, so an expanded
    # declaration passes instead of failing.
    bin_groups = bins.groupby(["dataset", "clock"], sort=False)
    smooth_groups = smooths.groupby(["dataset", "clock"], sort=False)
    if not bin_groups.size().eq(config.n_bins).all():
        raise ValueError("each martingale frame must contain the configured bin count")
    if not smooth_groups.size().eq(config.x_grid_size).all():
        raise ValueError("each martingale frame must contain the configured smooth grid size")
    if not bins["n_boot"].eq(config.n_boot).all() or not smooths["n_boot"].eq(config.n_boot).all():
        raise ValueError("martingale bootstrap count differs from configuration")
    for frame_key in declared_frame_keys():
        bin_frame = bin_groups.get_group(frame_key)
        smooth_frame = smooth_groups.get_group(frame_key)
        _check_frame_seed(bin_frame, smooth_frame, config, frame_key)
        withheld = _withholds_bounds(frame_key)
        # A failed frame holds only missing sentinels, so every check below would read NaN.
        if not _check_frame_fit_state(bin_frame, smooth_frame, withheld=withheld):
            continue
        _check_bin_partition(
            bin_frame, config, withheld=withheld, min_bin_size=_bin_floor(frame_key)
        )
        # This runs after _check_bin_partition. The identities are weighted by n_bin and
        # stated over the whole cohort, so they mean something only once the bins are
        # known to partition it exactly.
        _check_bin_moment_identities(bin_frame)
        _check_display_bounds(bin_frame, smooth_frame)
        _check_smooth_geometry(bin_frame, smooth_frame, withheld=withheld)
        _check_grid_against_bins(bin_frame, smooth_frame, config, withheld=withheld)
    _check_paired_metadata(bins, smooths)
    return bins, smooths


def validate_martingale_panel_sources(
    bins: pd.DataFrame,
    smooths: pd.DataFrame,
    config: MartingaleConfig,
    *,
    frame_key: tuple[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate one paired atomic diagnostic with the shared scientific checks."""
    _check_schema(bins, smooths)
    bins, smooths = _normalize(bins, smooths)
    _check_declared_definitions(smooths, config)
    if frame_key not in declared_frame_keys():
        raise ValueError("atomic martingale panel has an undeclared frame")
    for name, rows, size in (
        ("bins", bins, config.n_bins),
        ("smooths", smooths, config.x_grid_size),
    ):
        if len(rows) != size or set(
            rows[["dataset", "clock"]].itertuples(index=False, name=None)
        ) != {frame_key}:
            raise ValueError(f"atomic martingale {name} have incomplete frame coverage")
    bins = bins.sort_values("bin_index", kind="mergesort").reset_index(drop=True)
    smooths = smooths.sort_values("x_grid", kind="mergesort").reset_index(drop=True)
    bin_metadata = bins[list(ED9_FRAME_METADATA)].drop_duplicates().reset_index(drop=True)
    smooth_metadata = smooths[list(ED9_FRAME_METADATA)].drop_duplicates().reset_index(drop=True)
    if len(bin_metadata) != 1 or not bin_metadata.equals(smooth_metadata):
        raise ValueError("paired atomic martingale frame metadata must match exactly")
    if not bins.n_boot.eq(config.n_boot).all() or not smooths.n_boot.eq(config.n_boot).all():
        raise ValueError("atomic martingale bootstrap count differs from configuration")
    withheld = _withholds_bounds(frame_key)
    _check_frame_seed(bins, smooths, config, frame_key)
    _check_frame_fit_state(bins, smooths, withheld=withheld)
    if bin_metadata.status.iat[0] == "ok":
        _check_bin_partition(bins, config, withheld=withheld, min_bin_size=_bin_floor(frame_key))
        _check_bin_moment_identities(bins)
        _check_display_bounds(bins, smooths)
        _check_smooth_geometry(bins, smooths, withheld=withheld)
        _check_grid_against_bins(bins, smooths, config, withheld=withheld)
    return bins, smooths


__all__ = [
    "ED9_BIN_COLUMNS",
    "ED9_FIT_STATUSES",
    "ED9_FRAME_METADATA",
    "ED9_SMOOTH_COLUMNS",
    "validate_martingale_panel_sources",
    "validate_martingale_sources",
]
