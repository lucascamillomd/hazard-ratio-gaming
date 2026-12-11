"""Pickle-safe worker for Extended Data Figure 9 martingale source data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame
from hrgaming.configuration import MartingaleConfig
from hrgaming.core.diagnostics import (
    BOOTSTRAP_CONDITIONING,
    CENTER_DEFINITION,
    COX_REFIT_PER_BOOTSTRAP,
    FAILURE_REASON_COX_FIT_OR_RESIDUAL,
    FAILURE_REASON_NONE,
    MARTINGALE_BIN_COLUMNS,
    MARTINGALE_SMOOTH_COLUMNS,
    MIN_BIN_SIZE,
    interval_definition,
    lowess_delta_basis,
    martingale_source,
)


def _failed_aggregate_rows(
    frame: AnalysisFrame,
    *,
    n_bins: int,
    x_grid_size: int,
    n_boot: int,
    seed: int,
    config: MartingaleConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create fixed-size explicit fit-failure blocks for both aggregate roles."""
    shared = {
        "n": frame.n,
        "n_events": frame.n_events,
        "n_boot": n_boot,
        "seed": seed,
        "status": "fit_failed",
        "failure_reason": FAILURE_REASON_COX_FIT_OR_RESIDUAL,
    }
    bin_row = {column: np.nan for column in MARTINGALE_BIN_COLUMNS}
    bin_row.update(shared)
    smooth_row = {column: np.nan for column in MARTINGALE_SMOOTH_COLUMNS}
    smooth_row.update(shared)
    smooth_row.update(
        {
            "center_definition": CENTER_DEFINITION,
            "interval_definition": interval_definition(config),
            "bootstrap_conditioning": BOOTSTRAP_CONDITIONING,
            "cox_refit_per_bootstrap": COX_REFIT_PER_BOOTSTRAP,
            "lowess_fraction": config.lowess_fraction,
            "lowess_robust_iterations": config.lowess_robust_iterations,
            "lowess_delta_fraction": config.lowess_delta_fraction,
            "lowess_delta_basis": lowess_delta_basis(config),
        }
    )
    return (
        pd.DataFrame([bin_row] * n_bins, columns=MARTINGALE_BIN_COLUMNS),
        pd.DataFrame([smooth_row] * x_grid_size, columns=MARTINGALE_SMOOTH_COLUMNS),
    )


def _audit_bin_geometry(frame: AnalysisFrame, bins: pd.DataFrame, n_bins: int) -> None:
    """Require the configured bin count, the minimum bin size and bins that sum to n.

    The bin score bounds must also be ordered and must not split tied scores.
    """
    if len(bins) != n_bins:
        raise RuntimeError(
            f"martingale frame {frame.dataset}/{frame.clock} must contain exactly {n_bins} bins"
        )
    if bins["n_bin"].lt(MIN_BIN_SIZE).any():
        raise RuntimeError(f"martingale bins violate minimum cell size {MIN_BIN_SIZE}")
    if not np.array_equal(bins["bin_index"].to_numpy(), np.arange(1, len(bins) + 1)):
        raise RuntimeError("martingale bin indices must be unique consecutive integers")
    if not (bins["z_min"].le(bins["z_mean"]).all() and bins["z_mean"].le(bins["z_max"]).all()):
        raise RuntimeError("martingale bin z bounds must contain z_mean")
    if bins["residual_se"].lt(0.0).any():
        raise RuntimeError("martingale residual_se must be nonnegative")
    if len(bins) > 1 and not (bins["z_max"].to_numpy()[:-1] < bins["z_min"].to_numpy()[1:]).all():
        raise RuntimeError("martingale bin score bounds overlap or split ties")
    if int(bins["n_bin"].sum()) != frame.n:
        raise RuntimeError(
            f"martingale bins for {frame.dataset}/{frame.clock} do not sum to frame n"
        )


def _audit_martingale_moments(
    frame: AnalysisFrame, bins: pd.DataFrame, smooth: pd.DataFrame
) -> None:
    """Require centered moments, finite support, and safe display bounds."""
    weights = bins["n_bin"].to_numpy(dtype=float) / frame.n
    z_mean = bins["z_mean"].to_numpy(dtype=float)
    if abs(float(np.dot(weights, z_mean))) > 1e-10:
        raise RuntimeError("martingale weighted standardized z_mean must equal zero")
    second_moment = float(np.dot(weights, z_mean**2))
    if not 0.0 < second_moment <= 1.0 + 1e-10:
        raise RuntimeError("martingale standardized z_mean second moment is invalid")
    residual_mean = bins["residual_mean"].to_numpy(dtype=float)
    if abs(float(np.dot(weights, residual_mean))) > 1e-10:
        raise RuntimeError("martingale weighted residual_mean must equal zero")
    support_bound = np.sqrt(frame.n - 1.0) + 1e-9
    if np.abs(bins[["z_min", "z_max"]].to_numpy(dtype=float)).max() > support_bound:
        raise RuntimeError("martingale standardized score bounds exceed finite support")
    x_grid = smooth["x_grid"].to_numpy(dtype=float)
    if x_grid[0] < bins["z_min"].min() - 1e-10 or x_grid[-1] > bins["z_max"].max() + 1e-10:
        raise RuntimeError("martingale x_grid must lie within standardized score support")
    display_values = np.concatenate(
        (
            residual_mean,
            bins["residual_se"].to_numpy(dtype=float),
            smooth[["center", "low", "high"]].to_numpy(dtype=float).ravel(),
        )
    )
    if np.abs(display_values).max() > 1e6:
        raise RuntimeError("martingale values exceed safe finite display bounds")


def _audit_smooth_geometry(
    frame: AnalysisFrame,
    bins: pd.DataFrame,
    smooth: pd.DataFrame,
    x_grid_size: int,
) -> None:
    """Require ordered smooth intervals on a unique supported grid."""
    if len(smooth) != x_grid_size:
        raise RuntimeError(
            f"martingale smooth for {frame.dataset}/{frame.clock} must have {x_grid_size} rows"
        )
    x_grid = smooth["x_grid"].to_numpy(dtype=float)
    if len(np.unique(x_grid)) != len(x_grid) or not (np.diff(x_grid) > 0.0).all():
        raise RuntimeError("martingale x_grid must be unique and strictly increasing")
    if not (smooth["low"].le(smooth["center"]) & smooth["center"].le(smooth["high"])).all():
        raise RuntimeError("martingale smooth requires low <= center <= high")


def _audit_frame_metadata(
    frame: AnalysisFrame,
    bins: pd.DataFrame,
    smooth: pd.DataFrame,
    n_boot: int,
    seed: int,
    config: MartingaleConfig,
) -> None:
    """Require successful statuses and exact frame and definition metadata."""
    if not (bins["status"].eq("ok").all() and smooth["status"].eq("ok").all()):
        raise RuntimeError(
            f"successful martingale frame {frame.dataset}/{frame.clock} has bad status"
        )
    if not (
        bins["failure_reason"].eq(FAILURE_REASON_NONE).all()
        and smooth["failure_reason"].eq(FAILURE_REASON_NONE).all()
    ):
        raise RuntimeError("successful martingale frame must not declare a failure reason")
    expected_metadata = {
        "n": frame.n,
        "n_events": frame.n_events,
        "n_boot": n_boot,
        "seed": seed,
    }
    for column, expected in expected_metadata.items():
        if not bins[column].eq(expected).all() or not smooth[column].eq(expected).all():
            raise RuntimeError(f"martingale metadata {column} does not match the frame")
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
    for column, expected in definitions.items():
        if not smooth[column].eq(expected).all():
            raise RuntimeError(f"martingale {column} definition does not match the contract")


def _audit_frame_outputs(
    frame: AnalysisFrame,
    bins: pd.DataFrame,
    smooth: pd.DataFrame,
    *,
    n_bins: int,
    x_grid_size: int,
    n_boot: int,
    seed: int,
    config: MartingaleConfig,
) -> None:
    """Require finite, internally consistent aggregates for a successful frame."""
    if bins.empty or smooth.empty:
        raise RuntimeError(f"successful martingale frame {frame.dataset}/{frame.clock} is empty")
    if list(bins.columns) != MARTINGALE_BIN_COLUMNS:
        raise RuntimeError("martingale bin schema does not match the exact contract")
    if list(smooth.columns) != MARTINGALE_SMOOTH_COLUMNS:
        raise RuntimeError("martingale smooth schema does not match the exact contract")

    bin_numeric_columns = [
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
    ]
    smooth_numeric_columns = [
        "x_grid",
        "center",
        "low",
        "high",
        "n",
        "n_events",
        "n_boot",
        "seed",
    ]
    try:
        bins_finite = np.isfinite(bins[bin_numeric_columns].to_numpy(dtype=float)).all()
        smooth_finite = np.isfinite(smooth[smooth_numeric_columns].to_numpy(dtype=float)).all()
    except (TypeError, ValueError) as error:
        raise RuntimeError("martingale successful outputs must contain finite numerics") from error
    if not bins_finite or not smooth_finite:
        raise RuntimeError("martingale successful outputs must contain finite values")

    _audit_bin_geometry(frame, bins, n_bins)
    _audit_smooth_geometry(frame, bins, smooth, x_grid_size)
    _audit_martingale_moments(frame, bins, smooth)
    _audit_frame_metadata(frame, bins, smooth, n_boot, seed, config)


def _build_frame_aggregates(
    payload: tuple[int, AnalysisFrame, int, int, int, int, MartingaleConfig],
    *,
    source=martingale_source,
) -> tuple[int, int, pd.DataFrame, pd.DataFrame]:
    """Build and validate one frame for sequential or process-pool dispatch."""
    frame_index, frame, seed, n_boot, n_bins, x_grid_size, config = payload
    bins, smooth, status = source(
        frame.score,
        frame.time,
        frame.event,
        frame.age,
        n_boot=n_boot,
        seed=seed,
        n_bins=n_bins,
        x_grid_size=x_grid_size,
        config=config,
    )
    if status == "fit_failed":
        bins, smooth = _failed_aggregate_rows(
            frame,
            n_bins=n_bins,
            x_grid_size=x_grid_size,
            n_boot=n_boot,
            seed=seed,
            config=config,
        )
    elif status == "ok":
        _audit_frame_outputs(
            frame,
            bins,
            smooth,
            n_bins=n_bins,
            x_grid_size=x_grid_size,
            n_boot=n_boot,
            seed=seed,
            config=config,
        )
    else:
        raise RuntimeError(
            f"martingale frame {frame.dataset}/{frame.clock} returned unknown status {status!r}"
        )
    return frame_index, seed, bins, smooth
