"""Estimate and summarize the known-HR simulation across three fixed score states.

Log-scale summaries use the fitted coefficient because the age-blend HR can
exceed double precision.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, fields
from itertools import product
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from hrgaming.configuration import (
    AnalysisConfig,
    CoxFitConfig,
    CoxFitRung,
    FixedAttacksConfig,
    KnownHrSimulationConfig,
    RobustHrConfig,
)
from hrgaming.core.gaming_methods import age_blend_hr, apply_fixed_attacks
from hrgaming.core.hr_metrics import (
    FIT_FAILED,
    NONESTIMABLE,
    REPORTABLE_FINITE_FIT_STATUSES,
    WEAKLY_IDENTIFIED,
    standardized_hr,
)
from hrgaming.core.robust_hr_transform import robust_hr
from hrgaming.sensitivity.known_hr_dgp import (
    CellTruth,
    Cohort,
    Family,
    SimulationCell,
    compute_truth,
    design_cells,
    simulate_cohort,
)

STATES = ("original", "monotone", "age_blend")
ESTIMATORS = ("standard", "robust")
SOLVER_ERROR = "solver_error"
CHUNK_SIZE = 25
_THREAD_VARIABLES: tuple[str, ...] = tuple(
    "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS "
    "NUMEXPR_NUM_THREADS".split()
)
_TRUTH_FIELDS = tuple(f.name for f in fields(CellTruth) if f.name not in {"family", "true_hr"})
_DESIGN_COLUMNS: tuple[str, ...] = ("cell_id", "family", "n", "true_hr")
TRUTH_COLUMNS: tuple[str, ...] = (*_DESIGN_COLUMNS, "sweeps", *_TRUTH_FIELDS)
_ESTIMATE_COLUMNS: tuple[str, ...] = ("hr", "beta", "se", "ci_low", "ci_high", "p")
REPLICATE_COLUMNS: tuple[str, ...] = (
    *_DESIGN_COLUMNS,
    *"replicate score_state estimator".split(),
    *_ESTIMATE_COLUMNS,
    *"n_events fit_status error score_kurtosis max_abs_standardized_score".split(),
)
_COUNT_COLUMNS: tuple[str, ...] = tuple(
    "n_replicates n_estimable n_weakly_identified n_nonestimable n_fit_failed "
    "n_solver_error".split()
)
_TRUTH_METRIC_COLUMNS: tuple[str, ...] = tuple(
    "median_log_bias mean_log_bias mean_log_bias_mc_se empirical_sd_log rmse_log "
    "coverage coverage_ci_low coverage_ci_high".split()
)
_PAIRED_COLUMNS: tuple[str, ...] = tuple(
    "n_paired median_paired_log_ratio paired_log_ratio_q025 paired_log_ratio_q975 "
    "sign_flip_rate".split()
)
_HR_COLUMNS = ("median_hr", "hr_q025", "hr_q975")
_REJECTION_COLUMNS = ("rejection_rate", "rejection_ci_low", "rejection_ci_high")
SUMMARY_COLUMNS: tuple[str, ...] = (
    *_DESIGN_COLUMNS,
    *"sweeps score_state estimator truth_hr truth_se_log".split(),
    *_COUNT_COLUMNS,
    *_HR_COLUMNS,
    *_TRUTH_METRIC_COLUMNS,
    *_REJECTION_COLUMNS,
    *_PAIRED_COLUMNS,
    *"median_score_kurtosis median_max_abs_standardized_score".split(),
)
_TRUTH_KEYS = {
    "standard": ("standard_hr", "standard_se_log"),
    "robust": ("robust_hr", "robust_se_log"),
}


@dataclass(frozen=True)
class _Settings:
    """Picklable settings for the workers, which rebuild the Cox ladder's read-only maps."""

    simulation: KnownHrSimulationConfig
    fixed_attacks: FixedAttacksConfig
    robust_hr: RobustHrConfig
    cox_fit: CoxFitConfig

    def __reduce__(self):
        rungs = tuple(
            (rung.name, None if rung.fit_options is None else dict(rung.fit_options))
            for rung in self.cox_fit.rungs
        )
        return (_rebuild_settings, (self.simulation, self.fixed_attacks, self.robust_hr, rungs))


def _rebuild_settings(simulation, fixed_attacks, robust_config, rungs) -> _Settings:
    cox_fit = CoxFitConfig(
        rungs=tuple(
            CoxFitRung(name, None if options is None else MappingProxyType(options))
            for name, options in rungs
        )
    )
    return _Settings(simulation, fixed_attacks, robust_config, cox_fit)


@dataclass(frozen=True)
class SimulationTables:
    """Truth, replicate and summary tables of one simulation run."""

    truth: pd.DataFrame
    replicates: pd.DataFrame
    summary: pd.DataFrame


def _shape_diagnostics(score: np.ndarray) -> tuple[float, float]:
    """Return the excess (biased) kurtosis and the max |z|, using the population SD."""
    centred = score - score.mean()
    sd = float(np.std(score, ddof=0))
    max_z = float(np.max(np.abs(centred)) / sd) if sd > 0.0 else float("nan")
    return float(stats.kurtosis(score, fisher=True, bias=True)), max_z


def _robust_estimate(
    state_score, cohort: Cohort, analysis: AnalysisConfig | _Settings
) -> dict[str, Any]:
    try:
        return robust_hr(
            state_score,
            cohort.time,
            cohort.event,
            cohort.age,
            config=analysis.robust_hr,
            cox_fit=analysis.cox_fit,
        )
    except (RuntimeError, ValueError) as exc:
        return {
            **dict.fromkeys(_ESTIMATE_COLUMNS, float("nan")),
            "fit_status": SOLVER_ERROR,
            "error": str(exc),
        }


def estimate_replicate(
    cell: SimulationCell, replicate: int, cohort: Cohort, *, analysis: AnalysisConfig | _Settings
) -> list[dict[str, Any]]:
    """Estimate one replicate in every fixed state with both estimators (six rows)."""
    states = apply_fixed_attacks(cohort.score, cohort.age, analysis.fixed_attacks)
    rows = []
    for state in STATES:
        if state == "age_blend":
            # The age-blend fit follows analytically from the original score and age.
            standard = age_blend_hr(
                cohort.score,
                cohort.age,
                cohort.time,
                cohort.event,
                analysis.fixed_attacks.age_blend_weight,
                cox_fit=analysis.cox_fit,
            )
        else:
            standard = standardized_hr(
                states[state], cohort.time, cohort.event, age=cohort.age, cox_fit=analysis.cox_fit
            )
        kurtosis, max_z = _shape_diagnostics(states[state])
        estimates: dict[str, Mapping[str, Any]] = {
            "standard": standard,
            "robust": _robust_estimate(states[state], cohort, analysis),
        }
        for estimator in ESTIMATORS:
            result = estimates[estimator]
            rows.append(
                {
                    "cell_id": cell.cell_id,
                    "family": cell.family,
                    "n": int(cell.n),
                    "true_hr": float(cell.true_hr),
                    "replicate": int(replicate),
                    "score_state": state,
                    "estimator": estimator,
                    **{key: float(result[key]) for key in _ESTIMATE_COLUMNS},
                    "n_events": int(result.get("n_events", cohort.event.sum())),
                    "fit_status": str(result["fit_status"]),
                    "error": str(result.get("error") or ""),
                    "score_kurtosis": kurtosis,
                    "max_abs_standardized_score": max_z,
                }
            )
    return rows


def _exact_interval(successes: int, trials: int) -> list[float]:
    """Return a proportion with its exact Clopper-Pearson 95% interval."""
    if trials == 0:
        return [float("nan")] * 3
    interval = stats.binomtest(successes, trials).proportion_ci(method="exact")
    return [successes / trials, float(interval.low), float(interval.high)]


def _quantiles(values: np.ndarray) -> list[float]:
    """Return the median and the 2.5th and 97.5th percentiles."""
    if len(values) == 0:
        return [float("nan")] * 3
    with np.errstate(invalid="ignore"):  # An overflowed HR (inf) interpolates to NaN.
        return [float(q) for q in np.quantile(values, [0.5, 0.025, 0.975])]


def _median(values) -> float:
    return float(np.median(values)) if len(values) else float("nan")


def _truth_metrics(estimable: pd.DataFrame, truth_hr: float, truth_se_log: float) -> dict:
    """Return the original-state metrics against the estimator's own truth."""
    bias = estimable["beta"].to_numpy(float) - np.log(truth_hr)
    count = len(bias)
    variance = float(np.var(bias, ddof=1)) if count > 1 else float("nan")
    covered = int(((estimable["ci_low"] <= truth_hr) & (truth_hr <= estimable["ci_high"])).sum())
    coverage = _exact_interval(covered, count)
    return {
        "median_log_bias": _median(bias),
        "mean_log_bias": float(bias.mean()) if count else float("nan"),
        "mean_log_bias_mc_se": float(np.sqrt(variance / max(count, 1) + truth_se_log**2)),
        "empirical_sd_log": float(np.sqrt(variance)),
        "rmse_log": float(np.sqrt(np.mean(bias**2))) if count else float("nan"),
        **dict(zip(_TRUTH_METRIC_COLUMNS[-3:], coverage, strict=True)),
    }


def _paired_metrics(estimable: pd.DataFrame, original: pd.DataFrame) -> dict:
    """Return the attacked-minus-original beta within replicates where both fits are estimable."""
    paired = estimable.merge(original, on="replicate", suffixes=("", "_original"))
    ratio = (paired["beta"] - paired["beta_original"]).to_numpy(float)
    flips = np.sign(paired["beta"]) != np.sign(paired["beta_original"])
    median, low, high = _quantiles(ratio)
    return {
        "n_paired": len(paired),
        "median_paired_log_ratio": median,
        "paired_log_ratio_q025": low,
        "paired_log_ratio_q975": high,
        "sign_flip_rate": float(flips.mean()) if len(paired) else float("nan"),
    }


def _group_row(
    selected: pd.DataFrame,
    original: pd.DataFrame,
    truth: dict,
    state: str,
    estimator: str,
    alpha: float,
) -> dict[str, Any]:
    """Return the summary row of one cell, state and estimator.

    ``original`` holds the estimable original fits.
    """
    estimable = selected[selected["fit_status"].isin(REPORTABLE_FINITE_FIT_STATUSES)]
    truth_hr, truth_se_log = (truth[key] for key in _TRUTH_KEYS[estimator])
    rejected = int((estimable["p"] < alpha).sum())
    row = {
        **{key: truth[key] for key in (*_DESIGN_COLUMNS, "sweeps")},
        "score_state": state,
        "estimator": estimator,
        "truth_hr": truth_hr,
        "truth_se_log": truth_se_log,
        "n_replicates": len(selected),
        "n_estimable": len(estimable),
        **{
            f"n_{name}": int((selected["fit_status"] == name).sum())
            for name in (WEAKLY_IDENTIFIED, NONESTIMABLE, FIT_FAILED, SOLVER_ERROR)
        },
        **dict(zip(_HR_COLUMNS, _quantiles(estimable["hr"].to_numpy(float)), strict=True)),
        **dict(zip(_REJECTION_COLUMNS, _exact_interval(rejected, len(estimable)), strict=True)),
        "median_score_kurtosis": _median(estimable["score_kurtosis"]),
        "median_max_abs_standardized_score": _median(estimable["max_abs_standardized_score"]),
    }
    if state == "original":
        nan = dict.fromkeys(_PAIRED_COLUMNS, float("nan"))
        return row | _truth_metrics(estimable, truth_hr, truth_se_log) | nan | {"n_paired": 0}
    nan = dict.fromkeys(_TRUTH_METRIC_COLUMNS, float("nan"))
    return row | _paired_metrics(estimable, original) | nan


def summarize(
    replicates: pd.DataFrame, truths: pd.DataFrame, *, rejection_alpha: float
) -> pd.DataFrame:
    """Return one summary row per cell, state and estimator, using estimable fits only.

    Truth-based metrics (bias, its Monte Carlo SE, spread, RMSE, coverage) cover the original score
    only. Attacked states are measured by paired log ratios against the original state of the same
    replicate and estimator.
    """
    empty = replicates.iloc[0:0]
    grouped = replicates.groupby(["cell_id", "score_state", "estimator"], sort=False)
    groups = dict(iter(grouped))
    rows = []
    for truth, state, estimator in product(truths.to_dict("records"), STATES, ESTIMATORS):
        original = groups.get((truth["cell_id"], "original", estimator), empty)
        original = original[original["fit_status"].isin(REPORTABLE_FINITE_FIT_STATUSES)]
        selected = groups.get((truth["cell_id"], state, estimator), empty)
        rows.append(
            _group_row(
                selected, original[["replicate", "beta"]], truth, state, estimator, rejection_alpha
            )
        )
    return pd.DataFrame(rows, columns=pd.Index(SUMMARY_COLUMNS))


def _truth_worker(payload: tuple[Family, float, _Settings]) -> tuple[Family, float, CellTruth]:
    family, true_hr, settings = payload
    truth = compute_truth(
        family,
        true_hr,
        config=settings.simulation,
        robust_config=settings.robust_hr,
        cox_fit=settings.cox_fit,
    )
    return family, true_hr, truth


def _chunk_worker(
    payload: tuple[SimulationCell, int, int, CellTruth, _Settings],
) -> list[dict[str, Any]]:
    cell, start, stop, truth, settings = payload
    rows = []
    for replicate in range(start, stop):
        cohort = simulate_cohort(cell, replicate, truth, config=settings.simulation)
        rows += estimate_replicate(cell, replicate, cohort, analysis=settings)
    return rows


def _chunks(cell: SimulationCell, truth: CellTruth, settings: _Settings) -> list[tuple]:
    count = settings.simulation.replicates
    return [
        (cell, start, min(start + CHUNK_SIZE, count), truth, settings)
        for start in range(0, count, CHUNK_SIZE)
    ]


@contextmanager
def _single_thread_environment() -> Generator[None]:
    """Pin numerical libraries to one thread in spawned workers, then restore the settings."""
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _spawn_pool(*, max_workers: int) -> Executor:
    """Return a pool of fresh interpreters, so the single-thread BLAS settings apply everywhere."""
    return ProcessPoolExecutor(
        max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
    )


def _run_pool(
    cells, truth_keys, settings: _Settings, workers: int, executor_factory: Callable[..., Executor]
) -> tuple[dict, list[list[dict[str, Any]]]]:
    """Submit the truths, then replicate chunks (largest cohorts first) as truths arrive."""
    truths: dict[tuple[Family, float], CellTruth] = {}
    chunk_rows: list[list[dict[str, Any]]] = []
    ready: list[tuple] = []
    with _single_thread_environment(), executor_factory(max_workers=workers) as executor:
        running: dict[Future, str] = {
            executor.submit(_truth_worker, (*key, settings)): "truth" for key in truth_keys
        }
        try:
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    if running.pop(future) == "chunk":
                        chunk_rows.append(future.result())
                        continue
                    family, true_hr, truth = future.result()
                    truths[(family, true_hr)] = truth
                    for cell in cells:
                        if (cell.family, cell.true_hr) == (family, true_hr):
                            ready += _chunks(cell, truth, settings)
                    ready.sort(key=lambda unit: -unit[0].n)
                while ready and len(running) < workers:
                    running[executor.submit(_chunk_worker, ready.pop(0))] = "chunk"
        except BaseException:
            for future in running:
                future.cancel()
            raise
    return truths, chunk_rows


def run_simulation(
    analysis,
    *,
    workers: int,
    executor_factory: Callable[..., Executor] = _spawn_pool,
) -> SimulationTables:
    """Run every cell; ``workers`` changes only the execution, never the results."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    settings = _Settings(
        analysis.known_hr_simulation, analysis.fixed_attacks, analysis.robust_hr, analysis.cox_fit
    )
    cells = design_cells(settings.simulation)
    truth_keys = list(dict.fromkeys((cell.family, cell.true_hr) for cell in cells))
    if workers == 1:
        truths = {key: _truth_worker((*key, settings))[2] for key in truth_keys}
        chunk_rows = [
            _chunk_worker(unit)
            for cell in cells
            for unit in _chunks(cell, truths[(cell.family, cell.true_hr)], settings)
        ]
    else:
        truths, chunk_rows = _run_pool(cells, truth_keys, settings, workers, executor_factory)

    truth_table = pd.DataFrame(
        [
            {
                **{key: getattr(cell, key) for key in _DESIGN_COLUMNS},
                "sweeps": ";".join(cell.sweeps),
                **{
                    name: getattr(truths[(cell.family, cell.true_hr)], name)
                    for name in _TRUTH_FIELDS
                },
            }
            for cell in cells
        ],
        columns=pd.Index(TRUTH_COLUMNS),
    )
    order = {cell.cell_id: index for index, cell in enumerate(cells)}
    rows = sorted(
        (row for rows in chunk_rows for row in rows),
        key=lambda row: (
            order[row["cell_id"]],
            row["replicate"],
            STATES.index(row["score_state"]),
            ESTIMATORS.index(row["estimator"]),
        ),
    )
    replicates = pd.DataFrame(rows, columns=pd.Index(REPLICATE_COLUMNS))
    summary = summarize(
        replicates, truth_table, rejection_alpha=settings.simulation.rejection_alpha
    )
    return SimulationTables(truth=truth_table, replicates=replicates, summary=summary)


__all__ = [
    "CHUNK_SIZE",
    "ESTIMATORS",
    "REPLICATE_COLUMNS",
    "STATES",
    "SUMMARY_COLUMNS",
    "TRUTH_COLUMNS",
    "SimulationTables",
    "estimate_replicate",
    "run_simulation",
    "summarize",
]
