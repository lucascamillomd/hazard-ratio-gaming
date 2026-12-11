"""Generate known-HR simulation cohorts and their population targets.

Each random stream is keyed by its design fields. Changing the number of
replicates or the settings of another cell leaves existing draws reproducible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from hrgaming.arrays import as_float_vector
from hrgaming.configuration import CoxFitConfig, KnownHrSimulationConfig, RobustHrConfig
from hrgaming.core.hr_metrics import (
    REPORTABLE_FINITE_FIT_STATUSES,
    reference_scale_hr,
)
from hrgaming.core.robust_hr_transform import quadratic_age_design

Family = Literal["base", "high_collinearity", "misspecified"]
FAMILIES: tuple[Family, ...] = get_args(Family)
_SHARED_PARAMETERS = (
    "age_mean",
    "age_sd",
    "age_min",
    "age_max",
    "weibull_shape",
    "age_log_hazard_per_year",
    "target_event_fraction",
    "truth_cohort_n",
)
_FAMILY_PARAMETERS: dict[Family, tuple[str, ...]] = {
    "base": ("base_linear", "base_quadratic"),
    "high_collinearity": ("high_collinearity_linear", "base_quadratic"),
    "misspecified": (
        "misspecified_logistic_amplitude",
        "misspecified_logistic_rate",
        "misspecified_gamma_shape",
        "misspecified_spread_log_slope",
        "misspecified_hazard_curvature",
        "misspecified_hazard_knot_age",
    ),
}
_AGE_UNIT_YEARS = 10.0


@dataclass(frozen=True)
class SimulationCell:
    """One design cell; ``sweeps`` labels the panels it belongs to."""

    cell_id: str
    family: Family
    n: int
    true_hr: float
    sweeps: tuple[str, ...]


@dataclass(frozen=True)
class CellTruth:
    """Population targets of one (family, true HR) pair, shared by every cell size."""

    family: Family
    true_hr: float
    truth_n: int
    sigma_s: float
    censor_time: float
    truth_event_fraction: float
    score_age_correlation: float
    standard_hr: float
    standard_se_log: float
    robust_hr: float
    robust_se_log: float
    robust_oracle_unclipped_hr: float
    robust_oracle_unclipped_se_log: float


@dataclass(frozen=True)
class Cohort:
    """One simulated cohort with administrative censoring."""

    age: NDArray[np.float64]
    score: NDArray[np.float64]
    time: NDArray[np.float64]
    event: NDArray[np.float64]


def _family(family: str) -> Family:
    if family not in FAMILIES:
        raise ValueError(f"unknown simulation family {family!r}; expected one of {FAMILIES}")
    return family  # type: ignore[return-value]


def _cell(family: Family, n: int, true_hr: float, sweeps: tuple[str, ...]) -> SimulationCell:
    return SimulationCell(f"{family}-n{n}-hr{true_hr:.2f}", family, n, float(true_hr), sweeps)


def design_cells(config: KnownHrSimulationConfig) -> tuple[SimulationCell, ...]:
    """Return the effect, size-only and stress cells, in that order."""
    effect_n, size_hr = config.effect_sweep_n, config.size_sweep_true_hr
    cells = []
    for hr in config.effect_sweep_true_hrs:
        sweeps = ("effect", "size") if hr == size_hr else ("effect",)
        cells.append(_cell("base", effect_n, hr, sweeps))
    cells += [_cell("base", n, size_hr, ("size",)) for n in config.size_sweep_ns if n != effect_n]
    cells += [
        _cell(family, config.stress_n, config.stress_true_hr, ("stress",))
        for family in ("high_collinearity", "misspecified")
    ]
    identifiers = [cell.cell_id for cell in cells]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"duplicate simulation cell ids: {identifiers}")
    return tuple(cells)


def _stream_fields(family: str, true_hr: float, config: KnownHrSimulationConfig) -> dict[str, Any]:
    checked = _family(family)
    return {
        "seed": int(config.seed),
        "family": checked,
        "family_parameters": {
            name: float(getattr(config, name)) for name in _FAMILY_PARAMETERS[checked]
        },
        "shared_parameters": {
            name: (int if name == "truth_cohort_n" else float)(getattr(config, name))
            for name in _SHARED_PARAMETERS
        },
        "true_hr": float(true_hr),
    }


def _entropy(fields: dict[str, Any]) -> int:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest, "big")


def truth_seed(
    family: Family, true_hr: float, config: KnownHrSimulationConfig
) -> np.random.SeedSequence:
    """Return the truth-cohort stream, which does not depend on cell size or replicate count."""
    return np.random.SeedSequence(_entropy(_stream_fields(family, true_hr, config)), spawn_key=(0,))


def replicate_seed(
    cell: SimulationCell, replicate: int, config: KnownHrSimulationConfig
) -> np.random.SeedSequence:
    """Return the random stream of replicate ``replicate`` of ``cell``."""
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError(f"replicate must be a non-negative integer, got {replicate!r}")
    fields = _stream_fields(cell.family, cell.true_hr, config) | {"n": int(cell.n)}
    return np.random.SeedSequence(_entropy(fields), spawn_key=(1, replicate))


def _scaled_age(age: NDArray[np.float64], config: KnownHrSimulationConfig) -> NDArray[np.float64]:
    return (age - config.age_mean) / _AGE_UNIT_YEARS


def _location_spread(
    family: Family, age: NDArray[np.float64], config: KnownHrSimulationConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the conditional location m(a) and noise spread sigma(a) of the score given age."""
    a = _scaled_age(age, config)
    if family == "misspecified":
        location = config.misspecified_logistic_amplitude / (
            1.0 + np.exp(-config.misspecified_logistic_rate * a)
        )
        return location, np.exp(config.misspecified_spread_log_slope * a)
    linear = (
        config.high_collinearity_linear if family == "high_collinearity" else config.base_linear
    )
    return linear * a + config.base_quadratic * a**2, np.ones_like(a)


def standardized_noise(
    family: Family, age: ArrayLike, score: ArrayLike, *, config: KnownHrSimulationConfig
) -> NDArray[np.float64]:
    """Recover the mean-zero, unit-variance noise (score - m(a)) / sigma(a)."""
    ages, scores = as_float_vector(age, "age"), as_float_vector(score, "score")
    location, spread = _location_spread(_family(family), ages, config)
    return (scores - location) / spread


def _noise_quantile(
    family: Family, levels: NDArray[np.float64], config: KnownHrSimulationConfig
) -> NDArray[np.float64]:
    if family == "misspecified":
        shape = config.misspecified_gamma_shape
        return (stats.gamma.ppf(levels, shape) - shape) / np.sqrt(shape)
    return stats.norm.ppf(levels)


def _noise_cdf(
    family: Family, noise: NDArray[np.float64], config: KnownHrSimulationConfig
) -> NDArray[np.float64]:
    if family == "misspecified":
        shape = config.misspecified_gamma_shape
        return stats.gamma.cdf(noise * np.sqrt(shape) + shape, shape)
    return stats.norm.cdf(noise)


def true_percentiles(
    family: Family,
    age: ArrayLike,
    score: ArrayLike,
    *,
    config: KnownHrSimulationConfig,
    robust_config: RobustHrConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the grid-oracle and unclipped true conditional percentiles of the score given age.

    The grid oracle mirrors the estimator with the true conditional quantiles (linear interpolation
    between the configured levels, clipped to the grid ends). Every family is location-scale in its
    noise, so interpolating the standardized noise against the noise quantiles is exact.
    """
    checked = _family(family)
    noise = standardized_noise(checked, age, score, config=config)
    levels = np.linspace(
        robust_config.quantile_min, robust_config.quantile_max, robust_config.quantile_count
    )
    grid = np.interp(noise, _noise_quantile(checked, levels, config), levels)
    return grid, _noise_cdf(checked, noise, config)


def _draw(
    family: Family, n: int, seed: np.random.SeedSequence, config: KnownHrSimulationConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Draw age, score and the unit exponential, in that stream order."""
    rng = np.random.default_rng(seed)
    lower = (config.age_min - config.age_mean) / config.age_sd
    upper = (config.age_max - config.age_mean) / config.age_sd
    age = np.asarray(
        stats.truncnorm.rvs(
            lower, upper, loc=config.age_mean, scale=config.age_sd, size=n, random_state=rng
        ),
        dtype=np.float64,
    )
    if family == "misspecified":
        shape = config.misspecified_gamma_shape
        noise = (rng.gamma(shape, 1.0, size=n) - shape) / np.sqrt(shape)
    else:
        noise = rng.standard_normal(n)
    exponential = rng.standard_exponential(n)
    location, spread = _location_spread(family, age, config)
    return age, location + spread * noise, exponential


def _latent_time(
    family: Family,
    true_hr: float,
    age: NDArray[np.float64],
    score: NDArray[np.float64],
    exponential: NDArray[np.float64],
    sigma_s: float,
    config: KnownHrSimulationConfig,
) -> NDArray[np.float64]:
    linear_predictor = np.log(true_hr) * score / sigma_s + config.age_log_hazard_per_year * (
        age - config.age_mean
    )
    if family == "misspecified":
        excess = np.maximum(age - config.misspecified_hazard_knot_age, 0.0)
        linear_predictor = linear_predictor + config.misspecified_hazard_curvature * excess**2
    return (exponential / np.exp(linear_predictor)) ** (1.0 / config.weibull_shape)


def _censor(
    latent: NDArray[np.float64], censor_time: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.minimum(latent, censor_time), (latent <= censor_time).astype(np.float64)


def _truth_fit(
    covariate: NDArray[np.float64],
    time: NDArray[np.float64],
    event: NDArray[np.float64],
    adjustment: dict[str, NDArray[np.float64]],
    cox_fit: CoxFitConfig,
    label: str,
) -> tuple[float, float]:
    """Return the HR and SE of log HR of one truth fit, failing if the fit is not estimable."""
    result = reference_scale_hr(covariate, time, event, covariates=adjustment, cox_fit=cox_fit)
    if (
        result["fit_status"] not in REPORTABLE_FINITE_FIT_STATUSES
        or not np.isfinite([result["hr"], result["se"]]).all()
    ):
        raise RuntimeError(f"{label} truth fit failed: {result['fit_status']} ({result['status']})")
    return float(result["hr"]), float(result["se"])


def compute_truth(
    family: Family,
    true_hr: float,
    *,
    config: KnownHrSimulationConfig,
    robust_config: RobustHrConfig,
    cox_fit: CoxFitConfig,
) -> CellTruth:
    """Draw the truth cohort and fit the standard and robust population analogues."""
    checked = _family(family)
    n = config.truth_cohort_n
    age, score, exponential = _draw(checked, n, truth_seed(checked, true_hr, config), config)
    sigma_s = float(np.std(score))
    latent = _latent_time(checked, true_hr, age, score, exponential, sigma_s, config)
    censor_time = float(np.quantile(latent, config.target_event_fraction))
    time, event = _censor(latent, censor_time)
    standard = _truth_fit(score / sigma_s, time, event, {"age": age}, cox_fit, "standard")
    design = quadratic_age_design(age, config=robust_config)
    age_basis = {"age_linear": design[:, 1], "age_quadratic": design[:, 2]}
    grid, unclipped = true_percentiles(
        checked, age, score, config=config, robust_config=robust_config
    )
    robust = _truth_fit(np.sqrt(12.0) * (grid - 0.5), time, event, age_basis, cox_fit, "robust")
    oracle = _truth_fit(
        np.sqrt(12.0) * (unclipped - 0.5), time, event, age_basis, cox_fit, "unclipped oracle"
    )
    return CellTruth(
        family=checked,
        true_hr=float(true_hr),
        truth_n=n,
        sigma_s=sigma_s,
        censor_time=censor_time,
        truth_event_fraction=float(np.mean(event)),
        score_age_correlation=float(np.corrcoef(score, age)[0, 1]),
        standard_hr=standard[0],
        standard_se_log=standard[1],
        robust_hr=robust[0],
        robust_se_log=robust[1],
        robust_oracle_unclipped_hr=oracle[0],
        robust_oracle_unclipped_se_log=oracle[1],
    )


def simulate_cohort(
    cell: SimulationCell, replicate: int, truth: CellTruth, *, config: KnownHrSimulationConfig
) -> Cohort:
    """Simulate replicate ``replicate`` of ``cell`` with the truth's scale and censoring time."""
    if (truth.family, truth.true_hr) != (cell.family, float(cell.true_hr)):
        raise ValueError(
            f"truth ({truth.family}, {truth.true_hr}) does not belong to cell {cell.cell_id}"
        )
    seed = replicate_seed(cell, replicate, config)
    age, score, exponential = _draw(cell.family, cell.n, seed, config)
    latent = _latent_time(cell.family, cell.true_hr, age, score, exponential, truth.sigma_s, config)
    time, event = _censor(latent, truth.censor_time)
    return Cohort(age=age, score=score, time=time, event=event)


__all__ = [
    "FAMILIES",
    "CellTruth",
    "Cohort",
    "Family",
    "SimulationCell",
    "compute_truth",
    "design_cells",
    "replicate_seed",
    "simulate_cohort",
    "standardized_noise",
    "true_percentiles",
    "truth_seed",
]
