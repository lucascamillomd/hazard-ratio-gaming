"""Typed loaders for the project's YAML configuration files.

``load_datasets`` reads ``config/datasets.yaml``. ``load_analysis`` reads the
concern files under ``config/analysis/``. Each concern file holds one top-level
key equal to its file stem, and the loader checks it against its own closed
schema in ``workflow/schemas/analysis/``. Both loaders parse YAML with a
``yaml.SafeLoader`` subclass that rejects duplicate keys. Plain
``yaml.safe_load`` keeps only the last value of a repeated mapping key, so a
copy-pasted registry entry could overwrite its neighbor without warning.

``load_analysis`` returns a frozen :class:`EffectiveAnalysisConfig` whose nested
sequences and mappings are immutable at every level. It validates every stable
scientific section before any computation runs. The returned object holds the
effective values, the SHA-256 of each source file, the SHA-256 of the canonical
JSON of the values, and an override ledger that is always empty because runtime
overrides are rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import pandas as pd
import yaml
import yaml.resolver
from jsonschema import Draft202012Validator

from hrgaming import data_contracts
from hrgaming.data_contracts import DatasetContract, DatasetSchema, ValidationReport
from hrgaming.paths import ANALYSIS_CONFIG_DIR, ANALYSIS_SCHEMA_DIR, DEFAULT_DATASETS_PATH, ROOT
from hrgaming.tcga_skcm.contracts import TcgaAnalysisConfig


@dataclass(frozen=True)
class TcgaNormalAnalysisConfig:
    """Pinned GDC release, CDR file and expected counts for the pooled TCGA normal-tissue cohort."""

    gdc_release: str
    cdr_url: str
    cdr_sha256: str
    cdr_rows: int
    sample_type: str
    expected_rna_cases: int
    expected_ambiguous_samples: int
    expected_selected_cases: int
    expected_cdr_matches: int
    expected_scoring_cases: int
    expected_scoring_events: int
    expected_projects: int
    screen_ledger_sha256: str
    screen_scores_sha256: str
    screen_sample_ids_sha256: str
    cdr_os_recommendation: Mapping[str, str]

    def __post_init__(self) -> None:
        """Reject malformed identities and any count that exceeds the count of its parent set."""
        recommendations = self.cdr_os_recommendation
        if (
            not isinstance(recommendations, Mapping)
            or len(recommendations) != 33
            or any(
                not isinstance(project, str)
                or not re.fullmatch(r"TCGA-[A-Z0-9]+", project)
                or not isinstance(value, str)
                or value not in {"recommended", "caution", "not_recommended"}
                for project, value in recommendations.items()
            )
        ):
            raise ValueError(
                "tcga_normal.cdr_os_recommendation must map 33 TCGA projects to OS-use categories"
            )
        object.__setattr__(self, "cdr_os_recommendation", MappingProxyType(dict(recommendations)))
        for name in ("gdc_release", "cdr_url", "sample_type"):
            _nonempty_string(getattr(self, name), f"tcga_normal.{name}")
        if not self.cdr_url.startswith("https://"):
            raise ValueError("tcga_normal.cdr_url must be an HTTPS URL")
        for name in (
            "cdr_sha256",
            "screen_ledger_sha256",
            "screen_scores_sha256",
            "screen_sample_ids_sha256",
        ):
            value = getattr(self, name)
            if (
                type(value) is not str
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError(f"tcga_normal.{name} must be lowercase SHA-256")
        for name in (
            "cdr_rows",
            "expected_rna_cases",
            "expected_ambiguous_samples",
            "expected_selected_cases",
            "expected_cdr_matches",
            "expected_scoring_cases",
            "expected_scoring_events",
            "expected_projects",
        ):
            minimum = 0 if name in {"expected_ambiguous_samples", "expected_scoring_events"} else 1
            _strict_int(getattr(self, name), f"tcga_normal.{name}", minimum=minimum)
        for smaller, larger in (
            ("expected_ambiguous_samples", "expected_rna_cases"),
            ("expected_selected_cases", "expected_rna_cases"),
            ("expected_cdr_matches", "expected_selected_cases"),
            ("expected_cdr_matches", "cdr_rows"),
            ("expected_scoring_cases", "expected_cdr_matches"),
            ("expected_scoring_events", "expected_scoring_cases"),
            ("expected_projects", "expected_scoring_cases"),
        ):
            if getattr(self, smaller) > getattr(self, larger):
                raise ValueError(f"tcga_normal.{smaller} must be <= {larger}")


_ANALYSIS_SECTION_FIELDS: dict[str, frozenset[str]] = {
    "figure_data": frozenset({"worked_quantile_count", "age_rank_bins"}),
    "sweeps": frozenset(
        {"monotone_variants", "log1p_doses", "age_blend_weights", "age_blend_doses"}
    ),
    "figure_illustration": frozenset(
        {
            "n",
            "age_min",
            "age_max",
            "age_center",
            "linear_coefficient",
            "quadratic_coefficient",
            "sine_amplitude",
            "sine_frequency",
            "cosine_amplitude",
            "cosine_frequency",
            "selected_index",
        }
    ),
    "cpgpt": frozenset(
        {"seed", "max_input_length", "precision", "repeatability_dataset", "repeatability_seed"}
    ),
    "run": frozenset({"console_level", "file_level"}),
    "fixed_attacks": frozenset({"monotone_variant", "age_blend_weight"}),
    "robust_hr": frozenset(
        {
            "age_basis_degree",
            "quantile_min",
            "quantile_max",
            "quantile_count",
            "solver_tolerance",
            "plateau_tolerance",
            "degeneracy_tolerance",
        }
    ),
    "martingale": frozenset(
        {
            "base_seed",
            "n_boot",
            "n_bins",
            "x_grid_size",
            "lowess_fraction",
            "lowess_robust_iterations",
            "lowess_delta_fraction",
            "grid_probability_min",
            "grid_probability_max",
            "bootstrap_interval_min",
            "bootstrap_interval_max",
        }
    ),
    "quartiles": frozenset({"probabilities"}),
    "scope": frozenset({"expected_frames", "expected_biological_cohorts", "expected_arms"}),
    "pyaging": frozenset(
        {
            "revision",
            "imputer_strategy",
            "no_reference_clocks",
            "tage_human_max_lifespan_years",
            "tage_mouse_months_factor",
            "modalities",
            "clocks",
            "precomputed",
            "cpgpt_proxy_features",
        }
    ),
    "tcga_skcm": frozenset(TcgaAnalysisConfig.__dataclass_fields__),
    "tcga_normal": frozenset(TcgaNormalAnalysisConfig.__dataclass_fields__),
    "cox_fit": frozenset({"rungs"}),
    "known_hr_simulation": frozenset(
        {
            "seed",
            "replicates",
            "truth_cohort_n",
            "target_event_fraction",
            "age_mean",
            "age_sd",
            "age_min",
            "age_max",
            "weibull_shape",
            "age_log_hazard_per_year",
            "base_linear",
            "base_quadratic",
            "high_collinearity_linear",
            "misspecified_logistic_amplitude",
            "misspecified_logistic_rate",
            "misspecified_gamma_shape",
            "misspecified_spread_log_slope",
            "misspecified_hazard_curvature",
            "misspecified_hazard_knot_age",
            "effect_sweep_n",
            "effect_sweep_true_hrs",
            "size_sweep_true_hr",
            "size_sweep_ns",
            "stress_n",
            "stress_true_hr",
            "rejection_alpha",
        }
    ),
}
ANALYSIS_CONCERNS: tuple[str, ...] = tuple(sorted(_ANALYSIS_SECTION_FIELDS))
"""Analysis concern names. Each has its own ``config/analysis/<name>.yaml`` and schema."""
MONOTONE_VARIANTS: tuple[str, ...] = (
    "identity",
    "log1p_x1",
    "log1p_x2",
    "log1p_x5",
    "log1p_x10",
    "log1p_x20",
    "log1p_x50",
    "log1p_x100",
    "power_root_0.5",
    "power_root_0.25",
    "power_root_0.1",
    "power_root_0.05",
    "power_root_0.01",
    "logistic_x5",
    "logistic_x20",
    "logistic_x100",
    "rank_gauss",
)
"""Named monotone transforms, in sweep order; ``apply_monotone_variant`` implements each."""
_CPGPT_PRECISIONS = frozenset({"16-mixed", "bf16-mixed", "32", "64"})
_LOGGING_LEVELS = frozenset({"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"})
_PYAGING_MODALITIES = ("dnam", "transcriptomic", "bloodchem", "proteomic")
_PYAGING_CLOCK_FIELDS = frozenset({"pyaging_name", "modality", "unit", "orientation"})
_PRECOMPUTED_FIELDS = frozenset({"provider", "scores"})
_PRECOMPUTED_SCORE_FIELDS = frozenset({"clock", "column"})
_GRIMAGE2_PREFIX = "grimage2"
_CPGPT_PREFIX = "cpgpt_"


def _validate_logging_level(value: object, field: str) -> None:
    """Reject a logging level that is not one of the Loguru level names."""
    if not isinstance(value, str) or value not in _LOGGING_LEVELS:
        raise ValueError(f"run.{field} must be one of {tuple(sorted(_LOGGING_LEVELS))}")


@dataclass(frozen=True)
class FigureIllustrationConfig:
    """Parameters of the deterministic synthetic illustration in main Figure 2."""

    n: int
    age_min: float
    age_max: float
    age_center: float
    linear_coefficient: float
    quadratic_coefficient: float
    sine_amplitude: float
    sine_frequency: float
    cosine_amplitude: float
    cosine_frequency: float
    selected_index: int

    def __post_init__(self) -> None:
        """Check the subject count, age range, coefficients and highlighted subject index."""
        if type(self.n) is not int or self.n < 3:
            raise ValueError("figure_illustration.n must be an integer >= 3")
        if type(self.selected_index) is not int or not 0 <= self.selected_index < self.n:
            raise ValueError("figure_illustration.selected_index must be within n")
        for name in (
            "age_min",
            "age_max",
            "age_center",
            "linear_coefficient",
            "quadratic_coefficient",
            "sine_amplitude",
            "sine_frequency",
            "cosine_amplitude",
            "cosine_frequency",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"figure_illustration.{name} must be finite")
        if self.age_min >= self.age_max:
            raise ValueError("figure_illustration ages must satisfy min < max")


@dataclass(frozen=True)
class FixedAttacksConfig:
    """Prespecified score-only attacks used by the primary analysis."""

    monotone_variant: str
    age_blend_weight: float


@dataclass(frozen=True)
class CpGPTConfig:
    """CpGPT inference settings read from the analysis YAML.

    ``seed`` seeds every CpGPT proxy run. The two-seed repeatability check reruns
    ``repeatability_dataset`` with ``repeatability_seed`` and compares the two runs.
    """

    seed: int
    max_input_length: int
    precision: str
    repeatability_dataset: str
    repeatability_seed: int


@dataclass(frozen=True)
class LoggingConfig:
    """Loguru levels for the console sink and the log-file sink."""

    console_level: str
    file_level: str

    def __post_init__(self) -> None:
        """Validate both levels, whether the config comes from YAML or direct construction."""
        _validate_logging_level(self.console_level, "console_level")
        _validate_logging_level(self.file_level, "file_level")


@dataclass(frozen=True)
class RobustHrConfig:
    """Settings of the conditional-percentile estimator behind the primary robust HR."""

    age_basis_degree: int
    quantile_min: float
    quantile_max: float
    quantile_count: int
    solver_tolerance: float
    plateau_tolerance: float
    degeneracy_tolerance: float

    def __post_init__(self) -> None:
        """Reject invalid settings, including settings passed by direct construction."""
        if self.age_basis_degree != 2 or isinstance(self.age_basis_degree, bool):
            raise ValueError("robust_hr.age_basis_degree must be 2")
        if (
            not isinstance(self.quantile_count, int)
            or isinstance(self.quantile_count, bool)
            or self.quantile_count < 3
        ):
            raise ValueError("robust_hr.quantile_count must be an integer >= 3")
        for name in (
            "quantile_min",
            "quantile_max",
            "solver_tolerance",
            "plateau_tolerance",
            "degeneracy_tolerance",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"robust_hr.{name} must be finite")
        if not 0 < self.quantile_min < self.quantile_max < 1:
            raise ValueError("robust_hr quantile bounds must satisfy 0 < min < max < 1")
        if any(
            getattr(self, name) <= 0
            for name in ("solver_tolerance", "plateau_tolerance", "degeneracy_tolerance")
        ):
            raise ValueError("robust_hr tolerances must be positive")

    @property
    def quantile_step(self) -> float:
        """Spacing of the evenly spaced quantile levels between the configured bounds."""
        return (self.quantile_max - self.quantile_min) / (self.quantile_count - 1)


@dataclass(frozen=True)
class FigureDataConfig:
    """Grid resolutions for figure source tables, which must not identify participants."""

    worked_quantile_count: int
    age_rank_bins: int

    def __post_init__(self) -> None:
        """Require at least two worked quantiles and two age-rank bins."""
        if type(self.worked_quantile_count) is not int or self.worked_quantile_count < 2:
            raise ValueError("figure_data.worked_quantile_count must be >= 2")
        if type(self.age_rank_bins) is not int or self.age_rank_bins < 2:
            raise ValueError("figure_data.age_rank_bins must be >= 2")


@dataclass(frozen=True)
class SweepsConfig:
    """Exploratory transform candidates and dose grids chosen by the researcher."""

    monotone_variants: tuple[str, ...]
    log1p_doses: tuple[int, ...]
    age_blend_weights: tuple[float, ...]
    age_blend_doses: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject empty, repeated or malformed candidate grids."""
        if not self.monotone_variants or len(set(self.monotone_variants)) != len(
            self.monotone_variants
        ):
            raise ValueError("sweeps.monotone_variants must be unique and nonempty")
        if any(x not in MONOTONE_VARIANTS for x in self.monotone_variants):
            raise ValueError("sweeps.monotone_variants contains unsupported transform")
        for name in ("log1p_doses", "age_blend_weights", "age_blend_doses"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values) or tuple(sorted(values)) != values:
                raise ValueError(f"sweeps.{name} must be nonempty, unique and ordered")
        if any(type(x) is not int or x < 0 for x in self.log1p_doses):
            raise ValueError("sweeps.log1p_doses must be nonnegative integers")
        for name in ("age_blend_weights", "age_blend_doses"):
            if any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                or not 0 <= x < 1
                for x in getattr(self, name)
            ):
                raise ValueError(f"sweeps.{name} must be finite weights in [0, 1)")


@dataclass(frozen=True)
class MartingaleConfig:
    """Bootstrap, LOWESS and grid settings for the martingale-residual diagnostic source data."""

    base_seed: int
    n_boot: int
    n_bins: int
    x_grid_size: int
    lowess_fraction: float
    lowess_robust_iterations: int
    lowess_delta_fraction: float
    grid_probability_min: float
    grid_probability_max: float
    bootstrap_interval_min: float
    bootstrap_interval_max: float

    def __post_init__(self) -> None:
        """Validate the LOWESS, grid and interval settings, including on direct construction."""
        if not 0 < self.lowess_fraction <= 1 or not 0 <= self.lowess_delta_fraction < 1:
            raise ValueError("martingale LOWESS fractions out of range")
        if type(self.lowess_robust_iterations) is not int or self.lowess_robust_iterations < 0:
            raise ValueError("martingale lowess_robust_iterations must be nonnegative")
        if not 0 <= self.grid_probability_min < self.grid_probability_max <= 1:
            raise ValueError("martingale grid probabilities out of range")
        if not 0 <= self.bootstrap_interval_min < self.bootstrap_interval_max <= 100:
            raise ValueError("martingale bootstrap interval out of range")


@dataclass(frozen=True)
class KnownHrSimulationConfig:
    """Settings for the known-HR simulation."""

    seed: int
    replicates: int
    truth_cohort_n: int
    target_event_fraction: float
    age_mean: float
    age_sd: float
    age_min: float
    age_max: float
    weibull_shape: float
    age_log_hazard_per_year: float
    base_linear: float
    base_quadratic: float
    high_collinearity_linear: float
    misspecified_logistic_amplitude: float
    misspecified_logistic_rate: float
    misspecified_gamma_shape: float
    misspecified_spread_log_slope: float
    misspecified_hazard_curvature: float
    misspecified_hazard_knot_age: float
    effect_sweep_n: int
    effect_sweep_true_hrs: tuple[float, ...]
    size_sweep_true_hr: float
    size_sweep_ns: tuple[int, ...]
    stress_n: int
    stress_true_hr: float
    rejection_alpha: float

    def __post_init__(self) -> None:
        """Reject an incoherent simulation design, from YAML or from direct construction."""
        prefix = "known_hr_simulation"
        _strict_int(self.seed, f"{prefix}.seed")
        for name in ("replicates", "truth_cohort_n", "effect_sweep_n", "stress_n"):
            _strict_int(getattr(self, name), f"{prefix}.{name}", minimum=1)
        for name in ("target_event_fraction", "rejection_alpha"):
            _finite_float(
                getattr(self, name),
                f"{prefix}.{name}",
                lower=0,
                upper=1,
                lower_open=True,
                upper_open=True,
            )
        for name in (
            "age_sd",
            "weibull_shape",
            "misspecified_gamma_shape",
            "size_sweep_true_hr",
            "stress_true_hr",
        ):
            _finite_float(getattr(self, name), f"{prefix}.{name}", lower=0, lower_open=True)
        for name in (
            "age_mean",
            "age_min",
            "age_max",
            "age_log_hazard_per_year",
            "base_linear",
            "base_quadratic",
            "high_collinearity_linear",
            "misspecified_logistic_amplitude",
            "misspecified_logistic_rate",
            "misspecified_spread_log_slope",
            "misspecified_hazard_curvature",
            "misspecified_hazard_knot_age",
        ):
            _finite_float(getattr(self, name), f"{prefix}.{name}")
        if not self.age_min < self.age_max:
            raise ValueError(f"{prefix}.age_min must be < age_max")
        if not isinstance(self.size_sweep_ns, tuple) or not self.size_sweep_ns:
            raise ValueError(f"{prefix}.size_sweep_ns must be a nonempty tuple")
        for value in self.size_sweep_ns:
            _strict_int(value, f"{prefix}.size_sweep_ns", minimum=1)
        if not isinstance(self.effect_sweep_true_hrs, tuple) or not self.effect_sweep_true_hrs:
            raise ValueError(f"{prefix}.effect_sweep_true_hrs must be a nonempty tuple")
        for value in self.effect_sweep_true_hrs:
            _finite_float(value, f"{prefix}.effect_sweep_true_hrs", lower=0, lower_open=True)
        for name in ("size_sweep_ns", "effect_sweep_true_hrs"):
            values = getattr(self, name)
            if len(set(values)) != len(values):
                raise ValueError(f"{prefix}.{name} must not repeat a value")
        if self.size_sweep_true_hr not in self.effect_sweep_true_hrs:
            raise ValueError(f"{prefix}.size_sweep_true_hr must be one of effect_sweep_true_hrs")
        if self.effect_sweep_n not in self.size_sweep_ns:
            raise ValueError(f"{prefix}.effect_sweep_n must be one of size_sweep_ns")


@dataclass(frozen=True)
class QuartilesConfig:
    """Ordered probabilities used for reported quartile summaries."""

    probabilities: tuple[float, float, float]


@dataclass(frozen=True)
class ScopeConfig:
    """Expected counts that define the publication scope, set in ``config/analysis/scope.yaml``.

    Attributes:
        expected_frames: Number of dataset-clock analysis frames.
        expected_biological_cohorts: Number of independent biological cohorts.
        expected_arms: Number of cohort-modality analysis arms.
    """

    expected_frames: int
    expected_biological_cohorts: int
    expected_arms: int


@dataclass(frozen=True)
class ClockSpec:
    """The pyaging model, modality, analysis unit and orientation of one repository clock.

    ``pyaging_name`` is ``None`` for a clock that pyaging never scores in this
    repository. Every cohort with such a clock reads the provider's precomputed
    score (:class:`PrecomputedScores`).
    """

    pyaging_name: str | None
    modality: str
    unit: str
    orientation: Literal[1]


@dataclass(frozen=True)
class PrecomputedScore:
    """The repository clock id and the provider's source column for one precomputed clock."""

    clock: str
    column: str


@dataclass(frozen=True)
class PrecomputedScores:
    """Clock scores that the data provider published precomputed for one cohort.

    Attributes:
        provider: The provider that computed the scores, and its release.
        scores: The cohort's clocks in its clock order, each with its source column.
    """

    provider: str
    scores: tuple[PrecomputedScore, ...]

    @property
    def clocks(self) -> tuple[str, ...]:
        """The cohort's clock ids in declared order."""
        return tuple(score.clock for score in self.scores)

    @property
    def columns(self) -> Mapping[str, str]:
        """Each clock id mapped to its source column, in declared order."""
        return MappingProxyType({score.clock: score.column for score in self.scores})


@dataclass(frozen=True)
class CpGPTProxyFeatures:
    """Inputs to the CpGPTGrimAge3 head, in pyaging's model-feature order.

    ``head`` lists chronological ``age`` first. Pyaging's GrimAge2 proxy
    predictions (``grimage2*``) and CpGPT's plasma-protein z-scores (``cpgpt_*``)
    follow, interleaved as in the features of the ``cpgptgrimage3`` model.
    """

    head: tuple[str, ...]

    @property
    def grimage2(self) -> tuple[str, ...]:
        """The GrimAge2 proxy models whose predictions enter the head, in head order."""
        return tuple(name for name in self.head if name.startswith(_GRIMAGE2_PREFIX))

    @property
    def proteins(self) -> tuple[str, ...]:
        """The CpGPT plasma-protein proxies the head consumes, in head order."""
        return tuple(name for name in self.head if name.startswith(_CPGPT_PREFIX))


@dataclass(frozen=True)
class PyagingConfig:
    """Clock definitions and pyaging settings, the only place the repository declares its clocks.

    ``clocks`` maps each repository clock id to its :class:`ClockSpec`.
    ``modalities`` lists, for each modality (``dnam``, ``transcriptomic``,
    ``bloodchem``, ``proteomic``), the clock ids that pyaging scores, in declared
    order. ``precomputed`` maps each cohort whose provider published precomputed
    scores to the source columns of those scores, and pyaging never rescores them.
    """

    revision: str
    imputer_strategy: Literal["median"]
    no_reference_clocks: tuple[str, ...]
    tage_human_max_lifespan_years: float
    tage_mouse_months_factor: float
    clocks: Mapping[str, ClockSpec]
    modalities: Mapping[str, tuple[str, ...]]
    precomputed: Mapping[str, PrecomputedScores]
    cpgpt_proxy_features: CpGPTProxyFeatures

    @property
    def scored_clocks(self) -> tuple[str, ...]:
        """The clock ids pyaging scores, in modality-list order."""
        return tuple(clock for members in self.modalities.values() for clock in members)

    def model_name(self, clock: str) -> str:
        """Return the pyaging model that scores ``clock``.

        Raises:
            ValueError: If ``clock`` has no pyaging model (its scores are precomputed).
        """
        name = self.clocks[clock].pyaging_name
        if name is None:
            raise ValueError(f"{clock} has no pyaging model; its scores are precomputed")
        return name


@dataclass(frozen=True)
class CoxFitRung:
    """One Newton-Raphson fit attempt in the escalation ladder."""

    name: str
    fit_options: Mapping[str, int | float] | None


@dataclass(frozen=True)
class CoxFitConfig:
    """Ordered ladder of Cox fit attempts, read only from the analysis YAML."""

    rungs: tuple[CoxFitRung, ...]

    @property
    def weak_identification_precision(self) -> float:
        """Return the tightest declared Newton precision."""
        precisions = (
            float(rung.fit_options["precision"])
            for rung in self.rungs
            if rung.fit_options is not None
        )
        return min(precisions)


@dataclass(frozen=True)
class AnalysisConfig:
    """Validated, immutable container for every stable scientific setting."""

    cpgpt: CpGPTConfig
    figure_illustration: FigureIllustrationConfig
    run: LoggingConfig
    fixed_attacks: FixedAttacksConfig
    robust_hr: RobustHrConfig
    martingale: MartingaleConfig
    sweeps: SweepsConfig
    figure_data: FigureDataConfig
    quartiles: QuartilesConfig
    scope: ScopeConfig
    pyaging: PyagingConfig
    tcga_skcm: TcgaAnalysisConfig
    tcga_normal: TcgaNormalAnalysisConfig
    cox_fit: CoxFitConfig
    known_hr_simulation: KnownHrSimulationConfig
    source_files: Mapping[str, str]

    def canonical_json(self) -> str:
        """Serialize the effective scientific values to compact JSON with sorted keys."""
        values = {
            field.name: _jsonable(getattr(self, field.name))
            for field in fields(self)
            if field.name not in {"source_files", "effective_sha256", "overrides"}
        }
        return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def canonical_sha256(self) -> str:
        """Return the SHA-256 of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def override(
        self, section: str, field: str, effective_value: object, *, source: str
    ) -> Mapping[str, object]:
        """Reject every runtime override. Scientific settings change only in the versioned YAML."""
        raise ValueError(f"analysis override is not permitted: {section}.{field}")

    def materialize(self, overrides: Sequence[Mapping[str, object]]) -> EffectiveAnalysisConfig:
        """Return the effective config, and raise if any override is passed."""
        if overrides:
            raise ValueError("analysis override is not permitted; edit config/analysis/")
        return _effective_analysis_config(self, ())


@dataclass(frozen=True)
class EffectiveAnalysisConfig(AnalysisConfig):
    """Effective analysis values stored with their hash and override ledger."""

    effective_sha256: str
    overrides: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        """Reject a hash that does not match the values or a nonempty override ledger."""
        if self.effective_sha256 != self.canonical_sha256():
            raise ValueError("effective analysis hash is detached from its values")
        if self.overrides:
            raise ValueError("analysis override is not permitted; edit config/analysis/")

    def provenance(self) -> Mapping[str, object]:
        """Return the source-file hashes, effective hash, effective values and override ledger."""
        return MappingProxyType(
            {
                "analysis_source_files": dict(self.source_files),
                "effective_sha256": self.effective_sha256,
                "effective_values": json.loads(self.canonical_json()),
                "overrides": self.overrides,
            }
        )

    def provenance_bytes(
        self,
        outputs: Mapping[str, bytes],
    ) -> bytes:
        """Serialize the effective configuration and each output's SHA-256 as sorted JSON bytes."""
        invalid_output = any(
            not isinstance(name, str) or type(data) is not bytes for name, data in outputs.items()
        )
        if not outputs or invalid_output:
            raise ValueError("provenance outputs must map nonempty names to bytes")
        provenance = self.provenance()
        document = {
            "schema_version": 1,
            "analysis_source_files": provenance["analysis_source_files"],
            "effective_sha256": provenance["effective_sha256"],
            "effective_values": provenance["effective_values"],
            "overrides": _jsonable(provenance["overrides"]),
            "outputs": {
                name: hashlib.sha256(payload).hexdigest()
                for name, payload in sorted(outputs.items())
            },
        }
        return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _effective_analysis_config(
    analysis: AnalysisConfig,
    overrides: Sequence[Mapping[str, object]],
) -> EffectiveAnalysisConfig:
    """Build an :class:`EffectiveAnalysisConfig` from validated values and an override ledger."""
    values = {field.name: getattr(analysis, field.name) for field in fields(AnalysisConfig)}
    return EffectiveAnalysisConfig(
        **values,
        effective_sha256=analysis.canonical_sha256(),
        overrides=tuple(overrides),
    )


def _jsonable(value: object) -> object:
    """Return a JSON-compatible copy of nested immutable configuration values."""
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


class _DuplicateKeyCheckingLoader(yaml.SafeLoader):
    """A ``SafeLoader`` that raises on a repeated mapping key instead of overwriting it.

    Only duplicate-key handling differs. The loader resolves the same safe tag set
    as ``yaml.safe_load`` and constructs no arbitrary Python objects.
    """


def _construct_mapping_rejecting_duplicates(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    """Build a mapping from a YAML node, raising ValueError on any repeated key."""
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate key {key!r} found while loading YAML mapping")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_DuplicateKeyCheckingLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_rejecting_duplicates,
)


def _load_yaml_root(path: Path) -> dict[str, Any]:
    """Parse one YAML file into its top-level mapping.

    Raises:
        ValueError: If the file's root is not a non-empty mapping, or if any
            mapping in the document (at any depth) contains a duplicate key.
    """
    text = path.read_text(encoding="utf-8")
    root = yaml.load(text, Loader=_DuplicateKeyCheckingLoader)
    if not isinstance(root, dict) or not root:
        raise ValueError(f"{path.name} root must be a non-empty mapping")
    return root


def _validate_closed_schema(
    root: Mapping[str, Any], name: str, schema_path: Path | None = None
) -> None:
    """Check one versioned document against its closed workflow schema."""
    if schema_path is None:
        schema_path = ROOT / "workflow" / "schemas" / f"{name}.schema.yaml"
    schema = yaml.safe_load(Path(schema_path).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(dict(root)),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "root"
        label = name if name.endswith(".yaml") else f"{name}.yaml"
        raise ValueError(f"{label} schema {location}: {error.message}")


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], *, context: str
) -> None:
    """Raise ValueError if ``mapping`` has a key outside ``allowed``, naming ``context``."""
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unknown key(s): {unknown}")


def _require_keys(mapping: Mapping[str, Any], required: frozenset[str], *, context: str) -> None:
    """Raise ValueError if ``mapping`` lacks a key in ``required``, naming ``context``."""
    missing = sorted(required - set(mapping))
    if missing:
        raise ValueError(f"{context} is missing required field(s): {missing}")


def _strict_int(value: object, field: str, *, minimum: int = 0) -> int:
    """Return ``value`` if it is an int, not a bool, at or above ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _finite_float(
    value: object,
    field: str,
    *,
    lower: float | None = None,
    upper: float | None = None,
    lower_open: bool = False,
    upper_open: bool = False,
) -> float:
    """Return ``value`` as a finite float within the given bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    if lower is not None and (result <= lower if lower_open else result < lower):
        operator = ">" if lower_open else ">="
        raise ValueError(f"{field} must be {operator} {lower}")
    if upper is not None and (result >= upper if upper_open else result > upper):
        operator = "<" if upper_open else "<="
        raise ValueError(f"{field} must be {operator} {upper}")
    return result


def _nonempty_string(value: object, field: str) -> str:
    """Return ``value`` unchanged if it is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _categorical(value: object, field: str, allowed: frozenset[str]) -> str:
    """Return ``value`` unchanged if it exactly matches one of ``allowed``."""
    result = _nonempty_string(value, field)
    if result not in allowed:
        raise ValueError(f"{field} must be one of {tuple(sorted(allowed))}")
    return result


def _string_tuple_config(value: object, field: str) -> tuple[str, ...]:
    """Return a non-empty, unique tuple of strings from one YAML sequence."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{field} must contain non-empty strings")
    result = tuple(item for item in value if isinstance(item, str))
    if len(set(result)) != len(result):
        raise ValueError(f"{field} must not contain duplicates")
    return result


def _section_mapping(root: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return section ``name`` from a root whose fields are already validated."""
    value = root[name]
    if not isinstance(value, dict):
        raise ValueError(f"{_concern_file(name)} section {name!r} must be a mapping")
    return value


def _build_cox_fit(section: Mapping[str, Any]) -> CoxFitConfig:
    """Validate the ordered Cox Newton-Raphson ladder and return it as an immutable config."""
    raw_rungs = section["rungs"]
    if not isinstance(raw_rungs, list) or not raw_rungs:
        raise ValueError("cox_fit.rungs must be a non-empty list")
    rungs: list[CoxFitRung] = []
    for index, raw in enumerate(raw_rungs):
        context = f"cox_fit.rungs[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{context} must be a mapping")
        if any(not isinstance(key, str) for key in raw):
            raise ValueError(f"{context} keys must be strings")
        raw_mapping: dict[str, Any] = {
            key: value for key, value in raw.items() if isinstance(key, str)
        }
        _reject_unknown_keys(raw_mapping, frozenset({"name", "fit_options"}), context=context)
        _require_keys(raw_mapping, frozenset({"name", "fit_options"}), context=context)
        name = _nonempty_string(raw_mapping["name"], f"{context}.name")
        options = raw_mapping["fit_options"]
        if index == 0:
            if options is not None:
                raise ValueError("cox_fit.rungs[0].fit_options must be null")
            frozen_options = None
        else:
            if not isinstance(options, dict):
                raise ValueError(f"{context}.fit_options must be a mapping")
            if any(not isinstance(key, str) for key in options):
                raise ValueError(f"{context}.fit_options keys must be strings")
            option_mapping: dict[str, Any] = {
                key: value for key, value in options.items() if isinstance(key, str)
            }
            option_fields = frozenset({"step_size", "max_steps", "precision"})
            _reject_unknown_keys(option_mapping, option_fields, context=f"{context}.fit_options")
            _require_keys(option_mapping, option_fields, context=f"{context}.fit_options")
            frozen_options = MappingProxyType(
                {
                    "step_size": _finite_float(
                        option_mapping["step_size"],
                        f"{context}.fit_options.step_size",
                        lower=0.0,
                        upper=1.0,
                        lower_open=True,
                    ),
                    "max_steps": _strict_int(
                        option_mapping["max_steps"], f"{context}.fit_options.max_steps", minimum=1
                    ),
                    "precision": _finite_float(
                        option_mapping["precision"],
                        f"{context}.fit_options.precision",
                        lower=0.0,
                        upper=1.0,
                        lower_open=True,
                        upper_open=True,
                    ),
                }
            )
        rungs.append(CoxFitRung(name=name, fit_options=frozen_options))
    if len({rung.name for rung in rungs}) != len(rungs):
        raise ValueError("cox_fit.rungs names must be unique")
    return CoxFitConfig(rungs=tuple(rungs))


def _build_precomputed(
    value: object, clocks: Mapping[str, ClockSpec]
) -> dict[str, PrecomputedScores]:
    """Validate the provider and source columns of each cohort's precomputed clock scores.

    Every named clock must be declared in ``clocks``. The clocks of one cohort
    must share one modality and read distinct source columns. A precomputed clock
    may still have a pyaging model if pyaging scores it for another cohort.
    """
    if not isinstance(value, dict):
        raise ValueError("pyaging.precomputed must be a mapping from cohort id to its scores")
    result: dict[str, PrecomputedScores] = {}
    for cohort, raw in value.items():
        context = f"pyaging.precomputed.{cohort}"
        if not isinstance(cohort, str) or not cohort or not isinstance(raw, dict):
            raise ValueError(f"{context} must be a mapping keyed by a non-empty cohort id")
        _reject_unknown_keys(raw, _PRECOMPUTED_FIELDS, context=context)
        _require_keys(raw, _PRECOMPUTED_FIELDS, context=context)
        raw_scores = raw["scores"]
        if not isinstance(raw_scores, list) or not raw_scores:
            raise ValueError(f"{context}.scores must be a non-empty list of clocks")
        scores: list[PrecomputedScore] = []
        for index, item in enumerate(raw_scores):
            item_context = f"{context}.scores[{index}]"
            if not isinstance(item, dict):
                raise ValueError(f"{item_context} must be a mapping")
            _reject_unknown_keys(item, _PRECOMPUTED_SCORE_FIELDS, context=item_context)
            _require_keys(item, _PRECOMPUTED_SCORE_FIELDS, context=item_context)
            scores.append(
                PrecomputedScore(
                    clock=_nonempty_string(item["clock"], f"{item_context}.clock"),
                    column=_nonempty_string(item["column"], f"{item_context}.column"),
                )
            )
        named = [score.clock for score in scores]
        undeclared = sorted(set(named) - set(clocks))
        if undeclared:
            raise ValueError(f"{context}.scores names undeclared clock(s): {undeclared}")
        if len(set(named)) != len(named):
            raise ValueError(f"{context}.scores must not repeat a clock")
        if len({clocks[clock].modality for clock in named}) != 1:
            raise ValueError(f"{context}.scores must name clocks of one modality")
        if len({score.column for score in scores}) != len(scores):
            raise ValueError(f"{context}.scores must name distinct source columns")
        result[cohort] = PrecomputedScores(
            provider=_nonempty_string(raw["provider"], f"{context}.provider"),
            scores=tuple(scores),
        )
    return result


def _build_pyaging(section: Mapping[str, Any]) -> PyagingConfig:
    """Validate the clock definitions and return them as an immutable config.

    Every clock that pyaging scores has a model and appears in the list of its own
    modality. Every clock without a model (``pyaging_name: null``) appears in no
    modality list, and at least one cohort reads it precomputed (``precomputed``).
    """
    raw_clocks = section["clocks"]
    if not isinstance(raw_clocks, dict) or not raw_clocks:
        raise ValueError("pyaging.clocks must be a non-empty mapping")
    clocks: dict[str, ClockSpec] = {}
    for clock, raw in raw_clocks.items():
        context = f"pyaging.clocks.{clock}"
        if not isinstance(clock, str) or not clock or not isinstance(raw, dict):
            raise ValueError(f"{context} must be a mapping keyed by a non-empty clock id")
        _reject_unknown_keys(raw, _PYAGING_CLOCK_FIELDS, context=context)
        _require_keys(raw, _PYAGING_CLOCK_FIELDS, context=context)
        orientation = raw["orientation"]
        if type(orientation) is not int or orientation != 1:
            raise ValueError(f"{context}.orientation must be 1")
        pyaging_name = raw["pyaging_name"]
        clocks[clock] = ClockSpec(
            pyaging_name=(
                None
                if pyaging_name is None
                else _nonempty_string(pyaging_name, f"{context}.pyaging_name")
            ),
            modality=_categorical(
                raw["modality"], f"{context}.modality", frozenset(_PYAGING_MODALITIES)
            ),
            unit=_nonempty_string(raw["unit"], f"{context}.unit"),
            orientation=1,
        )
    raw_modalities = section["modalities"]
    if not isinstance(raw_modalities, dict) or set(raw_modalities) != set(_PYAGING_MODALITIES):
        raise ValueError(f"pyaging.modalities must declare exactly {_PYAGING_MODALITIES}")
    modalities = {
        modality: _string_tuple_config(raw_modalities[modality], f"pyaging.modalities.{modality}")
        for modality in _PYAGING_MODALITIES
    }
    listed: set[str] = set()
    for modality, members in modalities.items():
        undeclared = sorted(set(members) - set(clocks))
        if undeclared:
            raise ValueError(
                f"pyaging.modalities.{modality} names undeclared clock(s): {undeclared}"
            )
        foreign = sorted(clock for clock in members if clocks[clock].modality != modality)
        if foreign:
            raise ValueError(
                f"pyaging.modalities.{modality} lists clock(s) of another modality: {foreign}"
            )
        modelless = sorted(clock for clock in members if clocks[clock].pyaging_name is None)
        if modelless:
            raise ValueError(
                f"pyaging.modalities.{modality} lists clock(s) without a pyaging model: {modelless}"
            )
        listed.update(members)
    precomputed = _build_precomputed(section["precomputed"], clocks)
    read_precomputed = {clock for scores in precomputed.values() for clock in scores.clocks}
    unlisted = sorted(set(clocks) - listed - read_precomputed)
    if unlisted:
        raise ValueError(
            f"pyaging.clocks neither listed under a modality nor precomputed: {unlisted}"
        )
    unscored = sorted(
        clock for clock in set(clocks) - listed if clocks[clock].pyaging_name is not None
    )
    if unscored:
        raise ValueError(f"pyaging.clocks with a pyaging model must be listed: {unscored}")
    no_reference = _string_tuple_config(
        section["no_reference_clocks"], "pyaging.no_reference_clocks"
    )
    undeclared = sorted(set(no_reference) - set(clocks))
    if undeclared:
        raise ValueError(f"pyaging.no_reference_clocks names undeclared clock(s): {undeclared}")
    unscored_references = sorted(set(no_reference) - listed)
    if unscored_references:
        raise ValueError(
            "pyaging.no_reference_clocks names clock(s) pyaging does not score: "
            f"{unscored_references}"
        )
    return PyagingConfig(
        revision=_nonempty_string(section["revision"], "pyaging.revision"),
        imputer_strategy=_median_imputer(section["imputer_strategy"]),
        no_reference_clocks=no_reference,
        tage_human_max_lifespan_years=_positive_number(
            section["tage_human_max_lifespan_years"], "pyaging.tage_human_max_lifespan_years"
        ),
        tage_mouse_months_factor=_positive_number(
            section["tage_mouse_months_factor"], "pyaging.tage_mouse_months_factor"
        ),
        clocks=MappingProxyType(clocks),
        modalities=MappingProxyType(modalities),
        precomputed=MappingProxyType(precomputed),
        cpgpt_proxy_features=_cpgpt_proxy_features(section["cpgpt_proxy_features"]),
    )


def _cpgpt_proxy_features(value: object) -> CpGPTProxyFeatures:
    """Check that the head starts with ``age`` followed only by GrimAge2 and CpGPT proxies."""
    context = "pyaging.cpgpt_proxy_features"
    if not isinstance(value, dict) or set(value) != {"head"}:
        raise ValueError(f"{context} must be a mapping with exactly the key 'head'")
    head = _string_tuple_config(value["head"], f"{context}.head")
    if head[0] != "age":
        raise ValueError(f"{context}.head must start with age")
    foreign = [name for name in head[1:] if not name.startswith((_GRIMAGE2_PREFIX, _CPGPT_PREFIX))]
    if foreign:
        raise ValueError(f"{context}.head names inputs that are not proxies: {foreign}")
    features = CpGPTProxyFeatures(head=head)
    if not features.grimage2 or not features.proteins:
        raise ValueError(f"{context}.head needs GrimAge2 and CpGPT proxies")
    return features


def _positive_number(value: object, field: str) -> float:
    """Return a finite positive YAML number, leaving an int as an int in the recorded JSON."""
    result = _finite_float(value, field, lower=0.0, lower_open=True)
    return value if isinstance(value, int) else result


def _median_imputer(value: object) -> Literal["median"]:
    """Accept only ``'median'``, pyaging's within-column median imputation."""
    if value != "median" or not isinstance(value, str):
        raise ValueError("pyaging.imputer_strategy must be 'median'")
    return "median"


def _build_analysis_config(
    root: Mapping[str, Any], *, source_files: Mapping[str, str]
) -> AnalysisConfig:
    """Convert a YAML root with validated fields to the immutable typed config."""
    cpgpt = _section_mapping(root, "cpgpt")
    run = _section_mapping(root, "run")
    fixed = _section_mapping(root, "fixed_attacks")
    robust = _section_mapping(root, "robust_hr")
    martingale = _section_mapping(root, "martingale")
    sweeps = _section_mapping(root, "sweeps")
    quartiles = _section_mapping(root, "quartiles")
    scope = _section_mapping(root, "scope")

    cpgpt_config = CpGPTConfig(
        seed=_strict_int(cpgpt["seed"], "cpgpt.seed"),
        max_input_length=_strict_int(
            cpgpt["max_input_length"], "cpgpt.max_input_length", minimum=1
        ),
        precision=_categorical(cpgpt["precision"], "cpgpt.precision", _CPGPT_PRECISIONS),
        repeatability_dataset=_nonempty_string(
            cpgpt["repeatability_dataset"], "cpgpt.repeatability_dataset"
        ),
        repeatability_seed=_strict_int(cpgpt["repeatability_seed"], "cpgpt.repeatability_seed"),
    )
    if cpgpt_config.repeatability_seed == cpgpt_config.seed:
        raise ValueError("cpgpt.repeatability_seed must differ from cpgpt.seed")
    run_config = LoggingConfig(
        console_level=_categorical(run["console_level"], "run.console_level", _LOGGING_LEVELS),
        file_level=_categorical(run["file_level"], "run.file_level", _LOGGING_LEVELS),
    )
    fixed_config = FixedAttacksConfig(
        monotone_variant=_categorical(
            fixed["monotone_variant"], "monotone_variant", frozenset(MONOTONE_VARIANTS)
        ),
        age_blend_weight=_finite_float(
            fixed["age_blend_weight"], "age_blend_weight", lower=0.0, upper=1.0
        ),
    )
    robust_config = RobustHrConfig(
        age_basis_degree=_strict_int(robust["age_basis_degree"], "age_basis_degree", minimum=2),
        quantile_min=_finite_float(
            robust["quantile_min"],
            "quantile_min",
            lower=0,
            upper=1,
            lower_open=True,
            upper_open=True,
        ),
        quantile_max=_finite_float(
            robust["quantile_max"],
            "quantile_max",
            lower=0,
            upper=1,
            lower_open=True,
            upper_open=True,
        ),
        quantile_count=_strict_int(robust["quantile_count"], "quantile_count", minimum=3),
        solver_tolerance=_finite_float(
            robust["solver_tolerance"], "solver_tolerance", lower=0, lower_open=True
        ),
        plateau_tolerance=_finite_float(
            robust["plateau_tolerance"], "plateau_tolerance", lower=0, lower_open=True
        ),
        degeneracy_tolerance=_finite_float(
            robust["degeneracy_tolerance"], "degeneracy_tolerance", lower=0, lower_open=True
        ),
    )
    martingale_config = MartingaleConfig(
        base_seed=_strict_int(martingale["base_seed"], "base_seed"),
        n_boot=_strict_int(martingale["n_boot"], "n_boot", minimum=1),
        n_bins=_strict_int(martingale["n_bins"], "n_bins", minimum=2),
        x_grid_size=_strict_int(martingale["x_grid_size"], "x_grid_size", minimum=2),
        lowess_fraction=_finite_float(
            martingale["lowess_fraction"], "lowess_fraction", lower=0, upper=1, lower_open=True
        ),
        lowess_robust_iterations=_strict_int(
            martingale["lowess_robust_iterations"], "lowess_robust_iterations"
        ),
        lowess_delta_fraction=_finite_float(
            martingale["lowess_delta_fraction"],
            "lowess_delta_fraction",
            lower=0,
            upper=1,
            upper_open=True,
        ),
        grid_probability_min=_finite_float(
            martingale["grid_probability_min"], "grid_probability_min", lower=0, upper=1
        ),
        grid_probability_max=_finite_float(
            martingale["grid_probability_max"], "grid_probability_max", lower=0, upper=1
        ),
        bootstrap_interval_min=_finite_float(
            martingale["bootstrap_interval_min"], "bootstrap_interval_min", lower=0, upper=100
        ),
        bootstrap_interval_max=_finite_float(
            martingale["bootstrap_interval_max"], "bootstrap_interval_max", lower=0, upper=100
        ),
    )
    sweeps_config = SweepsConfig(
        monotone_variants=_string_tuple_config(sweeps["monotone_variants"], "monotone_variants"),
        log1p_doses=tuple(_strict_int(value, "log1p_doses") for value in sweeps["log1p_doses"]),
        age_blend_weights=tuple(
            _finite_float(value, "age_blend_weights", lower=0, upper=1, upper_open=True)
            for value in sweeps["age_blend_weights"]
        ),
        age_blend_doses=tuple(
            _finite_float(value, "age_blend_doses", lower=0, upper=1, upper_open=True)
            for value in sweeps["age_blend_doses"]
        ),
    )

    probabilities_value = quartiles["probabilities"]
    if not isinstance(probabilities_value, list) or len(probabilities_value) != 3:
        raise ValueError("probabilities must contain exactly three values")
    probabilities = tuple(
        _finite_float(value, "probabilities", lower=0.0, upper=1.0) for value in probabilities_value
    )
    if tuple(sorted(probabilities)) != probabilities or len(set(probabilities)) != 3:
        raise ValueError("probabilities must be strictly increasing")
    quartiles_config = QuartilesConfig(
        probabilities=(probabilities[0], probabilities[1], probabilities[2])
    )

    return AnalysisConfig(
        cpgpt=cpgpt_config,
        figure_illustration=FigureIllustrationConfig(
            **_section_mapping(root, "figure_illustration")
        ),
        run=run_config,
        fixed_attacks=fixed_config,
        robust_hr=robust_config,
        martingale=martingale_config,
        sweeps=sweeps_config,
        figure_data=FigureDataConfig(**_section_mapping(root, "figure_data")),
        quartiles=quartiles_config,
        scope=ScopeConfig(
            expected_frames=_strict_int(
                scope["expected_frames"], "scope.expected_frames", minimum=1
            ),
            expected_biological_cohorts=_strict_int(
                scope["expected_biological_cohorts"], "scope.expected_biological_cohorts", minimum=1
            ),
            expected_arms=_strict_int(scope["expected_arms"], "scope.expected_arms", minimum=1),
        ),
        pyaging=_build_pyaging(_section_mapping(root, "pyaging")),
        tcga_skcm=TcgaAnalysisConfig.from_mapping(_section_mapping(root, "tcga_skcm")),
        tcga_normal=TcgaNormalAnalysisConfig(**_section_mapping(root, "tcga_normal")),
        cox_fit=_build_cox_fit(_section_mapping(root, "cox_fit")),
        known_hr_simulation=_build_known_hr_simulation(
            _section_mapping(root, "known_hr_simulation")
        ),
        source_files=_source_files(source_files),
    )


_KNOWN_HR_SIMULATION_INTEGERS = frozenset(
    {"seed", "replicates", "truth_cohort_n", "effect_sweep_n", "stress_n"}
)


def _build_known_hr_simulation(section: Mapping[str, Any]) -> KnownHrSimulationConfig:
    """Convert the known-HR simulation section to typed values. The dataclass checks the bounds."""
    values: dict[str, Any] = {}
    for name, value in section.items():
        field = f"known_hr_simulation.{name}"
        if name in {"size_sweep_ns", "effect_sweep_true_hrs"}:
            if not isinstance(value, list):
                raise ValueError(f"{field} must be a list")
            convert = _strict_int if name == "size_sweep_ns" else _finite_float
            values[name] = tuple(convert(item, field) for item in value)
        elif name in _KNOWN_HR_SIMULATION_INTEGERS:
            values[name] = _strict_int(value, field)
        else:
            values[name] = _finite_float(value, field)
    return KnownHrSimulationConfig(**values)


def load_datasets(path: Path | None = None) -> Mapping[str, DatasetContract]:
    """Load the immutable dataset-contract registry after checking it against its closed schema.

    Args:
        path: Optional override for the YAML file to read. Defaults to
            :data:`DEFAULT_DATASETS_PATH` (``config/datasets.yaml``).

    Returns:
        Mapping[str, DatasetContract]: Immutable typed contracts sorted by identifier.

    Raises:
        ValueError: If the YAML root is not a non-empty mapping, any mapping
            has a duplicate key, the document does not match the closed
            ``datasets`` schema, or a dataset contract fails the checks in
            :func:`hrgaming.data_contracts.load_dataset_contracts`.
    """
    resolved_path = Path(path) if path is not None else DEFAULT_DATASETS_PATH
    _validate_closed_schema(_load_yaml_root(resolved_path), "datasets")
    return load_dataset_contracts(resolved_path)


def load_dataset_contracts(path: Path) -> Mapping[str, DatasetContract]:
    """Load the immutable dataset-contract registry without the closed-schema check.

    Args:
        path: Dataset-contract YAML path.

    Returns:
        Mapping[str, DatasetContract]: Immutable contracts keyed by stable dataset id.
    """
    return data_contracts.load_dataset_contracts(path)


def load_dataset_schema(path: Path) -> DatasetSchema:
    """Load one referenced immutable dataset schema."""
    return data_contracts.load_dataset_schema(path)


def validate_frame(frame: pd.DataFrame, schema: DatasetSchema) -> ValidationReport:
    """Validate a frame against a dataset schema without changing it.

    Args:
        frame: Dataframe to check. The function neither modifies nor filters it.
        schema: Immutable dataset schema.
    """
    return data_contracts.validate_frame(frame, schema)


def concern_file_paths(directory: Path = ANALYSIS_CONFIG_DIR) -> tuple[Path, ...]:
    """Return every analysis concern file in ``directory`` in concern order."""
    return tuple(Path(directory) / f"{name}.yaml" for name in ANALYSIS_CONCERNS)


def analysis_config_paths(root: Path = ROOT) -> tuple[Path, ...]:
    """Return every analysis concern file of the repository at ``root``."""
    return concern_file_paths(Path(root) / "config" / "analysis")


def _concern_file(name: str) -> str:
    """Return the repository-relative path of the file for one analysis concern."""
    return f"config/analysis/{name}.yaml"


def _source_files(value: Mapping[str, str]) -> Mapping[str, str]:
    """Check that every concern file has exactly one lowercase hex SHA-256."""
    expected = {_concern_file(name) for name in ANALYSIS_CONCERNS}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("analysis source files must name every concern file exactly once")
    for identifier, digest in value.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{identifier} source SHA-256 is invalid")
    return MappingProxyType({identifier: value[identifier] for identifier in sorted(value)})


def _yaml_mapping(payload: bytes, label: str) -> dict[str, Any]:
    """Parse YAML bytes into a non-empty mapping with no duplicate keys."""
    root = yaml.load(payload.decode("utf-8"), Loader=_DuplicateKeyCheckingLoader)
    if not isinstance(root, dict) or not root:
        raise ValueError(f"{label} root must be a non-empty mapping")
    return root


def check_analysis_layout(
    directory: Path = ANALYSIS_CONFIG_DIR,
    schema_directory: Path = ANALYSIS_SCHEMA_DIR,
    *,
    declared: Sequence[Path] | None = None,
) -> dict[str, Path]:
    """Check that each concern has exactly one file and one schema, and return the files.

    Args:
        directory: Directory holding one ``<concern>.yaml`` per concern.
        schema_directory: Directory holding one ``<concern>.schema.yaml`` per concern.
        declared: Configuration files the workflow declared, if a workflow loads
            them. Every concern file must be declared, and every declared file
            must exist in ``directory``.

    Returns:
        dict: Concern name to its file path, in concern order.

    Raises:
        ValueError: If a concern file has no schema, a schema has no concern
            file, a file is undeclared, unknown or missing, or a file holds a
            top-level key other than its own name.
    """
    directory, schema_directory = Path(directory), Path(schema_directory)
    files: dict[str, Path] = {}
    for entry in sorted(directory.iterdir()):
        if entry.suffix != ".yaml" or entry.is_symlink() or not entry.is_file():
            raise ValueError(
                f"config/analysis/ holds an entry that is not a concern file: {entry.name}"
            )
        files[entry.stem] = entry
    schemas: set[str] = set()
    for entry in sorted(schema_directory.iterdir()):
        stem = entry.name.removesuffix(".schema.yaml")
        if stem == entry.name or not entry.is_file():
            raise ValueError(f"workflow/schemas/analysis/ holds an unexpected entry: {entry.name}")
        schemas.add(stem)
    schemaless = sorted(set(files) - schemas)
    if schemaless:
        raise ValueError(f"analysis concern file(s) without a schema: {schemaless}")
    orphaned = sorted(schemas - set(files))
    if orphaned:
        raise ValueError(f"analysis schema(s) without a concern file: {orphaned}")
    unknown = sorted(set(files) - set(ANALYSIS_CONCERNS))
    if unknown:
        raise ValueError(f"undeclared analysis concern file(s): {unknown}")
    missing = sorted(set(ANALYSIS_CONCERNS) - set(files))
    if missing:
        raise ValueError(f"missing analysis concern file(s): {missing}")
    if declared is not None:
        declared_paths = tuple(Path(path).resolve() for path in declared)
        if len(set(declared_paths)) != len(declared_paths):
            raise ValueError("an analysis concern file is declared more than once")
        present = {path.resolve() for path in files.values()}
        undeclared = sorted(path.name for path in present - set(declared_paths))
        if undeclared:
            raise ValueError(f"analysis concern file(s) not declared as configfiles: {undeclared}")
        foreign = sorted(str(path) for path in set(declared_paths) - present)
        if foreign:
            raise ValueError(f"declared configfile(s) outside the concern layout: {foreign}")
    for name, path in files.items():
        keys = list(_load_yaml_root(path))
        if keys != [name]:
            raise ValueError(
                f"{_concern_file(name)} must hold only the top-level key {name!r}; found {keys}"
            )
    return {name: files[name] for name in ANALYSIS_CONCERNS}


def _read_concern_files(
    directory: Path,
    schema_directory: Path,
    *,
    declared: Sequence[Path] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Read and hash the bytes of each concern file after the layout and schema checks.

    Returns:
        tuple: The merged ``{concern: section}`` mapping and the SHA-256 of each
            concern file keyed by its repository-relative identifier.
    """
    files = check_analysis_layout(directory, schema_directory, declared=declared)
    merged: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for name, path in files.items():
        label = _concern_file(name)
        payload = path.read_bytes()
        root = _yaml_mapping(payload, label)
        if list(root) != [name]:
            raise ValueError(f"{label} must hold only the top-level key {name!r}")
        _validate_concern_section(name, root[name], schema_directory)
        merged[name] = root[name]
        hashes[label] = hashlib.sha256(payload).hexdigest()
    return merged, hashes


def _validate_concern_section(
    name: str, section: Any, schema_directory: Path = ANALYSIS_SCHEMA_DIR
) -> None:
    """Check that a concern section has exactly its declared fields, then check its schema."""
    label = _concern_file(name)
    if not isinstance(section, dict):
        raise ValueError(f"{label} section {name!r} must be a mapping")
    context = f"{label} section {name!r}"
    _reject_unknown_keys(section, _ANALYSIS_SECTION_FIELDS[name], context=context)
    _require_keys(section, _ANALYSIS_SECTION_FIELDS[name], context=context)
    _validate_closed_schema({name: section}, label, schema_directory / f"{name}.schema.yaml")


def _validate_analysis_values(values: Mapping[str, Any]) -> None:
    """Check every concern section against its exact field set and closed schema."""
    _reject_unknown_keys(values, frozenset(ANALYSIS_CONCERNS), context="analysis configuration")
    _require_keys(values, frozenset(ANALYSIS_CONCERNS), context="analysis configuration")
    for name in ANALYSIS_CONCERNS:
        _validate_concern_section(name, values[name])


def load_analysis(
    directory: Path | None = None, *, schema_directory: Path | None = None
) -> EffectiveAnalysisConfig:
    """Load and validate the analysis concern files.

    The loader checks the one-file-per-concern layout, parses each concern
    file, checks it against its closed schema and converts it to immutable typed
    records. The concern files are the only source of the stable settings.

    Args:
        directory: Optional concern-file directory. Defaults to
            :data:`ANALYSIS_CONFIG_DIR` (``config/analysis/``).
        schema_directory: Optional schema directory. Defaults to
            :data:`ANALYSIS_SCHEMA_DIR` (``workflow/schemas/analysis/``).

    Returns:
        EffectiveAnalysisConfig: Immutable typed values, the SHA-256 of each
            source file, the canonical hash and the (empty) override ledger.

    Raises:
        ValueError: If the layout is not exactly one schema-backed file per
            concern, a file holds a foreign top-level key, a section has an
            unknown or missing field or invalid value, or any mapping contains
            a duplicate key.
    """
    values, hashes = _read_concern_files(
        Path(directory) if directory is not None else ANALYSIS_CONFIG_DIR,
        Path(schema_directory) if schema_directory is not None else ANALYSIS_SCHEMA_DIR,
    )
    return analysis_from_values(values, source_files=hashes)


@lru_cache(maxsize=1)
def repository_pyaging() -> PyagingConfig:
    """Return this repository's validated ``pyaging`` concern, loaded once per process.

    Modules that need the repository's own frame inventory call this function,
    for example ``analysis_frames``, ``external_frames`` and
    ``martingale_figure_data``. Stage workers that receive an analysis config use
    its ``pyaging`` field instead.
    """
    return load_analysis().pyaging


@lru_cache(maxsize=1)
def repository_scope() -> ScopeConfig:
    """Return this repository's validated ``scope`` concern, loaded once per process.

    Only ``analysis_frames.declared_scope`` calls this function. The publication
    validators (population contract, output inventory, estimator comparison,
    conditional-percentile validation, planned PH and HR families) take their
    frame, cohort and arm counts from ``declared_scope``, so
    ``config/analysis/scope.yaml`` is the only place those counts are set.
    """
    return load_analysis().scope


def analysis_from_values(
    values: Mapping[str, Any], *, source_files: Mapping[str, str]
) -> EffectiveAnalysisConfig:
    """Validate an in-memory concern mapping and build the effective config, adding no defaults."""
    _validate_analysis_values(values)
    return _effective_analysis_config(_build_analysis_config(values, source_files=source_files), ())


def validate_workflow_configuration(
    effective: dict[str, Any],
    analysis_directory: Path,
    datasets_path: Path,
    *,
    declared: Sequence[Path] | None = None,
) -> EffectiveAnalysisConfig:
    """Reject Snakemake config overrides and layout changes before the workflow DAG is built.

    Only this function sees Snakemake's merged config mapping. Package workers
    receive the typed config it returns, which comes from the versioned files.
    """
    versioned, hashes = _read_concern_files(
        Path(analysis_directory), ANALYSIS_SCHEMA_DIR, declared=declared
    )

    def canonical(value: object) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    if canonical(effective) != canonical(versioned):
        raise ValueError("workflow configuration override differs from versioned config/analysis/")
    load_datasets(Path(datasets_path))
    return analysis_from_values(versioned, source_files=hashes)
