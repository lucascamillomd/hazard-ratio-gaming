"""Build the canonical complete-case analysis frames that the analysis scripts share.

The iterator in this module alone defines the in-repository analysis frame scope.
Each cohort's clock ids come from the modality lists of the caller's authenticated
``pyaging`` contract, or, for a cohort with precomputed scores, from its
``precomputed`` section. The publication inventory adds the external frames of
``config/external_frames.yaml`` (:mod:`hrgaming.external_frames`). Their estimates
were computed outside this repository, which holds them only as aggregate tables.
The inventory size is ``expected_frames`` in ``config/analysis/scope.yaml``.
:func:`declared_frame_keys` reads the publication inventory from the configuration
on first use, and :func:`repository_frame_keys` reads its in-repository part.
Importing the module loads no configuration or data and writes no output.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from uuid import UUID

import numpy as np
import pandas as pd

from hrgaming.configuration import (
    DEFAULT_DATASETS_PATH,
    PyagingConfig,
    ScopeConfig,
    TcgaNormalAnalysisConfig,
    load_dataset_contracts,
    repository_pyaging,
    repository_scope,
)
from hrgaming.core.hr_metrics import complete_case_mask
from hrgaming.data_contracts import (
    DatasetContract,
    DatasetSchema,
    biological_cohort,
    validate_frame,
)
from hrgaming.datasets import (
    get_endpoints,
    load_pheno,
    validate_identifier_index,
)
from hrgaming.external_frames import external_datasets, external_frame_modalities
from hrgaming.paths import (
    ROOT,
    bloodchem,
    clock_predictions,
    pheno,
    precomputed_scores,
    proteomic,
    tcga_normal_path,
    tcga_skcm_path,
    transcriptomic_scores,
)
from hrgaming.tcga_normal.clinical import PHENOTYPE_COLUMNS as _NORMAL_PHENOTYPE_COLUMNS
from hrgaming.tcga_skcm.contracts import TcgaAnalysisConfig
from hrgaming.tcga_skcm.selection import resolve_scoring_cohort

_GEO_DATASETS = (("GSE224218", "dnam", "OS"),)
PRECOMPUTED_DATASETS: tuple[str, ...] = ("NHANES_DNAM",)
"""Declared cohorts whose clock scores the data provider published precomputed, in order."""
_PRECOMPUTED_MODALITY = "dnam"
BLOODCHEM_DATASETS: tuple[str, ...] = ("NHANES_III", "NHANES_IV")
"""The declared blood-chemistry cohort identifiers, in canonical order."""
TIME_ORIGIN_DATASETS: tuple[str, ...] = (*PRECOMPUTED_DATASETS, *BLOODCHEM_DATASETS)
"""The NHANES cohorts whose follow-up may count from the household interview.

Each publishes ``<name>_time_origin.csv`` beside its analysis table.
"""
_TCGA_DATASET = "TCGA-SKCM"
_TCGA_NORMAL_DATASET = "TCGA-NORMAL"
PROTEOMIC_DATASETS: tuple[str, ...] = ("MGH_COVID19",)
"""The declared proteomic cohort identifiers, in canonical order."""
_PROTEOMIC_ENDPOINT = "mortality_28d"
_DECLARED_DATASET_ORDER = (
    tuple(dataset for dataset, _, _ in _GEO_DATASETS)
    + PRECOMPUTED_DATASETS
    + tuple(BLOODCHEM_DATASETS)
    + (_TCGA_DATASET, _TCGA_NORMAL_DATASET)
    + tuple(PROTEOMIC_DATASETS)
)
_DECLARED_DATASET_MODALITIES = MappingProxyType(
    {
        **{dataset: (modality,) for dataset, modality, _ in _GEO_DATASETS},
        **{dataset: (_PRECOMPUTED_MODALITY,) for dataset in PRECOMPUTED_DATASETS},
        **{dataset: ("bloodchem",) for dataset in BLOODCHEM_DATASETS},
        _TCGA_DATASET: ("dnam",),
        _TCGA_NORMAL_DATASET: ("transcriptomic",),
        **{dataset: ("proteomic",) for dataset in PROTEOMIC_DATASETS},
    }
)
_DECLARED_DATASET_ENDPOINTS = MappingProxyType(
    {
        **{dataset: endpoint for dataset, _, endpoint in _GEO_DATASETS},
        **{dataset: "mortality" for dataset in PRECOMPUTED_DATASETS},
        **{dataset: "mortality" for dataset in BLOODCHEM_DATASETS},
        _TCGA_DATASET: "post_collection_survival",
        _TCGA_NORMAL_DATASET: "overall_survival_from_diagnosis",
        **{dataset: _PROTEOMIC_ENDPOINT for dataset in PROTEOMIC_DATASETS},
    }
)


_NHANES_III_CLOCKS = ("phenoage", "kdm")


def cohort_clocks(pyaging: PyagingConfig) -> Mapping[str, tuple[str, ...]]:
    """Return each cohort's clocks as the given ``pyaging`` contract declares them.

    A cohort scored with pyaging takes its modality's list; a cohort with
    precomputed scores takes the clocks its ``precomputed`` entry names.

    Raises:
        ValueError: If the NHANES III clocks are not blood-chemistry clocks, the
            contract's precomputed cohorts differ from :data:`PRECOMPUTED_DATASETS`,
            or a precomputed cohort names clocks of another modality.
    """
    modalities = pyaging.modalities
    undeclared = sorted(set(_NHANES_III_CLOCKS) - set(modalities["bloodchem"]))
    if undeclared:
        raise ValueError(f"NHANES_III clock(s) not declared as bloodchem clocks: {undeclared}")
    if tuple(sorted(pyaging.precomputed)) != tuple(sorted(PRECOMPUTED_DATASETS)):
        raise ValueError(
            f"pyaging.precomputed must declare exactly the cohorts {list(PRECOMPUTED_DATASETS)}"
        )
    for dataset in PRECOMPUTED_DATASETS:
        foreign = sorted(
            clock
            for clock in pyaging.precomputed[dataset].clocks
            if pyaging.clocks[clock].modality != _PRECOMPUTED_MODALITY
        )
        if foreign:
            raise ValueError(
                f"{dataset} precomputed clock(s) are not {_PRECOMPUTED_MODALITY}: {foreign}"
            )
    return MappingProxyType(
        {
            **{dataset: modalities[modality] for dataset, modality, _ in _GEO_DATASETS},
            **{dataset: pyaging.precomputed[dataset].clocks for dataset in PRECOMPUTED_DATASETS},
            "NHANES_III": tuple(
                clock for clock in modalities["bloodchem"] if clock in _NHANES_III_CLOCKS
            ),
            "NHANES_IV": modalities["bloodchem"],
            _TCGA_DATASET: modalities["dnam"],
            _TCGA_NORMAL_DATASET: modalities["transcriptomic"],
            **{dataset: modalities["proteomic"] for dataset in PROTEOMIC_DATASETS},
        }
    )


def frame_modalities(pyaging: PyagingConfig) -> Mapping[tuple[str, str], str]:
    """Return the modality of every dataset/clock frame that the given contract declares."""
    by_cohort = cohort_clocks(pyaging)
    return MappingProxyType(
        {
            (dataset, clock): pyaging.clocks[clock].modality
            for dataset in _DECLARED_DATASET_ORDER
            for clock in by_cohort[dataset]
        }
    )


def frame_keys(pyaging: PyagingConfig) -> tuple[tuple[str, str], ...]:
    """Return the canonical dataset/clock order that the given contract declares."""
    return tuple(frame_modalities(pyaging))


@lru_cache(maxsize=1)
def _repository_frame_modalities() -> Mapping[tuple[str, str], str]:
    """Read the in-repository frame inventory on first use and cache it."""
    return frame_modalities(repository_pyaging())


@lru_cache(maxsize=1)
def _publication_frame_modalities() -> Mapping[tuple[str, str], str]:
    """Return the in-repository frames followed by the external frames, cached after one read."""
    repository = _repository_frame_modalities()
    external = external_frame_modalities()
    overlap = sorted(set(repository) & set(external))
    if overlap or set(external_dataset_order()) & set(_DECLARED_DATASET_ORDER):
        raise ValueError(f"external frames repeat in-repository frames: {overlap}")
    return MappingProxyType({**repository, **external})


def external_dataset_order() -> tuple[str, ...]:
    """Return the external datasets in publication order (``config/external_frames.yaml``)."""
    return tuple(dataset.dataset for dataset in external_datasets())


def require_repository_scope(pyaging: PyagingConfig) -> None:
    """Raise if the given contract's frames differ from the in-repository inventory.

    Stage workers build and fit frames from their authenticated analysis root, while
    the figure registry and published-table validators check against the repository
    inventory. Entry points call this function so that the two cannot disagree
    without an error.
    """
    if tuple(frame_modalities(pyaging).items()) != tuple(repository_frame_modalities().items()):
        raise ValueError("analysis pyaging frame scope differs from the repository inventory")


def declared_scope() -> ScopeConfig:
    """Return the repository publication scope counts (``config/analysis/scope.yaml``).

    No other module reads the repository scope. Validators of the published
    inventory read the counts here, next to the frame inventory.

    Raises:
        ValueError: If ``expected_frames`` differs from the publication inventory.
    """
    scope = repository_scope()
    if scope.expected_frames != len(_publication_frame_modalities()):
        raise ValueError(
            f"scope.expected_frames is {scope.expected_frames}, but the publication "
            f"inventory holds {len(_publication_frame_modalities())} frames"
        )
    return scope


def repository_dataset_order() -> tuple[str, ...]:
    """Return the in-repository cohorts in canonical order without loading any data."""
    return _DECLARED_DATASET_ORDER


def repository_frame_modalities() -> Mapping[tuple[str, str], str]:
    """Return the modality of each in-repository frame, that is, each frame built from ``data/``."""
    return _repository_frame_modalities()


def repository_frame_keys() -> tuple[tuple[str, str], ...]:
    """Return the in-repository frames in canonical order."""
    return tuple(_repository_frame_modalities())


def external_frame_keys() -> tuple[tuple[str, str], ...]:
    """Return the external frames in publication order."""
    return tuple(external_frame_modalities())


def declared_dataset_order() -> tuple[str, ...]:
    """Return the publication cohort order: in-repository cohorts, then external ones."""
    return (*_DECLARED_DATASET_ORDER, *external_dataset_order())


def declared_dataset_modalities() -> Mapping[str, tuple[str, ...]]:
    """Return the read-only publication cohort-to-modality declaration."""
    return MappingProxyType(
        {
            **_DECLARED_DATASET_MODALITIES,
            **{dataset.dataset: (dataset.modality,) for dataset in external_datasets()},
        }
    )


def declared_frame_modalities() -> Mapping[tuple[str, str], str]:
    """Return the repository publication inventory's modality for each frame.

    The figure registry and published-table validators check against this
    inventory, which lists the in-repository frames and then the external frames.
    Workers that hold an analysis root use :func:`frame_modalities`.
    """
    return _publication_frame_modalities()


def declared_dataset_endpoints() -> Mapping[str, str]:
    """Return the read-only publication cohort-to-endpoint declaration."""
    return MappingProxyType(
        {
            **_DECLARED_DATASET_ENDPOINTS,
            **{dataset.dataset: dataset.endpoint for dataset in external_datasets()},
        }
    )


def declared_biological_cohorts() -> Mapping[str, str]:
    """Return each publication cohort's biological cohort, from the registry's ``dependence``.

    A cohort whose participants come from another registered cohort maps to that
    cohort. Examples are NHANES_DNAM, drawn from NHANES_IV, and the MESA AF and
    RNA-seq frames, drawn from the MESA proteomic cohort. Every other cohort maps
    to itself.
    """
    contracts = _dataset_contracts()
    return MappingProxyType(
        {dataset: biological_cohort(contracts, dataset) for dataset in declared_dataset_order()}
    )


def declared_frame_keys() -> tuple[tuple[str, str], ...]:
    """Return the repository publication inventory's dataset/clock order.

    Workers that hold an analysis root use :func:`frame_keys` instead.
    """
    return tuple(_publication_frame_modalities())


_EVENT_CODING = "0=censored, 1=event"
_TCGA_SELECTED_COLUMNS = (
    "case_id",
    "sample_id",
    "sample_type",
    "sample_type_precedence_rank",
    "case_tie_break_rank",
    "rna_file_id",
    "rna_analyte_id",
    "rna_aliquot_id",
    "dnam_file_id",
    "dnam_analyte_id",
    "dnam_aliquot_id",
)
_TCGA_PHENOTYPE_COLUMNS = (
    "case_id",
    "sample_id",
    "age_years",
    "time_days",
    "event",
    "sex_at_birth",
)
_TCGA_CLINICAL_EXCLUSION_COLUMNS = (
    "case_id",
    "sample_id",
    "exclusion_stage",
    "exclusion_reason",
    "offending_source_fields",
)
_TCGA_CLINICAL_EXCLUSION_CODES = frozenset(
    {
        (
            "clinical_endpoint",
            "dead_without_valid_death_interval",
            "demographic.days_to_death",
        ),
        (
            "clinical_endpoint",
            "missing_collection_time",
            "samples.days_to_collection",
        ),
        (
            "clinical_endpoint",
            "nonpositive_post_collection_time",
            "demographic.days_to_death|samples.days_to_collection",
        ),
        (
            "clinical_endpoint",
            "nonpositive_post_collection_time",
            "latest_valid_follow_up_day|samples.days_to_collection",
        ),
    }
)
_TCGA_SELECTED_UUID_COLUMNS = (
    "case_id",
    "sample_id",
    "rna_file_id",
    "rna_analyte_id",
    "rna_aliquot_id",
    "dnam_file_id",
    "dnam_analyte_id",
    "dnam_aliquot_id",
)


@lru_cache(maxsize=1)
def _dataset_contracts() -> Mapping[str, DatasetContract]:
    """Load the dataset registry once and cache it for every reader."""
    return load_dataset_contracts(DEFAULT_DATASETS_PATH)


def _contract(dataset: str) -> DatasetContract:
    """Return the declared contract for ``dataset``, or raise an error that names it."""
    try:
        return _dataset_contracts()[dataset]
    except KeyError as error:
        raise ValueError(f"{dataset} has no declared dataset contract") from error


def _validate_canonical_table(frame: pd.DataFrame, schema: DatasetSchema, *, boundary: str) -> None:
    """Check ``frame`` against ``schema`` without changing it.

    Any violations are reported together in one ValueError.
    """
    observed = frame.copy(deep=False)
    observed.attrs = dict(frame.attrs)
    observed.attrs["units"] = {
        field.name: field.unit for field in schema.fields if field.unit is not None
    }
    report = validate_frame(observed, schema)
    if report.violations:
        detail = "; ".join(
            f"{violation.code}({','.join(violation.fields)}):{violation.count}"
            for violation in report.violations
        )
        raise ValueError(f"{schema.dataset_id} {boundary} schema violation: {detail}")


@dataclass(frozen=True, slots=True, eq=False)
class _ImmutableCounts(Mapping[str, int]):
    """Read-only mapping backed by a tuple, so that it can be pickled."""

    _items: tuple[tuple[str, int], ...]

    def __getitem__(self, key: str) -> int:
        for item_key, value in self._items:
            if item_key == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

    def __hash__(self) -> int:
        return hash(self._items)


def _immutable_counts(values: Mapping[str, int], *, label: str) -> Mapping[str, int]:
    """Return a validated read-only count mapping sorted by key."""
    normalized: dict[str, int] = {}
    for key, value in sorted(values.items()):
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} keys must be non-empty strings")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{label} values must be non-negative integers")
        count = int(value)
        if count < 0:
            raise ValueError(f"{label} values must be non-negative integers")
        normalized[key] = count
    return _ImmutableCounts(tuple(normalized.items()))


@dataclass(frozen=True)
class PopulationAccounting:
    """Immutable pre-exclusion accounting for one analysis population."""

    input_rows: int
    permitted_missing_counts: Mapping[str, int]
    complete_case_mask_sha256: str
    exclusions_by_reason: Mapping[str, int]
    source_path_identity: tuple[str, ...]
    endpoint: str
    event_coding: str

    def __post_init__(self) -> None:
        """Normalize nested containers and reject incomplete accounting."""
        if isinstance(self.input_rows, (bool, np.bool_)) or not isinstance(
            self.input_rows, (int, np.integer)
        ):
            raise ValueError("population accounting input_rows must be a non-negative integer")
        if int(self.input_rows) < 0:
            raise ValueError("population accounting input_rows must be a non-negative integer")
        object.__setattr__(self, "input_rows", int(self.input_rows))
        object.__setattr__(
            self,
            "permitted_missing_counts",
            _immutable_counts(
                self.permitted_missing_counts,
                label="population accounting permitted_missing_counts",
            ),
        )
        object.__setattr__(
            self,
            "exclusions_by_reason",
            _immutable_counts(
                self.exclusions_by_reason,
                label="population accounting exclusions_by_reason",
            ),
        )
        digest = self.complete_case_mask_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("complete-case mask identity must be a lowercase SHA-256 digest")
        paths = tuple(str(path) for path in self.source_path_identity)
        if not paths or any(not path for path in paths):
            raise ValueError("population accounting source path identity must be non-empty")
        object.__setattr__(self, "source_path_identity", paths)
        if not isinstance(self.endpoint, str) or not self.endpoint:
            raise ValueError("population accounting endpoint must be non-empty")
        if not isinstance(self.event_coding, str) or not self.event_coding:
            raise ValueError("population accounting event coding must be non-empty")


@dataclass(frozen=True)
class AnalysisFrame:
    """One final complete-case score and survival analysis frame.

    Every array is already restricted to one shared mask of finite values with
    positive time. ``score`` is the raw clock score multiplied by ``orientation``,
    the clock's fixed orientation declared in ``config/analysis/pyaging.yaml``.
    ``subject_id`` holds the unique identifier from the source data, which
    deterministic tie-breaking uses. It never comes from input row position.
    """

    dataset: str
    modality: str
    clock: str
    endpoint: str
    score: np.ndarray
    time: np.ndarray
    event: np.ndarray
    age: np.ndarray
    subject_id: np.ndarray
    orientation: float
    n: int
    n_events: int
    population_accounting: PopulationAccounting | None = None

    def __post_init__(self) -> None:
        """Validate identifiers and the optional immutable accounting record."""
        score = np.asarray(self.score)
        if score.ndim != 1:
            raise ValueError("AnalysisFrame score must be one-dimensional")
        object.__setattr__(self, "score", score)
        subject_id = _validate_subject_ids(
            self.subject_id,
            expected_length=len(score),
            context=f"{self.dataset} AnalysisFrame",
        )
        object.__setattr__(self, "subject_id", subject_id)
        if self.population_accounting is not None:
            if not isinstance(self.population_accounting, PopulationAccounting):
                raise TypeError("population_accounting must be PopulationAccounting or None")
            if self.population_accounting.endpoint != self.endpoint:
                raise ValueError("population accounting endpoint must equal the frame endpoint")

    @property
    def accounting(self) -> PopulationAccounting | None:
        """Return ``population_accounting`` under a shorter name."""
        return self.population_accounting


def _mask_hash(mask: np.ndarray) -> str:
    """Return the SHA-256 of a Boolean mask written as newline-separated 0 and 1 values."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("complete-case mask must be one-dimensional")
    payload = "\n".join("1" if value else "0" for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_path_identity(paths: Iterable[str | Path]) -> tuple[str, ...]:
    """Return repository-relative POSIX paths for the declared source paths."""
    identities: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            if path == Path(".") or ".." in path.parts:
                raise ValueError("source path identity must be a contained repository path")
            identities.append(path.as_posix())
            continue

        physical_path = path.resolve(strict=False)
        for logical_root in (Path("."), Path("data/processed")):
            physical_root = (ROOT / logical_root).resolve(strict=False)
            try:
                suffix = physical_path.relative_to(physical_root)
            except ValueError:
                continue
            logical_path = logical_root / suffix
            if (ROOT / logical_path).resolve(strict=False) != physical_path:
                raise ValueError("source path identity does not match its repository path")
            identities.append(logical_path.as_posix())
            break
        else:
            raise ValueError("source path identity must be a contained repository path")
    return tuple(identities)


def _missing_counts(
    score: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray,
) -> dict[str, int]:
    """Count permitted non-finite values before complete-case restriction."""
    return {
        "score": int((~np.isfinite(score)).sum()),
        "time": int((~np.isfinite(time)).sum()),
        "event": int((~np.isfinite(event)).sum()),
        "age": int((~np.isfinite(age)).sum()),
    }


def _exclusion_counts(
    score: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray,
    mask: np.ndarray,
    complete_mask: np.ndarray,
) -> dict[str, int]:
    """Count the subjects excluded for each reason without changing the selected mask."""
    return {
        "excluded_any": int((~mask).sum()),
        "nonfinite_score": int((~np.isfinite(score)).sum()),
        "nonfinite_time": int((~np.isfinite(time)).sum()),
        "nonfinite_event": int((~np.isfinite(event)).sum()),
        "nonfinite_age": int((~np.isfinite(age)).sum()),
        "nonpositive_time": int((np.isfinite(time) & (time <= 0)).sum()),
        "shared_complete_case": int((complete_mask & ~mask).sum()),
    }


def _validate_subject_ids(
    subject_id: np.ndarray,
    *,
    expected_length: int,
    context: str,
) -> np.ndarray:
    """Return unique non-missing source identifiers as a one-dimensional string array."""
    values = np.asarray(subject_id)
    if values.ndim != 1:
        raise ValueError(f"{context} subject_id must be one-dimensional")
    if len(values) != expected_length:
        raise ValueError(
            f"{context} subject_id length must equal {expected_length}, found {len(values)}"
        )
    if pd.isna(values).any():
        raise ValueError(f"{context} subject_id must not contain missing values")

    normalized = np.asarray([str(value) for value in values], dtype=str)
    if np.any(np.char.strip(normalized) == ""):
        raise ValueError(f"{context} subject_id must not contain empty values")
    if len(np.unique(normalized)) != len(normalized):
        raise ValueError(f"{context} subject_id must be unique")
    return normalized


def _join_one_to_one(
    phenotype: pd.DataFrame,
    scores: pd.DataFrame,
    dataset: str,
) -> pd.DataFrame:
    """Join phenotype and score rows after enforcing unique string identifiers."""
    if not phenotype.index.is_unique:
        raise ValueError(f"{dataset} phenotype index must be unique")
    if not scores.index.is_unique:
        raise ValueError(f"{dataset} score index must be unique")
    validate_identifier_index(phenotype, dataset, "phenotype")
    validate_identifier_index(scores, dataset, "score")
    phenotype = phenotype.copy()
    scores = scores.copy()
    phenotype.index = phenotype.index.astype(str)
    scores.index = scores.index.astype(str)
    phenotype_only = phenotype.index.difference(scores.index)
    score_only = scores.index.difference(phenotype.index)
    if len(phenotype_only) or len(score_only):
        raise ValueError(
            f"{dataset} unmatched join keys: phenotype={len(phenotype_only)}, "
            f"scores={len(score_only)}"
        )
    return phenotype.join(scores, how="left", validate="one_to_one").loc[phenotype.index]


def _require_expected_clocks(
    dataset: str,
    available_columns: Iterable[str],
    expected_clocks: Iterable[str],
) -> tuple[str, ...]:
    """Return declared clocks or raise when a cohort score column is missing."""
    available = set(available_columns)
    expected = tuple(expected_clocks)
    missing = [clock for clock in expected if clock not in available]
    if missing:
        raise ValueError(f"{dataset} is missing expected clocks: {', '.join(missing)}")
    return expected


def _validate_frame_keys(
    keys: Iterable[tuple[str, str]],
    expected_keys: frozenset[tuple[str, str]],
) -> None:
    """Require the exact declared dataset/clock keys with no duplicates."""
    key_list = list(keys)
    counts = Counter(key_list)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    actual_keys = set(key_list)
    if duplicates or actual_keys != expected_keys:
        missing = sorted(expected_keys.difference(actual_keys))
        extra = sorted(actual_keys.difference(expected_keys))
        raise ValueError(
            "canonical analysis frame key set mismatch: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}"
        )


def shared_complete_case_mask(
    scores: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray | None = None,
) -> np.ndarray:
    """Return one complete-case cohort shared by every compared clock.

    This function does not impute clock scores. Single imputation of a derived
    predictor would shrink its variance and would treat imputed values as observed
    in the Cox model. Restricting to the intersection gives every within-dataset
    clock comparison the same subjects and the same events.
    """
    score_matrix = np.asarray(scores, dtype=float)
    if score_matrix.ndim == 1:
        score_matrix = score_matrix[:, None]
    if score_matrix.ndim != 2 or score_matrix.shape[1] == 0:
        raise ValueError("scores must be a non-empty subjects-by-clocks matrix")
    mask = complete_case_mask(score_matrix[:, 0], time, event, age)
    if score_matrix.shape[0] != len(mask):
        raise ValueError("scores, time, event, and age must have equal length")
    return mask & np.isfinite(score_matrix).all(axis=1)


def _finalize_frame(
    dataset: str,
    modality: str,
    clock: str,
    endpoint: str,
    score: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray,
    subject_id: np.ndarray,
    shared_mask: np.ndarray | None = None,
    *,
    orientation: float,
    permitted_missing_counts: Mapping[str, int] | None = None,
    source_path_identity: Iterable[str | Path] = ("unspecified",),
    population_accounting: PopulationAccounting | None = None,
) -> AnalysisFrame | None:
    """Apply the complete-case mask and the clock's orientation, or return ``None`` if empty."""
    raw_score = np.asarray(score, dtype=float)
    raw_time = np.asarray(time, dtype=float)
    raw_event = np.asarray(event, dtype=float)
    raw_age = np.asarray(age, dtype=float)
    raw_subject_id = _validate_subject_ids(
        subject_id,
        expected_length=len(raw_score),
        context=f"{dataset} source",
    )
    complete_mask = complete_case_mask(raw_score, raw_time, raw_event, raw_age)
    if shared_mask is None:
        mask = complete_mask
    else:
        mask = np.asarray(shared_mask, dtype=bool).copy()
        if mask.ndim != 1 or len(mask) != len(raw_score):
            raise ValueError("shared complete-case mask must match the frame length")
        mask &= complete_mask
    if not np.any(mask):
        return None

    final_score = raw_score[mask]
    final_time = raw_time[mask]
    final_event = raw_event[mask]
    final_age = raw_age[mask]
    final_subject_id = raw_subject_id[mask]
    orientation = float(orientation)
    final_score = orientation * final_score
    if population_accounting is None:
        population_accounting = PopulationAccounting(
            input_rows=len(raw_score),
            permitted_missing_counts=(
                _missing_counts(raw_score, raw_time, raw_event, raw_age)
                if permitted_missing_counts is None
                else permitted_missing_counts
            ),
            complete_case_mask_sha256=_mask_hash(mask),
            exclusions_by_reason=_exclusion_counts(
                raw_score,
                raw_time,
                raw_event,
                raw_age,
                mask,
                complete_mask,
            ),
            source_path_identity=_source_path_identity(source_path_identity),
            endpoint=endpoint,
            event_coding=_EVENT_CODING,
        )
    return AnalysisFrame(
        dataset=dataset,
        modality=modality,
        clock=clock,
        endpoint=endpoint,
        score=final_score,
        time=final_time,
        event=final_event,
        age=final_age,
        subject_id=final_subject_id,
        orientation=orientation,
        n=len(final_score),
        n_events=int(final_event.sum()),
        population_accounting=population_accounting,
    )


def _frame_missing_counts(
    age: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    score_matrix: np.ndarray,
    clocks: tuple[str, ...],
) -> dict[str, int]:
    """Count missing analysis inputs before the shared complete-case exclusion."""
    return {
        "age": int((~np.isfinite(age)).sum()),
        "event": int((~np.isfinite(event)).sum()),
        "time": int((~np.isfinite(time)).sum()),
        **{
            f"score:{clock_name}": int((~np.isfinite(score_matrix[:, index])).sum())
            for index, clock_name in enumerate(clocks)
        },
    }


def _iter_geo_frames(
    dataset: str, modality: str, endpoint: str, pyaging: PyagingConfig
) -> Iterator[AnalysisFrame]:
    """Yield every declared clock frame for one GEO dataset."""
    phenotype = load_pheno(dataset)
    score_path = clock_predictions(dataset)
    scores = pd.read_csv(score_path, index_col=0)
    clocks = _require_expected_clocks(dataset, scores.columns, cohort_clocks(pyaging)[dataset])
    joined = _join_one_to_one(phenotype, scores, dataset)
    canonical = joined.reset_index()
    canonical = canonical.rename(columns={canonical.columns[0]: "gsm"})
    _validate_canonical_table(canonical, _contract(dataset).schema, boundary="joined pre-exclusion")

    endpoints = get_endpoints(joined)
    if endpoint not in endpoints:
        raise ValueError(f"{dataset} does not contain configured endpoint {endpoint!r}")
    if "age" not in joined:
        raise ValueError(f"{dataset} does not contain chronological age")
    time, event = endpoints[endpoint]
    age = joined["age"].to_numpy(dtype=float)
    subject_id = joined.index.to_numpy(dtype=str)
    score_matrix = joined.loc[:, clocks].to_numpy(dtype=float)
    shared_mask = shared_complete_case_mask(score_matrix, time, event, age)
    permitted_missing_counts = _frame_missing_counts(age, event, time, score_matrix, clocks)

    for clock in clocks:
        frame = _finalize_frame(
            dataset,
            modality,
            clock,
            endpoint,
            joined[clock].to_numpy(dtype=float),
            time,
            event,
            age,
            subject_id,
            shared_mask,
            orientation=pyaging.clocks[clock].orientation,
            permitted_missing_counts=permitted_missing_counts,
            source_path_identity=(pheno(dataset), score_path),
        )
        if frame is not None:
            yield frame


def _iter_table_frames(
    dataset: str,
    pyaging: PyagingConfig,
    *,
    path: Path,
    modality: str,
    endpoint: str,
    text_columns: tuple[str, ...] = (),
    validate_boundary: Callable[[pd.DataFrame], None] | None = None,
) -> Iterator[AnalysisFrame]:
    """Yield every declared clock frame for one single-table cohort.

    The table carries ``sampleID``, ``age``, ``time``, ``event`` and one column per
    clock. All clocks share one complete-case mask. The function reads
    ``text_columns`` as strings instead of inferring their type.
    """
    cohort = pd.read_csv(path, dtype={column: str for column in text_columns})
    _validate_canonical_table(cohort, _contract(dataset).schema, boundary="analysis-source")
    if validate_boundary is not None:
        validate_boundary(cohort)
    clocks = _require_expected_clocks(dataset, cohort.columns, cohort_clocks(pyaging)[dataset])
    time = cohort["time"].to_numpy(dtype=float)
    event = cohort["event"].to_numpy(dtype=float)
    age = cohort["age"].to_numpy(dtype=float)
    if "sampleID" not in cohort:
        raise ValueError(f"{dataset} does not contain the source-stable sampleID column")
    subject_id = cohort["sampleID"].to_numpy()
    score_matrix = cohort.loc[:, clocks].to_numpy(dtype=float)
    shared_mask = shared_complete_case_mask(score_matrix, time, event, age)
    permitted_missing_counts = _frame_missing_counts(age, event, time, score_matrix, clocks)
    for clock in clocks:
        frame = _finalize_frame(
            dataset,
            modality,
            clock,
            endpoint,
            cohort[clock].to_numpy(dtype=float),
            time,
            event,
            age,
            subject_id,
            shared_mask,
            orientation=pyaging.clocks[clock].orientation,
            permitted_missing_counts=permitted_missing_counts,
            source_path_identity=(path,),
        )
        if frame is not None:
            yield frame


def _iter_precomputed_frames(dataset: str, pyaging: PyagingConfig) -> Iterator[AnalysisFrame]:
    """Yield every declared clock frame for one cohort with precomputed scores."""
    return _iter_table_frames(
        dataset,
        pyaging,
        path=precomputed_scores(dataset),
        modality=_PRECOMPUTED_MODALITY,
        endpoint=_DECLARED_DATASET_ENDPOINTS[dataset],
        validate_boundary=_nhanes_cycle_boundary(dataset),
    )


def _iter_bloodchem_frames(dataset: str, pyaging: PyagingConfig) -> Iterator[AnalysisFrame]:
    """Yield every declared clock frame for one blood-chemistry cohort."""
    return _iter_table_frames(
        dataset,
        pyaging,
        path=bloodchem(dataset),
        modality="bloodchem",
        endpoint="mortality",
        validate_boundary=_nhanes_cycle_boundary(dataset) if dataset == "NHANES_IV" else None,
    )


def _iter_proteomic_frames(dataset: str, pyaging: PyagingConfig) -> Iterator[AnalysisFrame]:
    """Yield every declared clock frame for one proteomic cohort.

    The function reads ``sampleID`` as text so that zero-padded identifiers keep
    their leading zeros.
    """
    return _iter_table_frames(
        dataset,
        pyaging,
        path=proteomic(dataset),
        modality="proteomic",
        endpoint=_PROTEOMIC_ENDPOINT,
        text_columns=("sampleID",),
    )


def _nhanes_cycle_boundary(dataset: str) -> Callable[[pd.DataFrame], None]:
    """Return the check that every ``sampleID`` starts with its ``{wave_year}_`` cycle."""

    def validate(cohort: pd.DataFrame) -> None:
        prefix = cohort["wave_year"].astype(str) + "_"
        sample_id = cohort["sampleID"].astype(str)
        if not all(value.startswith(start) for value, start in zip(sample_id, prefix, strict=True)):
            raise ValueError(f"{dataset} sampleID/wave_year consistency violation")

    return validate


def _tcga_identifier_table(
    frame: pd.DataFrame,
    *,
    label: str,
    required_columns: Iterable[str],
    missing_phrase: str = " required",
) -> pd.DataFrame:
    """Return a copy of ``frame`` after checking that ``sample_id`` is unique and nonblank."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"TCGA-SKCM {label} must be a nonempty table")
    required = tuple(required_columns)
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(
            f"TCGA-SKCM {label} is missing{missing_phrase} columns: {', '.join(missing)}"
        )
    result = frame.copy()
    identifiers = result["sample_id"]
    if identifiers.isna().any():
        raise ValueError(f"TCGA-SKCM {label} sample identifiers must be nonmissing and unique")
    result["sample_id"] = identifiers.astype(str)
    if (result["sample_id"].str.strip() == "").any() or result["sample_id"].duplicated().any():
        raise ValueError(f"TCGA-SKCM {label} sample identifiers must be nonmissing and unique")
    return result


def _tcga_score_table(
    frame: pd.DataFrame,
    *,
    label: str,
    clocks: tuple[str, ...],
    expected_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Validate one TCGA score table and return it in scoring-cohort order."""
    validated = _tcga_identifier_table(
        frame,
        label=label,
        required_columns=("sample_id", *clocks),
        missing_phrase=" expected clocks required",
    )
    if validated.columns.tolist() != ["sample_id", *clocks]:
        raise ValueError(f"TCGA-SKCM {label} must contain exactly sample_id and canonical clocks")
    observed_ids = tuple(validated["sample_id"])
    if set(observed_ids) != set(expected_ids) or len(observed_ids) != len(expected_ids):
        raise ValueError(f"TCGA-SKCM {label} sample set mismatch with scoring cohort")
    indexed = validated.set_index("sample_id").loc[list(expected_ids), list(clocks)]
    numeric = indexed.apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"TCGA-SKCM {label} scores must be finite for every scoring case")
    return numeric


def _validate_tcga_clinical_partition(
    selected: pd.DataFrame,
    phenotype: pd.DataFrame,
    exclusions: pd.DataFrame,
) -> None:
    """Require the coded exclusions to be exactly the selected cases not included, in order."""
    if tuple(exclusions.columns) != _TCGA_CLINICAL_EXCLUSION_COLUMNS:
        raise ValueError("TCGA-SKCM clinical exclusion exact column contract drift")
    selected_keys = selected.loc[:, ["case_id", "sample_id"]].astype(str)
    included_keys = phenotype.loc[:, ["case_id", "sample_id"]].astype(str)
    excluded_keys = exclusions.loc[:, ["case_id", "sample_id"]].astype(str)
    if (
        exclusions.empty
        or exclusions.isna().to_numpy().any()
        or excluded_keys.duplicated().any()
        or excluded_keys["case_id"].duplicated().any()
        or excluded_keys["sample_id"].duplicated().any()
        or any(
            exclusions[column].astype(str).str.strip().eq("").any()
            for column in _TCGA_CLINICAL_EXCLUSION_COLUMNS
        )
    ):
        raise ValueError("TCGA-SKCM clinical exclusion rows must be complete and unique")
    coded_rows = exclusions.loc[
        :, ["exclusion_stage", "exclusion_reason", "offending_source_fields"]
    ]
    if any(
        tuple(row) not in _TCGA_CLINICAL_EXCLUSION_CODES for row in coded_rows.itertuples(False)
    ):
        raise ValueError("TCGA-SKCM clinical exclusion reason/source code drift")
    included_ids = set(included_keys["sample_id"])
    expected = selected_keys.loc[~selected_keys["sample_id"].isin(included_ids)].reset_index(
        drop=True
    )
    if not excluded_keys.reset_index(drop=True).equals(expected):
        raise ValueError(
            "TCGA-SKCM clinical exclusion keys/order must equal the selected-ledger complement"
        )
    if included_ids.intersection(excluded_keys["sample_id"]):
        raise ValueError("TCGA-SKCM clinical exclusion and included identifiers overlap")
    if len(included_keys) + len(excluded_keys) != len(selected_keys):
        raise ValueError("TCGA-SKCM clinical exclusion partition does not reconcile selected rows")


def _validate_tcga_selected_ledger(
    selected: pd.DataFrame,
    *,
    sample_type_precedence: tuple[str, ...],
    expected_rows: int,
) -> None:
    """Validate every column of the selected-sample ledger before analysis."""
    if tuple(selected.columns) != _TCGA_SELECTED_COLUMNS:
        raise ValueError("TCGA-SKCM selected ledger exact column contract drift")
    if len(selected) != expected_rows:
        raise ValueError(
            f"TCGA-SKCM selected ledger must contain exactly {expected_rows} samples, "
            f"found {len(selected)}"
        )
    for column in _TCGA_SELECTED_UUID_COLUMNS:
        values = selected[column]
        if values.isna().any() or values.duplicated().any():
            raise ValueError(f"TCGA-SKCM selected ledger {column} must be complete and unique")
        for value in values:
            if type(value) is not str or not value.strip():
                raise ValueError(
                    f"TCGA-SKCM selected ledger {column} must contain canonical UUID strings"
                )
            try:
                parsed = UUID(value)
            except ValueError as error:
                raise ValueError(
                    f"TCGA-SKCM selected ledger {column} must contain canonical UUID strings"
                ) from error
            if str(parsed) != value:
                raise ValueError(
                    f"TCGA-SKCM selected ledger {column} must contain canonical lowercase UUIDs"
                )
    sample_types = selected["sample_type"]
    if (
        sample_types.isna().any()
        or any(type(value) is not str or not value.strip() for value in sample_types)
        or not sample_types.isin(sample_type_precedence).all()
    ):
        raise ValueError(
            "TCGA-SKCM selected ledger sample_type must use configured precedence labels"
        )
    expected_precedence = {
        sample_type: rank for rank, sample_type in enumerate(sample_type_precedence, start=1)
    }
    for column in ("sample_type_precedence_rank", "case_tie_break_rank"):
        values = selected[column]
        maximum_rank = np.iinfo(np.int64).max
        if pd.api.types.is_bool_dtype(values.dtype) or not pd.api.types.is_integer_dtype(
            values.dtype
        ):
            raise ValueError(f"TCGA-SKCM selected ledger {column} must use integer ranks")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or int(value) < 1
            or int(value) > maximum_rank
            for value in values.array
        ):
            raise ValueError(f"TCGA-SKCM selected ledger {column} must use positive integer ranks")
    if not selected["sample_type_precedence_rank"].eq(sample_types.map(expected_precedence)).all():
        raise ValueError("TCGA-SKCM selected ledger sample-type precedence rank drift")
    if not selected["case_tie_break_rank"].eq(1).all():
        raise ValueError("TCGA-SKCM selected ledger case tie-break rank must equal one")
    case_ids = selected["case_id"].tolist()
    if case_ids != sorted(case_ids):
        raise ValueError("TCGA-SKCM selected ledger case order must be lexical")


def _build_tcga_skcm_frames(
    selected: pd.DataFrame,
    phenotype: pd.DataFrame,
    dnam_scores: pd.DataFrame,
    pyaging: PyagingConfig,
    *,
    source_path_identity: Iterable[str | Path] | None = None,
) -> tuple[AnalysisFrame, ...]:
    """Build all seven DNAm frames from validated in-memory source tables.

    The score table must contain exactly the samples of the collection-origin
    phenotype. The function puts these samples in selected-ledger order before it
    builds the frames. A missing score raises an error instead of shrinking the
    complete-case mask.
    """
    selected_table = _tcga_identifier_table(
        selected, label="selected ledger", required_columns=("case_id", "sample_id")
    )
    if (
        selected_table["case_id"].isna().any()
        or selected_table["case_id"].astype(str).duplicated().any()
    ):
        raise ValueError("TCGA-SKCM selected case identifiers must be nonmissing and unique")
    selected_ids = tuple(selected_table["sample_id"])
    phenotype_table = _tcga_identifier_table(
        phenotype,
        label="phenotype",
        required_columns=(
            "case_id",
            "sample_id",
            "age_years",
            "time_days",
            "event",
            "sex_at_birth",
        ),
        missing_phrase=" required collection-derived",
    )
    unknown_phenotype = sorted(set(phenotype_table.columns) - set(_TCGA_PHENOTYPE_COLUMNS))
    if unknown_phenotype:
        raise ValueError(
            "TCGA-SKCM phenotype has unknown column(s): " + ", ".join(unknown_phenotype)
        )
    forbidden_endpoint_fields = {"age_at_diagnosis", "days_to_death", "days_to_last_follow_up"}
    if forbidden_endpoint_fields.intersection(phenotype_table.columns):
        raise ValueError(
            "TCGA-SKCM phenotype must not expose diagnosis-origin age or survival fields"
        )
    phenotype_id_set = set(phenotype_table["sample_id"])
    if not phenotype_id_set.issubset(selected_ids):
        raise ValueError("TCGA-SKCM phenotype sample set mismatch with selected ledger")
    selected_cases = selected_table.set_index("sample_id")["case_id"].astype(str)
    phenotype_cases = phenotype_table.set_index("sample_id")["case_id"].astype(str)
    if not phenotype_cases.equals(selected_cases.loc[list(phenotype_cases.index)]):
        raise ValueError("TCGA-SKCM phenotype case/sample relationship drift")

    phenotype_order = [sample_id for sample_id in selected_ids if sample_id in phenotype_id_set]
    scoring_ids = tuple(phenotype_order)
    dnam = _tcga_score_table(
        dnam_scores,
        label="DNAm score table",
        clocks=pyaging.modalities["dnam"],
        expected_ids=scoring_ids,
    )
    phenotype_indexed = phenotype_table.set_index("sample_id").loc[
        phenotype_order, ["case_id", "age_years", "time_days", "event", "sex_at_birth"]
    ]
    joined = phenotype_indexed.join(dnam, how="left", validate="one_to_one")
    clocks = cohort_clocks(pyaging)[_TCGA_DATASET]
    if joined.columns.tolist() != [
        "case_id",
        "age_years",
        "time_days",
        "event",
        "sex_at_birth",
        *clocks,
    ]:
        raise RuntimeError("TCGA-SKCM joined analysis schema drift")
    canonical = joined.reset_index().loc[
        :,
        [
            "case_id",
            "sample_id",
            "age_years",
            "time_days",
            "event",
            "sex_at_birth",
            *clocks,
        ],
    ]
    age = pd.to_numeric(joined["age_years"], errors="coerce").to_numpy(dtype=float)
    time = pd.to_numeric(joined["time_days"], errors="coerce").to_numpy(dtype=float)
    event = pd.to_numeric(joined["event"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(age).all() or (age <= 0).any():
        raise ValueError("TCGA-SKCM collection age must be finite and strictly positive")
    if not np.isfinite(time).all() or (time <= 0).any():
        raise ValueError("TCGA-SKCM post-collection time must be finite and strictly positive")
    if not np.isfinite(event).all() or not np.isin(event, (0.0, 1.0)).all():
        raise ValueError("TCGA-SKCM event must be exactly binary 0/1")
    score_matrix = joined.loc[:, clocks].to_numpy(dtype=float)
    if not np.isfinite(score_matrix).all():
        raise ValueError("TCGA-SKCM all seven scores must be finite for every scoring case")
    _validate_canonical_table(
        canonical, _contract(_TCGA_DATASET).schema, boundary="joined pre-exclusion"
    )
    shared_mask = np.ones(len(joined), dtype=bool)
    shared_mask.setflags(write=False)
    subject_id = joined.index.to_numpy(dtype=str)
    selected_population_mask = np.asarray(
        [sample_id in phenotype_id_set for sample_id in selected_ids], dtype=bool
    )
    if source_path_identity is None:
        source_path_identity = (
            tcga_skcm_path("processed", "selected_samples.csv"),
            tcga_skcm_path("processed", "phenotype.csv"),
            tcga_skcm_path("processed", "clinical_exclusions.csv"),
            tcga_skcm_path("processed", "TCGA-SKCM_clock_predictions.csv"),
        )
    missing_collection_phenotype = int((~selected_population_mask).sum())
    population_accounting = PopulationAccounting(
        input_rows=len(selected_ids),
        permitted_missing_counts={
            "age": 0,
            "collection_phenotype": missing_collection_phenotype,
            "event": 0,
            "score": 0,
            "time": 0,
        },
        complete_case_mask_sha256=_mask_hash(selected_population_mask),
        exclusions_by_reason={
            "excluded_any": missing_collection_phenotype,
            "missing_collection_phenotype": missing_collection_phenotype,
        },
        source_path_identity=_source_path_identity(source_path_identity),
        endpoint="post_collection_survival",
        event_coding=_EVENT_CODING,
    )

    frames: list[AnalysisFrame] = []
    for clock in clocks:
        frame = _finalize_frame(
            _TCGA_DATASET,
            pyaging.clocks[clock].modality,
            clock,
            "post_collection_survival",
            joined[clock].to_numpy(dtype=float),
            time,
            event,
            age,
            subject_id,
            shared_mask,
            orientation=pyaging.clocks[clock].orientation,
            population_accounting=population_accounting,
        )
        if frame is None:
            raise ValueError("TCGA-SKCM shared seven-clock complete-case population is empty")
        frames.append(frame)

    reference = frames[0]
    for frame in frames[1:]:
        for field in ("subject_id", "event", "time", "age"):
            if not np.array_equal(getattr(frame, field), getattr(reference, field)):
                raise RuntimeError(f"TCGA-SKCM shared {field} vector drift across clocks")
    return tuple(frames)


def iter_tcga_skcm_analysis_frames(
    config: TcgaAnalysisConfig, pyaging: PyagingConfig
) -> Iterator[AnalysisFrame]:
    """Yield seven TCGA-SKCM DNAm frames from the declared processed artifacts."""
    selected_path = tcga_skcm_path("processed", "selected_samples.csv")
    phenotype_path = tcga_skcm_path("processed", "phenotype.csv")
    exclusions_path = tcga_skcm_path("processed", "clinical_exclusions.csv")
    dnam_path = tcga_skcm_path("processed", "TCGA-SKCM_clock_predictions.csv")
    selected = pd.read_csv(selected_path, dtype={"case_id": str, "sample_id": str})
    _validate_tcga_selected_ledger(
        selected,
        sample_type_precedence=config.sample_type_precedence,
        expected_rows=config.expected_selected_cases,
    )
    phenotype = pd.read_csv(phenotype_path, dtype={"case_id": str, "sample_id": str})
    exclusions = pd.read_csv(exclusions_path, dtype={"case_id": str, "sample_id": str})
    _validate_tcga_clinical_partition(selected, phenotype, exclusions)
    cohort = resolve_scoring_cohort(
        selected,
        phenotype,
        expected_selected_cases=config.expected_selected_cases,
        expected_scoring_cases=config.expected_scoring_cases,
        expected_events=config.expected_scoring_events,
    )
    dnam = pd.read_csv(dnam_path, dtype={"sample_id": str})
    yield from _build_tcga_skcm_frames(
        selected,
        cohort.phenotype,
        dnam,
        pyaging,
        source_path_identity=(selected_path, phenotype_path, exclusions_path, dnam_path),
    )


def _build_tcga_normal_frames(
    phenotype: pd.DataFrame,
    scores: pd.DataFrame,
    config: TcgaNormalAnalysisConfig,
    pyaging: PyagingConfig,
    *,
    source_path_identity: Iterable[str | Path] | None = None,
) -> tuple[AnalysisFrame, ...]:
    """Build four diagnosis-origin frames on the exact eligible normal-tissue population.

    Scores must cover every eligible patient, without missingness or extra samples.
    Project and sex remain descriptive fields; the model receives only linear age.
    """
    dataset = _TCGA_NORMAL_DATASET
    if tuple(phenotype.columns) != _NORMAL_PHENOTYPE_COLUMNS:
        raise ValueError(f"{dataset} phenotype exact column contract drift")
    for column in ("sample_id", "case_id", "barcode", "project_id"):
        values = phenotype[column]
        if not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{dataset} phenotype {column} must contain nonblank strings")
        if column != "project_id" and not values.is_unique:
            raise ValueError(f"{dataset} phenotype {column} must be unique")
    if len(phenotype) != config.expected_scoring_cases:
        raise ValueError(f"{dataset} expected_scoring_cases differs: {len(phenotype)}")
    if phenotype.project_id.nunique() != config.expected_projects:
        raise ValueError(f"{dataset} expected_projects differs")
    sample_ids = phenotype.sample_id.tolist()
    sample_bytes = ("\n".join(sorted(sample_ids)) + "\n").encode("utf-8")
    if hashlib.sha256(sample_bytes).hexdigest() != config.screen_sample_ids_sha256:
        raise ValueError(f"{dataset} screen_sample_ids_sha256 differs")
    clocks = cohort_clocks(pyaging)[dataset]
    if tuple(scores.columns) != ("sample_id", *clocks):
        raise ValueError(f"{dataset} scores require exactly sample_id and canonical clocks")
    joined = _join_one_to_one(
        phenotype.set_index("sample_id"), scores.set_index("sample_id"), dataset
    )
    canonical = joined.reset_index().drop(columns="barcode")
    schema = _contract(dataset).schema
    canonical = canonical.loc[:, [field.name for field in schema.fields]]
    _validate_canonical_table(canonical, schema, boundary="joined pre-exclusion")
    age = joined.age_years.to_numpy(dtype=float)
    time = joined.time_days.to_numpy(dtype=float)
    event = joined.event.to_numpy(dtype=float)
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError(f"{dataset} diagnosis age must be finite and nonnegative")
    if not np.isfinite(time).all() or (time <= 0).any():
        raise ValueError(f"{dataset} diagnosis-origin time must be finite and strictly positive")
    if not np.isfinite(event).all() or not np.isin(event, (0, 1)).all():
        raise ValueError(f"{dataset} event must be exactly binary 0/1")
    if int(event.sum()) != config.expected_scoring_events:
        raise ValueError(f"{dataset} expected_scoring_events differs: {int(event.sum())}")
    if not np.isfinite(joined.loc[:, clocks].to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset} all four scores must be finite for every scoring case")
    if source_path_identity is None:
        source_path_identity = (
            tcga_normal_path("processed", "phenotype.csv"),
            transcriptomic_scores(dataset),
        )
    mask = np.ones(len(joined), dtype=bool)
    endpoint = _DECLARED_DATASET_ENDPOINTS[dataset]
    accounting = PopulationAccounting(
        input_rows=len(joined),
        permitted_missing_counts={"age": 0, "time": 0, "event": 0, "score": 0},
        complete_case_mask_sha256=_mask_hash(mask),
        exclusions_by_reason={"excluded_any": 0},
        source_path_identity=_source_path_identity(source_path_identity),
        endpoint=endpoint,
        event_coding=_EVENT_CODING,
    )
    frames = []
    for clock in clocks:
        frame = _finalize_frame(
            dataset,
            "transcriptomic",
            clock,
            endpoint,
            joined[clock].to_numpy(dtype=float),
            time,
            event,
            age,
            joined.index.to_numpy(dtype=str),
            mask,
            orientation=pyaging.clocks[clock].orientation,
            population_accounting=accounting,
        )
        if frame is None:
            raise ValueError(f"{dataset} shared four-clock population is empty")
        frames.append(frame)
    return tuple(frames)


def iter_tcga_normal_analysis_frames(
    config: TcgaNormalAnalysisConfig, pyaging: PyagingConfig
) -> Iterator[AnalysisFrame]:
    """Yield four TCGA-NORMAL frames from the declared phenotype and score artifacts."""
    phenotype_path = tcga_normal_path("processed", "phenotype.csv")
    scores_path = transcriptomic_scores(_TCGA_NORMAL_DATASET)
    phenotype = pd.read_csv(
        phenotype_path,
        dtype={"sample_id": str, "case_id": str, "barcode": str, "project_id": str},
    )
    # pandas accepts round_trip at runtime, but its bundled type stubs omit it.
    scores = pd.read_csv(  # ty: ignore[no-matching-overload]
        scores_path, dtype={"sample_id": str}, float_precision="round_trip"
    )
    yield from _build_tcga_normal_frames(
        phenotype,
        scores,
        config,
        pyaging,
        source_path_identity=(phenotype_path, scores_path),
    )


def iter_bloodchem_analysis_frames(dataset: str, pyaging: PyagingConfig) -> Iterator[AnalysisFrame]:
    """Yield one blood-chemistry cohort's frames without building the whole scope.

    :func:`iter_analysis_frames` builds every declared GEO, precomputed,
    blood-chemistry, TCGA and proteomic frame before it yields any. A caller that
    needs only ``data/processed/bloodchem`` would then fail whenever an unrelated
    GEO file is missing.

    Args:
        dataset: One of :data:`BLOODCHEM_DATASETS`.
        pyaging: Clock contract of the caller's authenticated analysis root.

    Returns:
        Iterator[AnalysisFrame]: Every declared clock frame for that cohort, on
        the cohort's shared complete-case subject set.

    Raises:
        ValueError: If ``dataset`` is not a declared blood-chemistry cohort.
    """
    if dataset not in BLOODCHEM_DATASETS:
        raise ValueError(
            f"{dataset!r} is not a declared blood-chemistry cohort; "
            f"expected one of {list(BLOODCHEM_DATASETS)}"
        )
    return _iter_bloodchem_frames(dataset, pyaging)


def iter_analysis_frames(
    config: TcgaAnalysisConfig, pyaging: PyagingConfig, tcga_normal: TcgaNormalAnalysisConfig
) -> Iterator[AnalysisFrame]:
    """Yield every declared in-repository frame in canonical order.

    Every cohort's clock ids come from ``pyaging``, the clock contract of the
    caller's authenticated analysis root.
    """
    expected_count = declared_scope().expected_frames - len(external_frame_modalities())
    declared_keys = frozenset(frame_keys(pyaging))
    if len(declared_keys) != expected_count:
        raise RuntimeError(
            "canonical in-repository analysis scope declaration must contain exactly "
            f"{expected_count} keys, found {len(declared_keys)}"
        )
    frames: list[AnalysisFrame] = []
    for dataset, modality, endpoint in _GEO_DATASETS:
        frames.extend(_iter_geo_frames(dataset, modality, endpoint, pyaging))
    for dataset in PRECOMPUTED_DATASETS:
        frames.extend(_iter_precomputed_frames(dataset, pyaging))
    for dataset in BLOODCHEM_DATASETS:
        frames.extend(_iter_bloodchem_frames(dataset, pyaging))
    frames.extend(iter_tcga_skcm_analysis_frames(config, pyaging))
    frames.extend(iter_tcga_normal_analysis_frames(tcga_normal, pyaging))
    for dataset in PROTEOMIC_DATASETS:
        frames.extend(_iter_proteomic_frames(dataset, pyaging))
    _validate_frame_keys(
        ((frame.dataset, frame.clock) for frame in frames),
        declared_keys,
    )
    yield from frames
