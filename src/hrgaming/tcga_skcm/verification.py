"""Read-only verification of the paired TCGA-SKCM bundle.

The verifier rebuilds the cohort ledgers from the frozen GDC manifest and the
frozen clinical snapshot and checks, without writing anything:

- the acquisition manifest: exactly the frozen files, each acquired under its
  frozen GDC MD5 and size, with current bytes equal to the recorded SHA-256;
- the interim beta Parquet matrix: selected-ledger sample order, identifiers,
  and every sample column reconciled exactly with its raw SeSAMe file
  (one column batch and one raw file in memory at a time);
- the pyaging and CpGPT pins: every model file the TCGA-SKCM clocks load, fetched
  offline by its pinned commit, with its pinned size and SHA-256;
- the CpGPT protein proxies and the pyaging scores with their fill, feature-fill,
  and range reports: scoring-cohort sample order and exact schemas;
- the shared analysis frames built from those scores;
- the heavy rules' provenance records (:mod:`hrgaming.heavy_provenance`): each
  acquisition, cohort, matrix, proxy, and score record names the current bytes of
  its outputs and of the inputs they came from (the acquisition manifest, the
  selected ledger, the matrices, the proxies, the pins files), its consumed
  configuration equals the current one, and the scoring records' pinned model files
  are exactly the pins verified here. Scores and proxies are thereby bound to the
  matrices and pins they came from.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import fields
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hrgaming.acquisition import MANIFEST_NAME, read_manifest
from hrgaming.analysis_frames import AnalysisFrame, _build_tcga_skcm_frames
from hrgaming.configuration import ANALYSIS_CONCERNS, EffectiveAnalysisConfig, PyagingConfig
from hrgaming.heavy_provenance import CPGPT_PIN_ROLE, PYAGING_PIN_ROLE, pin_identifier, record_path
from hrgaming.io import publish_bytes, sha256_file
from hrgaming.scoring.cpgpt import REPORT_COLUMNS as PROXY_REPORT_COLUMNS
from hrgaming.scoring.cpgpt import verify_cpgpt_pins
from hrgaming.scoring.models import VerifiedFile, hub_offline, verify_model_pins
from hrgaming.scoring.pyaging import (
    FEATURE_FILL_COLUMNS,
    FILL_REPORT_COLUMNS,
    RANGE_REPORT_COLUMNS,
    fill_report_clocks,
    report_paths,
    required_model_names,
)
from hrgaming.stage_provenance import InputIdentity, file_input_identity
from hrgaming.tcga_skcm.acquisition import (
    CLINICAL_FILE_NAME,
    ClinicalSnapshotContract,
    load_clinical_snapshot,
    load_validated_clinical_snapshot_contract,
)
from hrgaming.tcga_skcm.contracts import TcgaAnalysisConfig, TcgaManifest
from hrgaming.tcga_skcm.dnam import parse_450k_betas
from hrgaming.tcga_skcm.manifest import load_tcga_manifest
from hrgaming.tcga_skcm.outputs import (
    COHORT_FILES,
    build_cohort_artifacts,
    serialize_cohort_artifacts,
    validate_cohort_artifacts,
)
from hrgaming.tcga_skcm.selection import ScoringCohort, resolve_scoring_cohort
from hrgaming.workflow import (
    canonical_json,
    expected_consumed_configuration,
    validate_recorded_configuration,
)


class FrameVectorHashes(NamedTuple):
    """SHA-256 identities for one final frame's shared analysis vectors.

    Attributes:
        subject_ids_sha256: Ordered subject-identifier vector identity.
        events_sha256: Ordered binary event-vector identity.
        time_days_sha256: Ordered follow-up-time-in-days vector identity.
        age_years_sha256: Ordered collection-age-in-years vector identity.
    """

    subject_ids_sha256: str
    events_sha256: str
    time_days_sha256: str
    age_years_sha256: str


class NumericSummary(NamedTuple):
    """Deterministic finite-value summary with sample standard deviation.

    Attributes:
        n: Total observations, including missing values.
        missing: Count of missing or non-finite values.
        min: Minimum finite value, or ``None`` when no values are finite.
        max: Maximum finite value, or ``None`` when no values are finite.
        mean: Arithmetic mean of finite values, or ``None`` when none are finite.
        sample_sd: Sample standard deviation of finite values, or ``None`` when
            fewer than two values are finite.
    """

    n: int
    missing: int
    min: float | None
    max: float | None
    mean: float | None
    sample_sd: float | None


class TcgaVerificationReport(NamedTuple):
    """Read-only verification summary for one paired TCGA bundle.

    Attributes:
        selected_count: Assay-paired selected cases before clinical exclusions.
        clinical_valid_count: Cases retained after prespecified clinical exclusions.
        complete_case_count: Cases shared by all final score frames.
        event_count: Death events in the shared complete-case analysis population.
        preexclusion_clinical_missing: Clinical missing counts before exclusions.
        preexclusion_score_missing: Per-clock missing counts before score exclusions.
        exclusion_reason_counts: Mutually exclusive clinical exclusion counts.
        attrition: Ordered cohort attrition ledger.
        sample_type_counts: Selected-case sample-type counts.
        age_years: Collection-age summary in years.
        follow_up_days: Survival follow-up summary in days.
        clock_summaries: Per-clock finite score summaries in native score units.
        feature_coverage: Assay matrix, pyaging fill, and CpGPT input accounting.
        frame_vectors: Ordered vector identities for each final analysis frame.
        artifact_sha256: Stable relative-path identities for verified artifacts.
        clock_modalities: Each final DNA-methylation clock's modality.
        model_pins: Verified pyaging and CpGPT model files by repository commit.
    """

    selected_count: int
    clinical_valid_count: int
    complete_case_count: int
    event_count: int
    preexclusion_clinical_missing: Mapping[str, int]
    preexclusion_score_missing: Mapping[str, int]
    exclusion_reason_counts: Mapping[str, int]
    attrition: tuple[Mapping[str, object], ...]
    sample_type_counts: Mapping[str, int]
    age_years: NumericSummary
    follow_up_days: NumericSummary
    clock_summaries: Mapping[str, NumericSummary]
    feature_coverage: Mapping[str, object]
    frame_vectors: Mapping[tuple[str, str], FrameVectorHashes]
    artifact_sha256: Mapping[str, str]
    clock_modalities: Mapping[str, str]
    model_pins: Mapping[str, tuple[Mapping[str, object], ...]]


class ModelPins(NamedTuple):
    """Verified model files' pinned identities, by group (``pyaging``, ``cpgpt``)."""

    records: Mapping[str, tuple[Mapping[str, object], ...]]


class _BundlePaths(NamedTuple):
    """Resolved input paths for one verification run."""

    root: Path
    processed: Path
    interim: Path
    raw_dir: Path
    selected: Path
    phenotype: Path
    exclusions: Path
    attrition: Path
    missingness: Path
    dnam_scores: Path
    proxies: Path
    dnam_matrix: Path


class _CohortVerification(NamedTuple):
    """Validated assay ledger, clinical cohort, and frozen manifest state."""

    paths: _BundlePaths
    config: TcgaAnalysisConfig
    manifest: TcgaManifest
    clinical_contract: ClinicalSnapshotContract
    selected: pd.DataFrame
    phenotype: pd.DataFrame
    artifacts: Mapping[str, pd.DataFrame]
    cohort: ScoringCohort
    exclusions: pd.DataFrame


class _BuildVerification(NamedTuple):
    """Validated acquisition, interim assay matrices, and model pins."""

    acquisition_paths: tuple[Path, ...]
    assay_coverage: Mapping[str, object]
    model_pins: ModelPins


class _ScoreVerification(NamedTuple):
    """Validated scores, fill reports, CpGPT proxies, and shared frames."""

    dnam: pd.DataFrame
    frames: tuple[AnalysisFrame, ...]
    clinical_missing: Mapping[str, int]
    feature_coverage: Mapping[str, object]
    vector_hashes: Mapping[tuple[str, str], FrameVectorHashes]
    artifact_paths: tuple[Path, ...]


class TcgaVerificationInputInventory(NamedTuple):
    """Exact precompute inputs and implementation sources for bundle inspection.

    ``model_pin_identities`` binds each verified model file as the heavy scoring
    records do, by its logical pin identity, not by its Hugging Face cache path.
    """

    inputs: tuple[Path, ...]
    implementation_sources: tuple[Path, ...]
    raw_paths: tuple[Path, ...]
    model_pins: ModelPins
    manifest_input_identities: tuple[InputIdentity, ...]
    model_pin_identities: tuple[InputIdentity, ...]
    tcga_manifest: TcgaManifest


_GIT_REDIRECT_ENVIRONMENT = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


def _sanitized_git_environment() -> dict[str, str]:
    """Preserve normal process state while disabling Git repository redirection."""
    environment = {
        key: value for key, value in os.environ.items() if key not in _GIT_REDIRECT_ENVIRONMENT
    }
    environment["GIT_GRAFT_FILE"] = os.devnull
    environment["GIT_NO_REPLACE_OBJECTS"] = "1"
    return environment


def _root_repository_commit(root: Path) -> str:
    """Resolve exact ``HEAD`` from ``root`` under the sanitized Git environment."""
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=root,
        check=False,
        capture_output=True,
        env=_sanitized_git_environment(),
        text=True,
    )
    commit = completed.stdout.strip()
    if completed.returncode != 0 or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("TCGA provenance could not resolve root repository HEAD")
    return commit


_INSPECTION_REPORT_NAMES = (
    "tcga_skcm_provenance.json",
    "tcga_skcm_verification.json",
)
_PYAGING_PINS = "config/pyaging_models.json"
_CPGPT_PINS = "config/cpgpt_artifacts.json"
_CONFIGURATION_PATHS = (
    *(f"config/analysis/{name}.yaml" for name in ANALYSIS_CONCERNS),
    "config/tcga_skcm_manifest.json",
    "config/tcga_skcm_manifest_audit.json",
    _PYAGING_PINS,
    _CPGPT_PINS,
)
_LOCK_PATHS = ("uv.lock",)
_DNAM_SCORES = "data/processed/TCGA-SKCM/TCGA-SKCM_clock_predictions.csv"
_PROXIES = "data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv"
_FIXED_DATA_PATHS = (
    f"data/raw/TCGA-SKCM/{MANIFEST_NAME}",
    f"data/raw/TCGA-SKCM/{CLINICAL_FILE_NAME}",
    "data/interim/TCGA-SKCM/betas.parquet",
    "data/processed/TCGA-SKCM/selected_samples.csv",
    "data/processed/TCGA-SKCM/phenotype.csv",
    "data/processed/TCGA-SKCM/clinical_exclusions.csv",
    "data/processed/TCGA-SKCM/missingness.csv",
    "data/processed/TCGA-SKCM/attrition.csv",
    _PROXIES,
    "data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies_report.csv",
    *(path.as_posix() for path in report_paths(Path(_DNAM_SCORES))),
)
_DATASET = "TCGA-SKCM"


class _RecordContract(NamedTuple):
    """What one heavy rule's provenance record must bind."""

    stage: str
    sections: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    pins: str | None


def _record_contracts() -> tuple[_RecordContract, ...]:
    """Return the TCGA-SKCM heavy records, acquisition through scoring."""
    raw_manifest = f"data/raw/TCGA-SKCM/{MANIFEST_NAME}"
    gdc = "config/tcga_skcm_manifest.json"
    audit = "config/tcga_skcm_manifest_audit.json"
    selected = "data/processed/TCGA-SKCM/selected_samples.csv"
    phenotype = "data/processed/TCGA-SKCM/phenotype.csv"
    betas = "data/interim/TCGA-SKCM/betas.parquet"
    proxies_report = _PROXIES.removesuffix(".csv") + "_report.csv"
    scoring = ("pyaging", "tcga_skcm")
    return (
        _RecordContract("01.acquire", (), (gdc, audit), (raw_manifest,), None),
        _RecordContract(
            "01.build_cohort",
            ("tcga_skcm",),
            (raw_manifest, gdc, audit),
            tuple(f"data/processed/TCGA-SKCM/{name}" for name in COHORT_FILES),
            None,
        ),
        _RecordContract(
            "02.build_betas", ("tcga_skcm",), (raw_manifest, gdc, selected), (betas,), None
        ),
        _RecordContract(
            "03.score_cpgpt_proxies",
            ("cpgpt", *scoring),
            (betas, selected, phenotype, _CPGPT_PINS),
            (_PROXIES, proxies_report),
            "cpgpt",
        ),
        _RecordContract(
            "03.score_pyaging_dnam",
            scoring,
            (betas, selected, phenotype, _PROXIES, _PYAGING_PINS),
            tuple(path.as_posix() for path in report_paths(Path(_DNAM_SCORES))),
            "pyaging",
        ),
    )


PROVENANCE_RECORDS = tuple(
    record_path(contract.stage, _DATASET) for contract in _record_contracts()
)
_PIN_ROLES = {"pyaging": PYAGING_PIN_ROLE, "cpgpt": CPGPT_PIN_ROLE}
_CPG_ID = re.compile(r"^cg[0-9]{8}$")
_STRING_TYPES = (pa.types.is_string, pa.types.is_large_string)
# Sample columns decoded per Parquet read, as in ``hrgaming.arrays.read_parquet_rows``.
_COLUMN_BATCH = 32


def _verify_model_pins(root: Path, analysis: EffectiveAnalysisConfig) -> ModelPins:
    """Verify, offline, every pinned model file the TCGA-SKCM clocks load.

    The pyaging files are those of the DNAm clocks, including the GrimAge2 proxies that
    cpgptgrimage3 consumes. The CpGPT files are those of every pinned role. Each file is resolved by
    its pinned commit from the local Hugging Face cache and must match its pinned size and SHA-256.
    """
    pyaging = analysis.pyaging
    clocks = pyaging.modalities["dnam"]
    with hub_offline():
        models = verify_model_pins(
            root / _PYAGING_PINS, pyaging.revision, clocks=required_model_names(clocks, pyaging)
        )
        cpgpt = verify_cpgpt_pins(root / _CPGPT_PINS)
    groups: dict[str, tuple[VerifiedFile, ...]] = {
        "pyaging": tuple(file for files in models.values() for file in files),
        "cpgpt": tuple(getattr(cpgpt, field.name) for field in fields(cpgpt)),
    }
    records = {
        group: tuple(
            MappingProxyType(
                {
                    "owner": file.clock,
                    "repo_id": file.repo_id,
                    "commit": file.commit,
                    "filename": file.filename,
                    "size": file.size,
                    "sha256": file.sha256,
                }
            )
            for file in files
        )
        for group, files in groups.items()
    }
    return ModelPins(MappingProxyType(records))


def _model_pin_identities(model_pins: ModelPins) -> tuple[InputIdentity, ...]:
    """Return each verified model file once as its logical pin input identity.

    The identities are those :mod:`hrgaming.heavy_provenance` records for the
    scoring rules (``model-pin/<repo>@<commit>/<file>``); a file shared by two
    models (tAge's gene map) appears once.

    Raises:
        ValueError: If one pinned file carries two sizes or digests.
    """
    identities: dict[str, InputIdentity] = {}
    for group, records in model_pins.records.items():
        for record in records:
            identity = InputIdentity(
                pin_identifier(
                    str(record["repo_id"]), str(record["commit"]), str(record["filename"])
                ),
                str(record["sha256"]),
                _pin_size(record["size"]),
                _PIN_ROLES[group],
            )
            if identities.setdefault(identity.identifier, identity) != identity:
                raise ValueError(f"TCGA-SKCM conflicting pins for {identity.identifier}")
    return tuple(identities.values())


def resolve_verification_input_inventory(
    root: Path, analysis: EffectiveAnalysisConfig
) -> TcgaVerificationInputInventory:
    """Resolve every input file that can affect TCGA verification before any computation."""
    resolved = Path(root).resolve(strict=True)
    tcga_manifest_path = resolved / "config/tcga_skcm_manifest.json"
    manifest = load_tcga_manifest(tcga_manifest_path)
    raw_paths = tuple(
        resolved / "data/raw/TCGA-SKCM" / record.file_name for record in manifest.files
    )
    model_pins = _verify_model_pins(resolved, analysis)
    declared = (
        *(resolved / relative for relative in _CONFIGURATION_PATHS),
        *(resolved / relative for relative in _LOCK_PATHS),
        *raw_paths,
        *(resolved / relative for relative in _FIXED_DATA_PATHS),
        *(resolved / relative for relative in PROVENANCE_RECORDS),
    )
    inputs = tuple(
        sorted({_require_file(path, "verification input") for path in declared}, key=str)
    )
    sources = tuple(sorted((resolved / "src/hrgaming").rglob("*.py"), key=str))
    if not sources:
        raise ValueError("TCGA-SKCM verification implementation inventory is empty")
    manifest_identities = tuple(
        file_input_identity(path, root=resolved)
        for path in (tcga_manifest_path, resolved / _PYAGING_PINS, resolved / _CPGPT_PINS)
    )
    return TcgaVerificationInputInventory(
        inputs,
        sources,
        raw_paths,
        model_pins,
        manifest_identities,
        _model_pin_identities(model_pins),
        manifest,
    )


def _file_digests(path: Path) -> tuple[str, str]:
    """Return the MD5 and SHA-256 of one file's current bytes, read once."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def _identifier_hash(values: np.ndarray) -> str:
    return hashlib.sha256(
        ("\n".join(str(value) for value in values) + "\n").encode("utf-8")
    ).hexdigest()


def _numeric_hash(values: np.ndarray) -> str:
    canonical = np.asarray(values, dtype="<f8")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _numeric_summary(values: object) -> NumericSummary:
    """Summarize numeric values without emitting non-finite JSON values."""
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    missing = int(len(numeric) - len(finite))
    if not len(finite):
        return NumericSummary(len(numeric), missing, None, None, None, None)
    sample_sd = float(np.std(finite, ddof=1)) if len(finite) > 1 else None
    return NumericSummary(
        n=len(numeric),
        missing=missing,
        min=float(np.min(finite)),
        max=float(np.max(finite)),
        mean=float(np.mean(finite)),
        sample_sd=sample_sd,
    )


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ValueError(f"TCGA-SKCM {label} is missing: {path}")
    return path


def _validate_preexclusion_missingness(path: Path, selected_count: int) -> Mapping[str, int]:
    table = pd.read_csv(_require_file(path, "pre-exclusion missingness report"))
    expected = ["field", "denominator", "missing_count", "missing_fraction", "modality"]
    if table.empty or table.columns.tolist() != expected:
        raise ValueError("TCGA-SKCM pre-exclusion missingness report schema drift")
    denominators = pd.to_numeric(table["denominator"], errors="coerce")
    missing = pd.to_numeric(table["missing_count"], errors="coerce")
    fractions = pd.to_numeric(table["missing_fraction"], errors="coerce")
    if (
        not denominators.eq(selected_count).all()
        or missing.isna().any()
        or ((missing < 0) | (missing > selected_count)).any()
        or not np.allclose(fractions, missing / selected_count, rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "TCGA-SKCM missingness must be reported over the full pre-exclusion selected base"
        )
    return MappingProxyType(dict(zip(table["field"].astype(str), missing.astype(int), strict=True)))


def _validate_acquisition(
    raw_dir: Path, manifest: TcgaManifest, contract: ClinicalSnapshotContract
) -> tuple[Path, ...]:
    """Require the acquisition manifest to record exactly the frozen snapshot.

    Every GDC file must have been acquired under its frozen MD5 and size, the
    clinical response under its audited SHA-256, and every file's current bytes
    must equal the SHA-256 the manifest records. Each GDC file's current bytes
    must also hash to the MD5 of the committed frozen GDC manifest.
    """
    manifest_path = _require_file(raw_dir / MANIFEST_NAME, "acquisition manifest")
    records = read_manifest(manifest_path)
    frozen = {record.file_name: record for record in manifest.files}
    if set(records) != {*frozen, CLINICAL_FILE_NAME}:
        raise ValueError(
            "TCGA-SKCM acquisition manifest inventory differs from the frozen manifest"
        )
    for name, record in frozen.items():
        acquired = records[name]
        if acquired.upstream_md5 != record.md5 or acquired.size != record.size_bytes:
            raise ValueError(
                f"TCGA-SKCM acquisition manifest MD5/size differs from the frozen manifest: {name}"
            )
    if records[CLINICAL_FILE_NAME].sha256 != contract.response_sha256:
        raise ValueError("TCGA-SKCM acquisition manifest clinical SHA-256 differs from the audit")
    paths: list[Path] = []
    for name in sorted(records):
        path = _require_file(raw_dir / name, "acquired raw file")
        md5, sha256 = _file_digests(path)
        if path.stat().st_size != records[name].size or sha256 != records[name].sha256:
            raise ValueError(
                f"TCGA-SKCM acquired file current bytes differ from the manifest: {name}"
            )
        if name in frozen and md5 != frozen[name].md5:
            raise ValueError(
                f"TCGA-SKCM acquired file current bytes differ from the frozen GDC MD5: {name}"
            )
        paths.append(path)
    return tuple(paths)


def _parquet_columns(path: Path, label: str, key: str, samples: tuple[str, ...]) -> pq.ParquetFile:
    """Open one Parquet matrix and require its key column and the exact sample order."""
    parquet = pq.ParquetFile(_require_file(path, label))
    schema = parquet.schema_arrow
    if schema.names != [key, *samples] or not any(
        check(schema.field(0).type) for check in _STRING_TYPES
    ):
        raise ValueError(f"TCGA-SKCM {label} schema/selected-sample order drift")
    return parquet


def _sample_batches(samples: tuple[str, ...]) -> range:
    return range(0, len(samples), _COLUMN_BATCH)


def _validate_betas(
    path: Path, samples: tuple[str, ...], raw_files: tuple[Path, ...]
) -> Mapping[str, object]:
    """Reconcile the beta Parquet with every selected sample's raw SeSAMe file.

    CpGs must be the unique ``cg`` probes of the raw files in lexical order, and each
    sample column must equal the raw betas exactly, missing values included. Sample
    columns are read ``_COLUMN_BATCH`` at a time and raw files one at a time.
    """
    label = "beta Parquet"
    parquet = _parquet_columns(path, label, "cpg", samples)
    if any(
        not pa.types.is_float64(parquet.schema_arrow.field(index).type)
        for index in range(1, len(samples) + 1)
    ):
        raise ValueError(f"TCGA-SKCM {label} betas must be float64")
    cpgs = pd.Index(parquet.read(columns=["cpg"]).column(0).to_pylist())
    if (
        cpgs.empty
        or not cpgs.is_unique
        or any(not isinstance(cpg, str) or _CPG_ID.fullmatch(cpg) is None for cpg in cpgs)
    ):
        raise ValueError(f"TCGA-SKCM {label} CpG identifiers must be unique cg IDs")
    observed = np.zeros(len(samples), dtype=np.int64)
    for start in _sample_batches(samples):
        block = parquet.read(columns=list(samples[start : start + _COLUMN_BATCH]))
        for offset, name in enumerate(block.column_names):
            values = block.column(name).to_numpy(zero_copy_only=False).astype(float)
            finite = np.isfinite(values)
            if np.isinf(values).any() or ((values[finite] < 0) | (values[finite] > 1)).any():
                raise ValueError(f"TCGA-SKCM {label} observed betas must be finite and in [0, 1]")
            raw = parse_450k_betas(raw_files[start + offset])
            if not raw.index.sort_values().equals(cpgs):
                raise ValueError(
                    f"TCGA-SKCM {label} CpG inventory/order differs from the raw file of {name}"
                )
            if not np.array_equal(raw.reindex(cpgs).to_numpy(), values, equal_nan=True):
                raise ValueError(
                    f"TCGA-SKCM {label} betas differ from the raw SeSAMe file of {name}"
                )
            observed[start + offset] = int(finite.sum())
            del raw
        del block
    return MappingProxyType(
        {
            "samples": len(samples),
            "cpgs": len(cpgs),
            "observed_cpgs_per_sample": _numeric_summary(observed),
        }
    )


def _validate_score_values(frame: pd.DataFrame, clocks: tuple[str, ...], label: str) -> None:
    values = frame.loc[:, clocks].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(values.to_numpy()).all() or any(
        values[clock].nunique(dropna=False) <= 1 for clock in clocks
    ):
        raise ValueError(f"TCGA-SKCM {label} scores must be finite and nonconstant")


def _read_exact_table(
    path: Path, columns: tuple[str, ...], samples: tuple[str, ...], label: str
) -> pd.DataFrame:
    """Read a sample_id-keyed table whose rows are exactly the scoring cohort in order."""
    table = pd.read_csv(_require_file(path, label), dtype={"sample_id": str})
    if table.columns.tolist() != ["sample_id", *columns]:
        raise ValueError(f"TCGA-SKCM {label} schema drift")
    if table["sample_id"].tolist() != list(samples):
        raise ValueError(f"TCGA-SKCM {label} sample set mismatch with the scoring cohort")
    return table


def _validate_fill_reports(
    scores_path: Path,
    clocks: tuple[str, ...],
    samples: tuple[str, ...],
    label: str,
    pyaging: PyagingConfig,
) -> Mapping[str, object]:
    """Require the three pyaging reports published beside one scores table.

    The fill report holds one row per sample for each clock and for each of its
    configured GrimAge2 proxy sub-rows (:func:`fill_report_clocks`); the
    feature-fill report names only those labels.
    """
    _, fill_path, feature_path, range_path = report_paths(scores_path)
    fill = pd.read_csv(_require_file(fill_path, f"{label} fill report"), dtype={"sample": str})
    if fill.columns.tolist() != list(FILL_REPORT_COLUMNS):
        raise ValueError(f"TCGA-SKCM {label} fill report schema drift")
    labels = fill_report_clocks(clocks, pyaging)
    expected = {(sample, clock) for sample in samples for clock in labels}
    observed = list(zip(fill["sample"], fill["clock"], strict=True))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(f"TCGA-SKCM {label} fill report sample/clock inventory drift")
    counts = fill.loc[:, ["features_total", "features_filled_absent", "features_filled_median"]]
    numeric = counts.apply(pd.to_numeric, errors="coerce")
    if (
        numeric.isna().any().any()
        or (numeric < 0).any().any()
        or (numeric != numeric.round()).any().any()
        or (
            numeric["features_filled_absent"] + numeric["features_filled_median"]
            > numeric["features_total"]
        ).any()
    ):
        raise ValueError(f"TCGA-SKCM {label} fill report counts are invalid")
    feature = pd.read_csv(_require_file(feature_path, f"{label} feature-fill report"))
    if feature.columns.tolist() != list(FEATURE_FILL_COLUMNS) or not set(feature["clock"]) <= set(
        labels
    ):
        raise ValueError(f"TCGA-SKCM {label} feature-fill report schema drift")
    filled_samples = pd.to_numeric(feature["n_samples"], errors="coerce")
    if (
        filled_samples.isna().any()
        or (filled_samples != filled_samples.round()).any()
        or ((filled_samples < 1) | (filled_samples > len(samples))).any()
    ):
        raise ValueError(f"TCGA-SKCM {label} feature-fill report counts are invalid")
    ranges = pd.read_csv(_require_file(range_path, f"{label} range report"))
    if ranges.columns.tolist() != list(RANGE_REPORT_COLUMNS):
        raise ValueError(f"TCGA-SKCM {label} range report schema drift")
    return MappingProxyType(
        {
            clock: MappingProxyType(
                {
                    "samples": len(rows),
                    "features_total": _numeric_summary(rows["features_total"]),
                    "features_filled_absent": _numeric_summary(rows["features_filled_absent"]),
                    "features_filled_median": _numeric_summary(rows["features_filled_median"]),
                }
            )
            for clock in clocks
            for rows in (numeric.loc[fill["clock"].eq(clock)],)
        }
    )


def _validate_proxies(
    path: Path, proteins: tuple[str, ...], samples: tuple[str, ...]
) -> Mapping[str, object]:
    """Require finite CpGPT protein proxies and their report for the scoring cohort."""
    proxies = _read_exact_table(path, proteins, samples, "CpGPT proxies")
    if not np.isfinite(proxies.loc[:, list(proteins)].to_numpy(dtype=float)).all():
        raise ValueError("TCGA-SKCM CpGPT proxies must be finite")
    report_path = path.with_name(f"{path.stem}_report.csv")
    report = pd.read_csv(_require_file(report_path, "CpGPT proxy report"), dtype={"sample": str})
    if report.columns.tolist() != list(PROXY_REPORT_COLUMNS):
        raise ValueError("TCGA-SKCM CpGPT proxy report schema drift")
    if report["sample"].tolist() != list(samples):
        raise ValueError("TCGA-SKCM CpGPT proxy report sample set mismatch with the scoring cohort")
    return MappingProxyType(
        {
            "samples": len(samples),
            "proteins": list(proteins),
            "vocabulary_cpgs": _numeric_summary(report["vocabulary_cpgs"]),
            "missing_input_fraction": _numeric_summary(report["missing_input_fraction"]),
        }
    )


def _validate_cohort_bundle(
    resolved: Path,
    config: TcgaAnalysisConfig,
    manifest: TcgaManifest | None = None,
    declared_raw_paths: tuple[Path, ...] = (),
) -> _CohortVerification:
    """Validate the frozen clinical cohort and exact selected/scoring populations."""
    processed = resolved / "data/processed/TCGA-SKCM"
    interim = resolved / "data/interim/TCGA-SKCM"
    raw_dir = resolved / "data/raw/TCGA-SKCM"
    selected_path = _require_file(processed / "selected_samples.csv", "selected ledger")
    phenotype_path = _require_file(processed / "phenotype.csv", "processed phenotype")
    selected = pd.read_csv(selected_path, dtype={"case_id": str, "sample_id": str})
    if len(selected) != config.expected_selected_cases:
        raise ValueError(
            f"TCGA-SKCM selected count must equal {config.expected_selected_cases}, "
            f"found {len(selected)}"
        )
    phenotype = pd.read_csv(phenotype_path, dtype={"case_id": str, "sample_id": str})
    paths = _BundlePaths(
        root=resolved,
        processed=processed,
        interim=interim,
        raw_dir=raw_dir,
        selected=selected_path,
        phenotype=phenotype_path,
        dnam_scores=_require_file(resolved / _DNAM_SCORES, "DNAm scores"),
        proxies=_require_file(resolved / _PROXIES, "CpGPT proxies"),
        dnam_matrix=interim / "betas.parquet",
        exclusions=_require_file(processed / "clinical_exclusions.csv", "clinical exclusions"),
        attrition=_require_file(processed / "attrition.csv", "clinical attrition"),
        missingness=_require_file(processed / "missingness.csv", "clinical missingness"),
    )
    artifacts = {
        "selected_samples.csv": selected,
        "phenotype.csv": phenotype,
        "clinical_exclusions.csv": pd.read_csv(paths.exclusions, dtype=str),
        "missingness.csv": pd.read_csv(paths.missingness),
        "attrition.csv": pd.read_csv(paths.attrition),
    }
    manifest = (
        load_tcga_manifest(resolved / "config/tcga_skcm_manifest.json")
        if manifest is None
        else manifest
    )
    if declared_raw_paths:
        expected_raw_paths = tuple(raw_dir / record.file_name for record in manifest.files)
        if set(declared_raw_paths) != set(expected_raw_paths):
            raise ValueError("TCGA-SKCM raw paths differ from frozen manifest inventory")
    validate_cohort_artifacts(
        artifacts,
        expected_selected=config.expected_selected_cases,
        clinical_fields=manifest.clinical_fields,
        manifest_records=manifest.files,
        sample_type_precedence=config.sample_type_precedence,
    )
    clinical_contract = load_validated_clinical_snapshot_contract(
        manifest, resolved / "config/tcga_skcm_manifest_audit.json"
    )
    clinical = load_clinical_snapshot(
        _require_file(raw_dir / CLINICAL_FILE_NAME, "frozen clinical snapshot"),
        expected_sha256=clinical_contract.response_sha256,
        expected_cases=clinical_contract.expected_cases,
    )
    regenerated = build_cohort_artifacts(
        manifest,
        clinical,
        sample_type_precedence=config.sample_type_precedence,
        expected_selected_cases=config.expected_selected_cases,
    )
    regenerated_payloads = serialize_cohort_artifacts(regenerated, processed)
    for path in (
        paths.selected,
        paths.phenotype,
        paths.exclusions,
        paths.missingness,
        paths.attrition,
    ):
        if path.read_bytes() != regenerated_payloads[path]:
            raise ValueError(f"TCGA-SKCM {path.name} differs from frozen clinical recomputation")
    cohort = resolve_scoring_cohort(
        selected,
        phenotype,
        expected_selected_cases=config.expected_selected_cases,
        expected_scoring_cases=config.expected_scoring_cases,
        expected_events=config.expected_scoring_events,
    )
    exclusions = artifacts["clinical_exclusions.csv"]
    if (
        len(exclusions) != config.expected_selected_cases - config.expected_scoring_cases
        or exclusions["exclusion_reason"].isna().any()
        or exclusions["exclusion_reason"].astype(str).str.strip().eq("").any()
        or exclusions["offending_source_fields"].isna().any()
    ):
        raise ValueError("TCGA-SKCM all clinical exclusions require exact coded reasons")
    return _CohortVerification(
        paths,
        config,
        manifest,
        clinical_contract,
        selected,
        phenotype,
        artifacts,
        cohort,
        exclusions,
    )


def _selected_raw_files(
    raw_dir: Path, names: Mapping[str, str], file_ids: Iterable[object], column: str
) -> tuple[Path, ...]:
    """Return the raw file of each selected GDC file_id, in ledger order.

    Raises:
        ValueError: If a selected file_id is not in the frozen GDC manifest.
    """
    paths: list[Path] = []
    for file_id in file_ids:
        name = names.get(str(file_id))
        if name is None:
            raise ValueError(f"selected {column} {file_id} is not in the frozen GDC manifest")
        paths.append(raw_dir / name)
    return tuple(paths)


def _validate_build_chain(
    state: _CohortVerification,
    analysis: EffectiveAnalysisConfig,
    model_pins: ModelPins | None = None,
) -> _BuildVerification:
    """Validate the acquisition manifest, raw-reconciled assay matrices, and model pins."""
    paths = state.paths
    acquisition = _validate_acquisition(paths.raw_dir, state.manifest, state.clinical_contract)
    selected_ids = tuple(state.selected["sample_id"].astype(str))
    names = {record.file_id: record.file_name for record in state.manifest.files}

    def raw_files(column: str) -> tuple[Path, ...]:
        return _selected_raw_files(paths.raw_dir, names, state.selected[column], column)

    assay_coverage = MappingProxyType(
        {
            "dnam_assay": _validate_betas(
                paths.dnam_matrix, selected_ids, raw_files("dnam_file_id")
            ),
        }
    )
    pins = _verify_model_pins(paths.root, analysis) if model_pins is None else model_pins
    return _BuildVerification(acquisition, assay_coverage, pins)


def _validate_provenance_configuration(
    document: Mapping[str, object], current_consumed: Mapping[str, object]
) -> None:
    """Authenticate full records and compare all settings present at SKCM production."""
    snapshot = document.get("configuration_snapshot")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("consumed"), dict):
        raise ValueError("stage report requires a complete configuration snapshot")
    recorded = snapshot["consumed"]
    validate_recorded_configuration(document, current_consumed=recorded)
    # Only the PRECOMPUTED_ADDITION exception (hrgaming.workflow) applies here. It removes the
    # precomputed addition for the two pinned SKCM scoring records alone, and every other record
    # must match the current settings exactly.
    expected = json.loads(
        canonical_json(expected_consumed_configuration(document, current_consumed))
    )
    if canonical_json(recorded) != canonical_json(expected):
        raise ValueError("stage report consumed configuration differs from current rule params")


def _validate_historical_pyaging_registry(
    root: Path,
    document: Mapping[str, object],
    source: Mapping[str, object],
    current: Mapping[str, object],
    pyaging: PyagingConfig,
) -> None:
    """Authenticate original registry bytes and retain every pin predating proteomics."""
    commit = document.get("producing_git_commit")
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("historical pyaging registry requires an exact producer commit")
    result = subprocess.run(
        ["git", "show", f"{commit}:{_PYAGING_PINS}"],
        cwd=root,
        capture_output=True,
        check=False,
        env=_sanitized_git_environment(),
    )
    if (
        result.returncode
        or source.get("sha256") != hashlib.sha256(result.stdout).hexdigest()
        or source.get("size_bytes") != len(result.stdout)
    ):
        raise ValueError("historical pyaging registry source identity differs")
    original = json.loads(result.stdout)
    expected = json.loads(canonical_json(current))
    for clock in pyaging.modalities["proteomic"]:
        model = pyaging.clocks[clock].pyaging_name
        if model not in original["clocks"]:
            expected["clocks"].pop(model, None)
    if canonical_json(original) != canonical_json(expected):
        raise ValueError("historical pyaging registry pins or inventory differ")


def _validate_provenance_records(
    root: Path, model_pins: ModelPins, analysis: EffectiveAnalysisConfig
) -> tuple[Path, ...]:
    """Bind every heavy output to the current inputs, configuration, and pins.

    This check runs after the content checks, so a malformed artifact reports its own defect first.
    """
    values = json.loads(analysis.canonical_json())
    recorded_pins: dict[str, dict[str, tuple[str, int]]] = {"pyaging": {}, "cpgpt": {}}
    paths: list[Path] = []
    for contract in _record_contracts():
        relative = record_path(contract.stage, _DATASET)
        path = root / relative
        if not path.is_file():
            raise ValueError(f"TCGA-SKCM provenance record is missing: {relative}")
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("stage_identifier") != contract.stage:
            raise ValueError(f"TCGA-SKCM provenance record names another stage: {relative}")
        outputs = {item.get("destination"): item for item in document.get("outputs", ())}
        if set(outputs) != set(contract.outputs):
            raise ValueError(f"TCGA-SKCM provenance record outputs differ: {relative}")
        for output in contract.outputs:
            if outputs[output].get("sha256") != sha256_file(root / output):
                raise ValueError(f"{output} differs from its provenance record {relative}")
        inputs = {item.get("identifier"): item for item in document.get("inputs", ())}
        for source in contract.inputs:
            if source not in inputs:
                raise ValueError(f"{relative} does not bind the current {source}")
            if inputs[source].get("sha256") != sha256_file(root / source):
                if source != _PYAGING_PINS:
                    raise ValueError(f"{relative} does not bind the current {source}")
                _validate_historical_pyaging_registry(
                    root,
                    document,
                    inputs[source],
                    json.loads((root / source).read_bytes()),
                    analysis.pyaging,
                )
        try:
            _validate_provenance_configuration(
                document, {name: values[name] for name in (*contract.sections, "run")}
            )
        except ValueError as error:
            raise ValueError(f"{relative} configuration differs: {error}") from error
        if contract.pins is not None:
            role = _PIN_ROLES[contract.pins]
            recorded_pins[contract.pins].update(
                {
                    str(item["identifier"]): (str(item["sha256"]), int(item["size_bytes"]))
                    for item in inputs.values()
                    if item.get("role") == role
                }
            )
        paths.append(path)
    for group, records in model_pins.records.items():
        verified = {
            pin_identifier(
                str(record["repo_id"]), str(record["commit"]), str(record["filename"])
            ): (str(record["sha256"]), _pin_size(record["size"]))
            for record in records
        }
        if recorded_pins[group] != verified:
            raise ValueError(f"TCGA-SKCM {group} pins differ from those its scores recorded")
    return tuple(paths)


def _pin_size(value: object) -> int:
    """Return an exact integer pin size."""
    if type(value) is not int:
        raise ValueError(f"pin size must be an integer: {value!r}")
    return value


def _validate_score_chains(
    state: _CohortVerification,
    build: _BuildVerification,
    analysis: EffectiveAnalysisConfig,
) -> _ScoreVerification:
    """Validate scores, their fill reports, the CpGPT proxies, and the shared frames."""
    paths = state.paths
    diagnosis_origin = {"age_at_diagnosis", "days_to_death", "days_to_last_follow_up"}
    if diagnosis_origin.intersection(state.phenotype.columns):
        raise ValueError("TCGA-SKCM phenotype contains forbidden diagnosis-origin endpoint fields")
    dnam_clocks = analysis.pyaging.modalities["dnam"]
    scoring_ids = tuple(state.cohort.sample_ids)
    dnam = _read_exact_table(paths.dnam_scores, dnam_clocks, scoring_ids, "DNAm scores")
    _validate_score_values(dnam, dnam_clocks, "DNAm")
    clinical_missing = _validate_preexclusion_missingness(paths.missingness, len(state.selected))
    feature_coverage = MappingProxyType(
        {
            **build.assay_coverage,
            "pyaging_fill": MappingProxyType(
                {
                    **_validate_fill_reports(
                        paths.dnam_scores, dnam_clocks, scoring_ids, "DNAm", analysis.pyaging
                    ),
                }
            ),
            "cpgpt_proxies": _validate_proxies(
                paths.proxies, analysis.pyaging.cpgpt_proxy_features.proteins, scoring_ids
            ),
        }
    )
    frames = tuple(
        _build_tcga_skcm_frames(state.selected, state.cohort.phenotype, dnam, analysis.pyaging)
    )
    if len(frames) != len(dnam_clocks):
        raise ValueError("TCGA-SKCM verifier did not produce one frame per declared clock")
    vector_hashes = {
        (frame.dataset, frame.clock): FrameVectorHashes(
            subject_ids_sha256=_identifier_hash(frame.subject_id),
            events_sha256=_numeric_hash(frame.event),
            time_days_sha256=_numeric_hash(frame.time),
            age_years_sha256=_numeric_hash(frame.age),
        )
        for frame in frames
    }
    for field in FrameVectorHashes._fields:
        if len({getattr(value, field) for value in vector_hashes.values()}) != 1:
            raise ValueError(f"TCGA-SKCM final shared {field} mismatch")
    artifact_paths = (
        paths.selected,
        paths.phenotype,
        paths.missingness,
        paths.exclusions,
        paths.attrition,
        paths.raw_dir / MANIFEST_NAME,
        paths.dnam_matrix,
        paths.proxies,
        paths.proxies.with_name(f"{paths.proxies.stem}_report.csv"),
        *report_paths(paths.dnam_scores),
        *_validate_provenance_records(paths.root, build.model_pins, analysis),
    )
    return _ScoreVerification(
        dnam,
        frames,
        clinical_missing,
        feature_coverage,
        MappingProxyType(vector_hashes),
        artifact_paths,
    )


def _assemble_verification_report(
    state: _CohortVerification, build: _BuildVerification, scores: _ScoreVerification
) -> TcgaVerificationReport:
    """Assemble the immutable report without performing further validation."""
    artifacts = MappingProxyType(
        {
            path.relative_to(state.paths.root).as_posix(): sha256_file(path)
            for path in scores.artifact_paths
        }
    )
    exclusion_reason_counts = MappingProxyType(
        {
            str(reason): int(count)
            for reason, count in sorted(
                state.exclusions["exclusion_reason"].astype(str).value_counts(sort=False).items()
            )
        }
    )
    attrition_records = tuple(
        MappingProxyType(
            {
                "step": str(step),
                "input_count": int(input_count),
                "excluded_count": int(excluded_count),
                "retained_count": int(retained_count),
                "reason": str(reason),
            }
        )
        for step, input_count, excluded_count, retained_count, reason in state.artifacts[
            "attrition.csv"
        ].itertuples(index=False, name=None)
    )
    sample_type_counts = MappingProxyType(
        {
            sample_type: int(state.selected["sample_type"].eq(sample_type).sum())
            for sample_type in state.config.sample_type_precedence
            if state.selected["sample_type"].eq(sample_type).any()
        }
    )
    clock_modalities = MappingProxyType({frame.clock: frame.modality for frame in scores.frames})
    tables = {"dnam": scores.dnam}
    clock_summaries = MappingProxyType(
        {
            clock: _numeric_summary(tables[modality][clock])
            for clock, modality in clock_modalities.items()
        }
    )
    return TcgaVerificationReport(
        selected_count=len(state.selected),
        clinical_valid_count=len(state.phenotype),
        complete_case_count=scores.frames[0].n,
        event_count=scores.frames[0].n_events,
        preexclusion_clinical_missing=scores.clinical_missing,
        preexclusion_score_missing=MappingProxyType(
            {
                clock: int(tables[modality][clock].isna().sum())
                for clock, modality in clock_modalities.items()
            }
        ),
        exclusion_reason_counts=exclusion_reason_counts,
        attrition=attrition_records,
        sample_type_counts=sample_type_counts,
        age_years=_numeric_summary(state.cohort.phenotype["age_years"]),
        follow_up_days=_numeric_summary(state.cohort.phenotype["time_days"]),
        clock_summaries=clock_summaries,
        feature_coverage=scores.feature_coverage,
        frame_vectors=scores.vector_hashes,
        artifact_sha256=artifacts,
        clock_modalities=clock_modalities,
        model_pins=build.model_pins.records,
    )


def verify_tcga_bundle(
    root: Path,
    analysis: EffectiveAnalysisConfig,
    inventory: TcgaVerificationInputInventory | None = None,
) -> TcgaVerificationReport:
    """Verify the paired TCGA-SKCM bundle without changing repository files.

    Args:
        root: Existing repository root containing the frozen configuration, raw,
            interim, and processed artifacts.
        analysis: Complete immutable effective analysis configuration loaded once by
            the executable driver.
        inventory: Optional already-resolved precompute inventory shared with the
            inspection publication envelope; its model pins are reused.

    Returns:
        Immutable cohort, missingness, coverage, vector-identity, and artifact-hash
        summary for the shared analysis population of every declared clock.

    Raises:
        ValueError: If any schema, sample set/order, numerical, acquisition, model
            pin, fill-report, attrition, frame, or artifact identity contract fails.
        FileNotFoundError: If the repository root or a required artifact is absent.
    """
    resolved = Path(root).resolve(strict=True)
    if inventory is not None and any(not path.is_file() for path in inventory.inputs):
        raise ValueError("TCGA-SKCM resolved verification input disappeared before computation")
    cohort = _validate_cohort_bundle(
        resolved,
        analysis.tcga_skcm,
        None if inventory is None else inventory.tcga_manifest,
        () if inventory is None else inventory.raw_paths,
    )
    build = _validate_build_chain(
        cohort, analysis, None if inventory is None else inventory.model_pins
    )
    scores = _validate_score_chains(cohort, build, analysis)
    if inventory is not None:
        declared = {path.resolve() for path in inventory.inputs}
        undeclared = sorted(
            path.relative_to(resolved).as_posix()
            for path in (*build.acquisition_paths, *scores.artifact_paths)
            if path.resolve() not in declared
        )
        if undeclared:
            raise ValueError(
                f"TCGA-SKCM verification consumed undeclared inspection inputs: {undeclared}"
            )
    return _assemble_verification_report(cohort, build, scores)


def _json_ready(value: object) -> object:
    """Convert immutable report containers and NumPy scalars to JSON values."""
    if isinstance(value, tuple):
        fields_ = getattr(value, "_fields", None)
        if isinstance(fields_, tuple):
            return {str(key): _json_ready(item) for key, item in zip(fields_, value, strict=True)}
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _serialize_json(document: Mapping[str, object]) -> bytes:
    """Serialize one deterministic, timestamp-free report document."""
    return (
        json.dumps(_json_ready(document), indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _file_identity(
    path: Path, root: Path, *, reported_path: str | None = None
) -> dict[str, object]:
    """Return one repository-relative size/SHA-256 identity."""
    source = _require_file(path, "inspection report input")
    if reported_path is None:
        resolved = source.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError("TCGA-SKCM inspection input escapes repository root")
        reported_path = resolved.relative_to(root).as_posix()
    return {
        "path": reported_path,
        "size": source.stat().st_size,
        "sha256": sha256_file(source),
    }


def _verification_document(report: TcgaVerificationReport) -> Mapping[str, object]:
    """Build the exact lightweight bundle-verification report schema."""
    frame_rows = []
    for clock, modality in report.clock_modalities.items():
        hashes = report.frame_vectors[("TCGA-SKCM", clock)]
        frame_rows.append({"clock": clock, "modality": modality, **hashes._asdict()})
    return MappingProxyType(
        {
            "schema_version": 2,
            "operation": "tcga_skcm_bundle_verification",
            "dataset": "TCGA-SKCM",
            "cohort": {
                "assay_base_samples": report.selected_count,
                "scoring_analysis_samples": report.complete_case_count,
                "clinical_exclusions": report.selected_count - report.clinical_valid_count,
                "events": report.event_count,
                "analysis_frames": len(report.frame_vectors),
            },
            "endpoint_contract": {
                "age_source": "sample_collection_age_years",
                "diagnosis_age_fallback": False,
                "age_imputation": False,
                "follow_up_origin": "sample_collection_day",
                "time_rule": "death_or_latest_valid_follow_up_minus_sample_collection_day",
                "score_complete_case_exclusions": (
                    report.clinical_valid_count - report.complete_case_count
                ),
            },
            "preexclusion_missingness": {
                "clinical_denominator": report.selected_count,
                "clinical": [
                    {"field": field, "missing": count}
                    for field, count in report.preexclusion_clinical_missing.items()
                ],
                "score_denominator": report.clinical_valid_count,
                "scores": [
                    {"clock": clock, "missing": report.preexclusion_score_missing[clock]}
                    for clock in report.clock_modalities
                ],
            },
            "exclusion_reason_counts": [
                {"reason": reason, "count": count}
                for reason, count in report.exclusion_reason_counts.items()
            ],
            "attrition": report.attrition,
            "sample_type_counts": [
                {"sample_type": sample_type, "count": count}
                for sample_type, count in report.sample_type_counts.items()
            ],
            "clinical_summaries": {
                "age_years": report.age_years,
                "follow_up_days": report.follow_up_days,
            },
            "clock_summaries": [
                {"clock": clock, "summary": report.clock_summaries[clock]}
                for clock in report.clock_modalities
            ],
            "feature_coverage": report.feature_coverage,
            "frame_vector_hashes": frame_rows,
            "artifact_hashes": [
                {"path": path, "sha256": digest} for path, digest in report.artifact_sha256.items()
            ],
            "scientific_validity": (
                "computational validation passed; scientific validity is not established"
            ),
        }
    )


def _provenance_document(root: Path, report: TcgaVerificationReport) -> Mapping[str, object]:
    """Build the ordered aggregate provenance inventory from validated artifacts."""
    commit = _root_repository_commit(root)
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError("TCGA-SKCM inspection requires an exact lowercase 40-hex commit")
    verifier_driver_relative = "scripts/08_verification/verify_tcga_skcm.py"
    verifier_module_relative = "src/hrgaming/tcga_skcm/verification.py"
    artifact_inventory = []
    for relative, digest in report.artifact_sha256.items():
        artifact = _require_file(root / relative, "verified artifact inventory")
        artifact_inventory.append(
            {
                "path": relative,
                "size": artifact.stat().st_size,
                "sha256": digest,
            }
        )
    return MappingProxyType(
        {
            "schema_version": 2,
            "operation": "tcga_skcm_provenance_aggregate",
            "repository": {"commit": commit},
            "implementation": {
                "verifier_source": _file_identity(
                    root / verifier_driver_relative,
                    root,
                    reported_path=verifier_driver_relative,
                ),
                "verifier_module_source": _file_identity(
                    root / verifier_module_relative,
                    root,
                    reported_path=verifier_module_relative,
                ),
                "configuration": [
                    _file_identity(root / relative, root) for relative in _CONFIGURATION_PATHS
                ],
                "locks": [_file_identity(root / relative, root) for relative in _LOCK_PATHS],
            },
            "environment": {
                "python": platform.python_version(),
                "platform": sys.platform,
            },
            "model_pins": report.model_pins,
            "artifact_inventory": artifact_inventory,
        }
    )


def serialize_inspection_reports(root: Path, report: TcgaVerificationReport) -> dict[Path, bytes]:
    """Return both validated lightweight inspection report payloads."""
    resolved = Path(root).resolve(strict=True)
    reports = resolved / "results/reports"
    if not reports.is_dir():
        raise ValueError(f"TCGA-SKCM reports directory is missing: {reports}")
    destinations = tuple(reports / name for name in _INSPECTION_REPORT_NAMES)
    return {
        destinations[0]: _serialize_json(_provenance_document(resolved, report)),
        destinations[1]: _serialize_json(_verification_document(report)),
    }


def publish_inspection_reports(root: Path, report: TcgaVerificationReport) -> tuple[Path, ...]:
    """Transactionally publish both lightweight reports after successful verification.

    Args:
        root: Verified repository root containing the configuration and lock files.
        report: In-memory summary returned by :func:`verify_tcga_bundle`.

    Returns:
        The provenance and verification report destinations, in publication order.

    Raises:
        ValueError: If a required configuration or artifact input is absent or invalid.
        OSError: If staging or publication fails. The grouped publisher restores both
            prior report payloads before propagating the error.
    """
    return publish_bytes(serialize_inspection_reports(root, report))
