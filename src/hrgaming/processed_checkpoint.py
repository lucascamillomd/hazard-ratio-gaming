"""Build and check the identity record of the adopted Stage 04 processed checkpoint.

Adoption schema 3 (the pyaging-scored checkpoint) takes its inventory from the
dataset registry: every ``expected_files`` entry of each in-repository cohort, in
declared cohort order, followed by the pyaging fill report published beside each
pyaging score table and, for the NHANES cohorts, the respondents' follow-up
origins. A cohort with precomputed scores has no fill report. The record holds
each file's SHA-256 and size, columns, row count, missing-cell count, and a hash of
its ordered identifiers.

Schema 2 binds a frozen inventory that includes four microarray cohorts outside
the current scope and has no fill reports. Nothing builds it. The Stage 04-07
frame readers resolve a schema-2 adoption against that inventory, but
:func:`load_adopted_fill_inputs`, which needs the fill reports, and
:func:`require_current_adoption` refuse it, so the two schemas never mix. The
committed adoption is schema 3.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from hrgaming.analysis_frames import (
    PRECOMPUTED_DATASETS,
    PROTEOMIC_DATASETS,
    TIME_ORIGIN_DATASETS,
    repository_dataset_order,
)
from hrgaming.data_contracts import load_dataset_contracts
from hrgaming.io import sha256_file
from hrgaming.paths import pheno_in
from hrgaming.score_contracts import (
    FILL_REPORT_COLUMNS,
    HEAVY_RECORD_DIRECTORY,
    TIME_ORIGIN_COLUMNS,
    TIME_ORIGINS,
)
from hrgaming.stage_provenance import InputIdentity, file_input_identity

ADOPTION_SCHEMA_VERSION = 3
LEGACY_ADOPTION_SCHEMA_VERSION = 2

# Schema 2's frozen inventory, in the Stage 04 readers' selection order.
_LEGACY_GEO_DATASETS = (
    "GSE224218",
    "GSE279950",
    "GSE243240",
    "GSE240704",
    "GSE68465",
    "GSE39582",
    "GSE30219",
    "GSE72094",
)
_LEGACY_INPUTS = (
    ("GSE224218", "GSE224218_clock_predictions.csv", "dnam_scores"),
    ("GSE279950", "GSE279950_clock_predictions.csv", "dnam_scores"),
    ("GSE243240", "GSE243240_clock_predictions.csv", "dnam_scores"),
    ("GSE240704", "GSE240704_clock_predictions.csv", "dnam_scores"),
    ("GSE68465", "GSE68465_transcriptomic_scores.csv", "transcriptomic_scores"),
    ("GSE39582", "GSE39582_transcriptomic_scores.csv", "transcriptomic_scores"),
    ("GSE30219", "GSE30219_transcriptomic_scores.csv", "transcriptomic_scores"),
    ("GSE72094", "GSE72094_transcriptomic_scores.csv", "transcriptomic_scores"),
    ("NHANES_III", "bloodchem/NHANES_III.csv", "bloodchem_analysis_table"),
    ("NHANES_IV", "bloodchem/NHANES_IV.csv", "bloodchem_analysis_table"),
    ("TCGA-SKCM", "TCGA-SKCM/selected_samples.csv", "selected_ledger"),
    ("TCGA-SKCM", "TCGA-SKCM/phenotype.csv", "phenotype"),
    ("TCGA-SKCM", "TCGA-SKCM/clinical_exclusions.csv", "clinical_exclusions"),
    ("TCGA-SKCM", "TCGA-SKCM/TCGA-SKCM_clock_predictions.csv", "dnam_scores"),
    ("TCGA-SKCM", "TCGA-SKCM_transcriptomic_scores.csv", "transcriptomic_scores"),
)

# Score roles. Each registry ``expected_files`` entry with one of these roles has a
# fill report beside it.
_SCORE_ROLES = frozenset(
    {
        "dnam_scores",
        "transcriptomic_scores",
        "bloodchem_analysis_table",
        "proteomic_analysis_table",
    }
)
FILL_REPORT_ROLE_SUFFIX = "_fill_report"
TIME_ORIGIN_ROLE = "time_origin"
# Role of a provider's precomputed scores, which have no pyaging fill report.
PRECOMPUTED_ROLE = "precomputed_analysis_table"


def _registry_role(dataset: str, name: str) -> str:
    """Return the Stage 04 role of one registry ``expected_files`` name."""
    fixed = {
        f"{dataset}_pheno.csv": "phenotype",
        f"{dataset}_clock_predictions.csv": "dnam_scores",
        f"{dataset}_transcriptomic_scores.csv": "transcriptomic_scores",
        f"{dataset}.csv": (
            "proteomic_analysis_table"
            if dataset in PROTEOMIC_DATASETS
            else PRECOMPUTED_ROLE
            if dataset in PRECOMPUTED_DATASETS
            else "bloodchem_analysis_table"
        ),
        "selected_samples.csv": "selected_ledger",
        "phenotype.csv": "phenotype",
        "clinical_exclusions.csv": "clinical_exclusions",
    }
    try:
        return fixed[name]
    except KeyError:
        raise ValueError(f"{dataset} registry file {name!r} has no Stage 04 role") from None


def fill_report_name(scores: str) -> str:
    """Return the fill report published beside a score table (pyaging scorer naming)."""
    path = Path(scores)
    return path.with_name(f"{path.stem}_fill_report.csv").as_posix()


def time_origin_name(scores: str) -> str:
    """Return the NHANES follow-up-origin table published beside a score table."""
    path = Path(scores)
    return path.with_name(f"{path.stem}_time_origin.csv").as_posix()


def _registry_inputs(root: Path) -> tuple[tuple[str, str, str], ...]:
    """Return schema 3's (dataset, path below data/processed, role) inventory."""
    contracts = load_dataset_contracts(Path(root) / "config/datasets.yaml")
    rows: list[tuple[str, str, str]] = []
    for dataset in repository_dataset_order():
        if dataset not in contracts:
            raise ValueError(f"{dataset} is declared for analysis but has no registry entry")
        for expected in contracts[dataset].expected_files:
            relative = Path(expected.path).relative_to("data/processed").as_posix()
            role = _registry_role(dataset, Path(relative).name)
            rows.append((dataset, relative, role))
            if role in _SCORE_ROLES:
                rows.append(
                    (dataset, fill_report_name(relative), f"{role}{FILL_REPORT_ROLE_SUFFIX}")
                )
            if dataset in TIME_ORIGIN_DATASETS and role in {
                "bloodchem_analysis_table",
                PRECOMPUTED_ROLE,
            }:
                rows.append((dataset, time_origin_name(relative), TIME_ORIGIN_ROLE))
    return tuple(rows)


def _legacy_inputs(processed: Path) -> tuple[tuple[str, str, str], ...]:
    phenotypes = tuple(
        (dataset, pheno_in(processed, dataset).relative_to(processed).as_posix(), "phenotype")
        for dataset in _LEGACY_GEO_DATASETS
    )
    return (*phenotypes, *_LEGACY_INPUTS)


def analysis_inputs(
    root: Path, schema_version: int = ADOPTION_SCHEMA_VERSION
) -> tuple[tuple[str, str, str], ...]:
    """Return one adoption schema's exact (dataset, path, role) Stage 04 inventory.

    Paths are relative to ``data/processed``.
    """
    if schema_version == ADOPTION_SCHEMA_VERSION:
        return _registry_inputs(Path(root))
    if schema_version == LEGACY_ADOPTION_SCHEMA_VERSION:
        return _legacy_inputs(Path(root) / "data/processed")
    raise ValueError(f"processed checkpoint adoption schema {schema_version!r} is unsupported")


def adoption_schema_version(document: object) -> int:
    """Return a parsed adoption's schema version (2 or 3), refusing anything else."""
    if not isinstance(document, Mapping):
        raise ValueError("processed checkpoint adoption root schema drift")
    version = document.get("schema_version")
    if type(version) is not int or version not in {
        ADOPTION_SCHEMA_VERSION,
        LEGACY_ADOPTION_SCHEMA_VERSION,
    }:
        raise ValueError(f"processed checkpoint adoption schema {version!r} is unsupported")
    return version


def resolve_adopted_analysis_inputs(root: Path, adoption_path: Path) -> tuple[InputIdentity, ...]:
    """Check an adoption's inventory and return the identities of the files frame readers may use.

    The adoption's own schema version selects the inventory that it must match path for
    path, and every file's SHA-256 and size must match the adoption.
    """
    root = Path(root).resolve()
    adoption_path = Path(adoption_path)
    document = json.loads(adoption_path.read_text(encoding="utf-8"))
    version = adoption_schema_version(document)
    inventory = document.get("analysis_input_inventory")
    expected_paths = tuple(
        f"data/processed/{relative}" for _dataset, relative, _role in analysis_inputs(root, version)
    )
    if (
        not isinstance(inventory, list)
        or tuple(row.get("path") if isinstance(row, dict) else None for row in inventory)
        != expected_paths
    ):
        raise ValueError("processed checkpoint analysis input inventory drift")
    resolved: list[InputIdentity] = []
    for row, relative in zip(inventory, expected_paths, strict=True):
        if not isinstance(row, dict):
            raise ValueError("processed checkpoint analysis input inventory drift")
        path = root / relative
        if not path.is_file():
            raise ValueError(f"processed checkpoint input is unavailable or unsafe: {relative}")
        identity = file_input_identity(path, root=root)
        if (
            row.get("observed_sha256") != identity.sha256
            or row.get("observed_size") != identity.size_bytes
        ):
            raise ValueError(f"processed checkpoint input identity drift: {relative}")
        resolved.append(identity)
    return tuple(resolved)


def require_current_adoption(adoption_path: Path) -> None:
    """Refuse an adoption older than schema 3, naming the steps that produce a current one."""
    document = json.loads(Path(adoption_path).read_text(encoding="utf-8"))
    version = adoption_schema_version(document)
    if version != ADOPTION_SCHEMA_VERSION:
        raise ValueError(
            f"processed checkpoint adoption is schema {version}, which predates the pyaging "
            "fill reports; frame diagnostics need an adoption of "
            f"schema {ADOPTION_SCHEMA_VERSION}: run `make heavy`, pass the population gate, "
            "and adopt with `scripts/08_verification/verify_processed_checkpoint.py --write`"
        )


def _require_relative_path(raw_path: object) -> Path:
    """Reject an unsafe manifest path before resolving it against a concrete root."""
    if not isinstance(raw_path, str):
        raise ValueError("checkpoint path must be a string")
    relative = Path(raw_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("checkpoint path must remain inside the repository")
    return relative


def _contained_path(root: Path, raw_path: object) -> Path:
    """Resolve one declared file path and check that its target stays in the repository."""
    candidate = root / _require_relative_path(raw_path)
    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"checkpoint path is not a file: {raw_path}") from error
    if not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError("checkpoint path must remain inside the repository")
    if not resolved_candidate.is_file():
        raise ValueError(f"checkpoint path is not a file: {raw_path}")
    return resolved_candidate


class HeavyRecord(NamedTuple):
    """The heavy provenance record that published one processed file."""

    path: str
    """Repository-relative record path."""
    sha256: str
    """SHA-256 of the record's bytes."""
    output_sha256: str
    """The SHA-256 the record holds for the processed file."""

    def binding(self) -> dict[str, str]:
        """Return the record identity an adoption row carries."""
        return {"path": self.path, "sha256": self.sha256}


def _heavy_record_outputs(root: Path) -> dict[str, HeavyRecord]:
    """Index every heavy provenance record's outputs by destination.

    Raises:
        ValueError: If a record is not a regular file, is malformed, or names an
            output another record also names.
    """
    directory = root / HEAVY_RECORD_DIRECTORY
    if not directory.is_dir():
        return {}
    index: dict[str, HeavyRecord] = {}
    for path in sorted(directory.glob("*.json")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"heavy provenance record is not a regular file: {relative}")
        payload = path.read_bytes()
        document = json.loads(payload)
        outputs = document.get("outputs") if isinstance(document, dict) else None
        if not isinstance(document, dict) or not isinstance(document.get("stage_identifier"), str):
            raise ValueError(f"heavy provenance record is malformed: {relative}")
        if not isinstance(outputs, list) or not outputs:
            raise ValueError(f"heavy provenance record names no outputs: {relative}")
        record_sha256 = hashlib.sha256(payload).hexdigest()
        for item in outputs:
            destination = item.get("destination") if isinstance(item, dict) else None
            digest = item.get("sha256") if isinstance(item, dict) else None
            if not isinstance(destination, str) or not isinstance(digest, str):
                raise ValueError(f"heavy provenance record output is malformed: {relative}")
            if destination in index:
                raise ValueError(
                    f"{destination} is claimed by two heavy provenance records: "
                    f"{index[destination].path} and {relative}"
                )
            index[destination] = HeavyRecord(relative, record_sha256, digest)
    return index


def require_heavy_records(root: Path, paths: Sequence[str]) -> dict[str, HeavyRecord]:
    """Return each processed file's heavy provenance record after checking the file's SHA-256.

    Args:
        root: Repository root.
        paths: Repository-relative processed files (``data/processed/...``).

    Raises:
        ValueError: If a file has no heavy provenance record under
            ``results/reports/provenance`` or its SHA-256 differs from the output
            hash its record holds.
    """
    root = Path(root)
    index = _heavy_record_outputs(root)
    records: dict[str, HeavyRecord] = {}
    for relative in paths:
        record = index.get(relative)
        if record is None:
            raise ValueError(
                f"{relative} has no heavy provenance record under {HEAVY_RECORD_DIRECTORY}"
            )
        if sha256_file(_contained_path(root, relative)) != record.output_sha256:
            raise ValueError(f"{relative} differs from its heavy provenance record {record.path}")
        records[relative] = record
    return records


class FillInputs(NamedTuple):
    """Adopted fill reports per cohort and NHANES respondents' follow-up origins."""

    fill_reports: Mapping[str, pd.DataFrame]
    time_origins: Mapping[str, pd.Series]


def load_adopted_fill_inputs(root: Path, adoption_path: Path) -> FillInputs:
    """Authenticate a schema-3 adoption and read its fill reports and time origins.

    The function concatenates each cohort's fill reports across its score tables and
    indexes the time origins by ``sampleID``. It reads no file until it has
    authenticated the whole inventory.
    """
    require_current_adoption(adoption_path)
    root = Path(root).resolve()
    resolve_adopted_analysis_inputs(root, adoption_path)
    reports: dict[str, list[pd.DataFrame]] = {}
    origins: dict[str, pd.Series] = {}
    for dataset, relative, role in analysis_inputs(root):
        path = root / "data/processed" / relative
        if role.endswith(FILL_REPORT_ROLE_SUFFIX):
            report = pd.read_csv(path, dtype={"sample": str, "clock": str})
            if tuple(report.columns) != FILL_REPORT_COLUMNS:
                raise ValueError(f"adopted fill report schema drift: {relative}")
            reports.setdefault(dataset, []).append(report)
        elif role == TIME_ORIGIN_ROLE:
            table = pd.read_csv(path, dtype=str)
            if tuple(table.columns) != TIME_ORIGIN_COLUMNS:
                raise ValueError(f"adopted time-origin schema drift: {relative}")
            if not table["time_origin"].isin(TIME_ORIGINS).all():
                raise ValueError(f"adopted time origins outside {TIME_ORIGINS}: {relative}")
            origins[dataset] = pd.Series(
                table["time_origin"].to_numpy(), index=pd.Index(table["sampleID"])
            )
    return FillInputs(
        {dataset: pd.concat(parts, ignore_index=True) for dataset, parts in reports.items()},
        origins,
    )


def _identifier_column(frame: pd.DataFrame) -> str:
    """Return the sample identifier column, falling back to the first column."""
    return next(
        (column for column in ("gsm", "sampleID", "sample_id", "sample") if column in frame),
        frame.columns[0],
    )


def _ordered_identifier_sha256(values: Sequence[object]) -> str:
    """Hash a source-order identifier vector with an unambiguous final newline."""
    payload = "\n".join(str(value) for value in values) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def _csv_identity(processed: Path, dataset: str, relative: str, role: str) -> dict[str, object]:
    """Return a file's hash, size, columns, row count, missing cells and identifier-order hash."""
    path = processed / relative
    frame = pd.read_csv(path)
    identifier = _identifier_column(frame)
    return {
        "columns": frame.columns.tolist(),
        "dataset": dataset,
        "missing_cells": int(frame.isna().sum().sum()),
        "observed_sha256": sha256_file(path),
        "observed_size": path.stat().st_size,
        "ordered_identifier_sha256": _ordered_identifier_sha256(frame[identifier]),
        "path": f"data/processed/{relative}",
        "role": role,
        "rows": len(frame),
    }


def build_adoption_report(root: Path) -> dict[str, object]:
    """Build the deterministic schema-3 adoption report from the current local files.

    Args:
        root: Repository root containing ``config/datasets.yaml`` and ``data/processed``.

    Returns:
        JSON-serializable adoption report recording the current identity of every
        Stage 04 input and fill report, and the heavy provenance record (path and
        SHA-256) that published it. The report authorizes nothing by itself.
        Adoption is the explicit ``verify_processed_checkpoint.py --write`` step,
        taken after the user passes the population gate.

    Raises:
        ValueError: If a file has no heavy provenance record or differs from it
            (:func:`require_heavy_records`).
    """
    root = Path(root)
    processed = root / "data" / "processed"
    inventory = [
        _csv_identity(processed, dataset, relative, role)
        for dataset, relative, role in analysis_inputs(root)
    ]
    records = require_heavy_records(root, [str(row["path"]) for row in inventory])
    for row in inventory:
        row["heavy_record"] = records[str(row["path"])].binding()
    return {
        "analysis_input_inventory": inventory,
        "schema_version": ADOPTION_SCHEMA_VERSION,
        "scoring": "pyaging_0.6.2_with_cpgpt_0.0.13_proxies",
        "status": "user_authorized_pyaging_checkpoint",
    }


def render_adoption_report(root: Path) -> bytes:
    """Serialize the current adoption report deterministically as UTF-8 JSON."""
    return (json.dumps(build_adoption_report(root), indent=2, sort_keys=True) + "\n").encode()
