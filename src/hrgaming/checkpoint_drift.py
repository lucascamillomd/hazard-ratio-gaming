"""Report, without writing data, how processed files differ from the adopted checkpoint."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.io import sha256_file
from hrgaming.processed_checkpoint import (
    ADOPTION_SCHEMA_VERSION,
    _contained_path,
    _identifier_column,
    _ordered_identifier_sha256,
    _require_relative_path,
    adoption_schema_version,
    analysis_inputs,
    require_heavy_records,
)

_DISCOVERY_DATE = "2026-08-15"
_REPORT_COMMAND = (
    "uv run --locked python scripts/08_verification/report_processed_checkpoint_drift.py"
)


def _identity(root: Path, relative: str, dataset: str, role: str) -> dict[str, object]:
    """Return the observed identity of one declared CSV input."""
    path = _contained_path(root, relative)
    frame = pd.read_csv(path)
    identifier = _identifier_column(frame)
    return {
        "columns": frame.columns.tolist(),
        "dataset": dataset,
        "missing_cells": int(frame.isna().sum().sum()),
        "ordered_identifier_sha256": _ordered_identifier_sha256(frame[identifier]),
        "path": relative,
        "role": role,
        "rows": len(frame),
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


def _adopted_input_rows(adopted: Mapping[str, object]) -> dict[tuple[str, str], dict[str, object]]:
    """Index the adopted Stage 04 identity rows by their declared dataset and role."""
    rows = adopted.get("analysis_input_inventory")
    if not isinstance(rows, list):
        raise ValueError("adoption record must contain an analysis input inventory")
    indexed: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("adoption analysis input inventory rows must be objects")
        dataset = row.get("dataset")
        role = row.get("role")
        path = row.get("path")
        if not isinstance(dataset, str) or not isinstance(role, str):
            raise ValueError("adoption analysis input inventory rows require dataset and role")
        _require_relative_path(path)
        key = (dataset, role)
        if key in indexed:
            raise ValueError("adoption analysis input inventory has duplicate dataset/role rows")
        copied: dict[str, object] = {}
        for name, value in row.items():
            if not isinstance(name, str):
                raise ValueError("adoption analysis input inventory keys must be strings")
            copied[name] = value
        indexed[key] = copied
    return indexed


def _adopted_standalone_rows(adopted: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the standalone score-file identities kept in the reconciliation records.

    Only a schema-2 adoption has these records, for its microarray tAge and Pasta
    score blocks.
    """
    reconciliations = adopted.get("geo_transcriptomic_reconciliation", [])
    if not isinstance(reconciliations, list):
        raise ValueError("adoption reconciliation inventory must be a list")
    rows: list[dict[str, object]] = []
    for reconciliation in reconciliations:
        if not isinstance(reconciliation, Mapping):
            raise ValueError("adoption reconciliation rows require a dataset")
        dataset = reconciliation.get("dataset")
        if not isinstance(dataset, str):
            raise ValueError("adoption reconciliation rows require a dataset")
        blocks = reconciliation.get("blocks")
        if not isinstance(blocks, Mapping):
            raise ValueError("adoption reconciliation rows require blocks")
        for name in sorted(blocks):
            block = blocks[name]
            if not isinstance(block, Mapping):
                raise ValueError("adoption reconciliation blocks must be objects")
            path = block.get("standalone_path")
            digest = block.get("standalone_sha256")
            size = block.get("standalone_size")
            columns = block.get("columns")
            if (
                not isinstance(path, str)
                or not isinstance(digest, str)
                or not isinstance(size, int)
                or not isinstance(columns, list)
            ):
                raise ValueError("adoption standalone score identity is incomplete")
            _require_relative_path(path)
            rows.append(
                {
                    "columns": columns,
                    "dataset": dataset,
                    "path": path,
                    "role": f"{name}_standalone_scores",
                    "sha256": digest,
                    "size": size,
                }
            )
    return rows


def _comparison_summary(
    standalone: Path, merged: Path, columns: object
) -> dict[str, object] | None:
    """Summarize standalone-minus-merged score differences, or return ``None``.

    The function returns ``None`` unless both score blocks are aligned, finite
    and numeric.
    """
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        return None
    try:
        standalone_header = _raw_csv_header(standalone)
        merged_header = _raw_csv_header(merged)
    except (OSError, csv.Error):
        return None
    if (
        len(columns) != len(set(columns))
        or len(standalone_header) != len(set(standalone_header))
        or len(merged_header) != len(set(merged_header))
    ):
        return None
    standalone_frame = pd.read_csv(standalone)
    merged_frame = pd.read_csv(merged)
    standalone_id = _identifier_column(standalone_frame)
    merged_id = _identifier_column(merged_frame)
    if (
        standalone_id != merged_id
        or not standalone_frame[standalone_id].equals(merged_frame[merged_id])
        or standalone_frame[standalone_id].isna().any()
        or standalone_frame[standalone_id].duplicated().any()
        or merged_frame[merged_id].isna().any()
        or merged_frame[merged_id].duplicated().any()
        or standalone_frame.columns.duplicated().any()
        or merged_frame.columns.duplicated().any()
        or standalone_header != [standalone_id, *columns]
        or [column for column in merged_header if column in columns] != columns
        or list(standalone_frame.columns) != [standalone_id, *columns]
        or [column for column in merged_frame.columns if column in columns] != columns
    ):
        return None
    left = standalone_frame.loc[:, columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    right = merged_frame.loc[:, columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    delta = left - right
    return {
        "columns": columns,
        "exact_value_differences": int(np.count_nonzero(delta)),
        "max_abs_difference": float(np.max(np.abs(delta))),
    }


def _raw_csv_header(path: Path) -> list[str]:
    """Read a CSV header row directly, because pandas renames duplicate labels."""
    with path.open(encoding="utf-8", newline="") as stream:
        try:
            return next(csv.reader(stream, strict=True))
        except StopIteration:
            return []


def _commit_identity(root: Path) -> str:
    """Return the checked-out commit, or ``"unavailable"`` so the report never requires Git."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            cwd=root,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return completed.stdout.strip()


def build_checkpoint_drift_report(root: Path, adopted: Mapping[str, object]) -> dict[str, object]:
    """Report how current files differ from the adopted checkpoint without replacing it.

    The function compares current files with the inventory of the adoption's own
    schema version, so it never compares a schema-2 adoption with schema-3 files.
    Under schema 3, each current file must match the output hash in its heavy
    provenance record, and the function raises otherwise. The report shows that
    record beside the file's observed identity. A rewritten record with unchanged
    file bytes does not count as drift here. The adoption binds the record bytes,
    so ``verify_processed_checkpoint.py`` rejects such a record.

    Args:
        root: Repository root containing the declared data and report locations.
        adopted: Parsed ``processed_checkpoint_adoption.json`` document.

    Returns:
        A JSON-serializable, read-only diagnostic. It has no adoption-replacement field.

    Raises:
        ValueError: If a schema-3 file has no heavy provenance record or differs from
            it.
    """
    root = Path(root).resolve()
    schema_version = adoption_schema_version(adopted)
    adopted_inputs = _adopted_input_rows(adopted)
    records: list[dict[str, object]] = []

    for adopted_row in _adopted_standalone_rows(adopted):
        relative = adopted_row["path"]
        dataset = adopted_row["dataset"]
        role = adopted_row["role"]
        if (
            not isinstance(relative, str)
            or not isinstance(dataset, str)
            or not isinstance(role, str)
        ):
            raise ValueError("adopted checkpoint identity fields must be strings")
        observed = _identity(root, relative, dataset, role)
        merged = _contained_path(root, f"data/processed/{dataset}_transcriptomic_scores.csv")
        summary = _comparison_summary(
            _contained_path(root, relative), merged, adopted_row["columns"]
        )
        records.append(
            {
                "adopted": adopted_row,
                "current_numeric_delta_summary": summary,
                "observed": observed,
            }
        )

    declared = analysis_inputs(root, schema_version)
    heavy_records = (
        require_heavy_records(root, [f"data/processed/{relative}" for _d, relative, _r in declared])
        if schema_version == ADOPTION_SCHEMA_VERSION
        else {}
    )
    observed_keys: set[tuple[str, str]] = set()
    for dataset, relative, role in declared:
        key = (dataset, role)
        if key in observed_keys:
            raise ValueError("declared Stage 04 inputs have duplicate dataset/role rows")
        observed_keys.add(key)
        path = f"data/processed/{relative}"
        observed = _identity(root, path, dataset, role)
        if path in heavy_records:
            observed["heavy_record"] = heavy_records[path].binding()
        records.append(
            {
                "adopted": adopted_inputs.get(key),
                "current_numeric_delta_summary": None,
                "observed": observed,
            }
        )

    stale_adoptions = sorted(set(adopted_inputs).difference(observed_keys))
    for key in stale_adoptions:
        records.append(
            {
                "adopted": adopted_inputs[key],
                "current_numeric_delta_summary": None,
                "observed": None,
            }
        )

    mismatches = []
    for record in records:
        adopted_row = record["adopted"]
        observed_row = record["observed"]
        adopted_sha256 = (
            adopted_row.get("observed_sha256", adopted_row.get("sha256"))
            if isinstance(adopted_row, dict)
            else None
        )
        observed_sha256 = observed_row.get("sha256") if isinstance(observed_row, dict) else None
        if adopted_sha256 == observed_sha256:
            continue
        mismatches.append(
            {
                "adopted": adopted_row,
                "adopted_sha256": adopted_sha256,
                "current_numeric_delta_summary": record["current_numeric_delta_summary"],
                "disposition": "unresolved",
                "observed": observed_row,
                "observed_sha256": observed_sha256,
            }
        )

    return {
        "adoption_manifest": {
            "path": "results/reports/processed_checkpoint_adoption.json",
            "sha256": sha256_file(
                _contained_path(root, "results/reports/processed_checkpoint_adoption.json")
            ),
        },
        "diagnostic_context": {
            "commands": [_REPORT_COMMAND],
            "commit": _commit_identity(root),
            "python": platform.python_version(),
        },
        "discovery_date": _DISCOVERY_DATE,
        "disposition": "unresolved" if mismatches else "no_drift_observed",
        "mismatches": mismatches,
        "schema_version": 1,
    }


def render_drift_report(report: Mapping[str, object]) -> bytes:
    """Serialize a drift report as deterministic UTF-8 JSON bytes."""
    return (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
