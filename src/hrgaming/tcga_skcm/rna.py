"""Strict assembly of the paired TCGA-SKCM STAR Counts matrix.

The matrix holds raw integer STAR ``unstranded`` counts keyed by unversioned Ensembl gene IDs
(duplicates after stripping are summed). It is stored as Parquet with one row per gene and one
column per sample. :func:`read_rna_counts` returns the samples-by-gene frame.
"""

from __future__ import annotations

import io
import re
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.arrays import read_parquet_rows
from hrgaming.io import publish_bytes, resolved_destination

_STAR_SOURCE_METRICS = (
    "source_rows",
    "version_stripped_ids",
    "duplicate_version_stripped_ids",
    "zero_counts",
)

_GENCODE_HEADER = "# gene-model: GENCODE v36"
_STAR_COLUMNS = (
    "gene_id",
    "gene_name",
    "gene_type",
    "unstranded",
    "stranded_first",
    "stranded_second",
    "tpm_unstranded",
    "fpkm_unstranded",
    "fpkm_uq_unstranded",
)
_ENSEMBL_GENE_ID = re.compile(r"^(ENSG[0-9]+)(?:\.[0-9]+)?(?:_PAR_Y)?$")
_STAR_SUMMARY_IDS = frozenset({"N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"})
_REQUIRED_LEDGER_COLUMNS = ("sample_id", "rna_file_id", "rna_file_name")


def parse_star_counts(path: Path) -> pd.Series:
    """Parse one GDC GENCODE v36 STAR Counts file into raw unstranded counts.

    Args:
        path: Immutable STAR Counts TSV carrying the exact GDC GENCODE v36
            header and the standard STAR count-column inventory.

    Returns:
        A nonnegative integer Series indexed by terminal-version-stripped
        Ensembl gene ID. The GENCODE ``_PAR_Y`` pseudoautosomal suffix is also
        removed; such rows must count zero. Multiple rows for one canonical
        Ensembl ID are summed in their input order. The index is named ``ensembl_gene_id``.

    Raises:
        ValueError: If the GENCODE/header schema, gene identifiers, or raw
            counts are invalid.
    """
    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read STAR Counts file: {source}") from exc
    if len(lines) < 3:
        raise ValueError("STAR Counts file must contain GENCODE metadata, header, and data")
    if lines[0] != _GENCODE_HEADER:
        raise ValueError("STAR Counts file must declare GENCODE v36")
    header = tuple(lines[1].split("\t"))
    if header != _STAR_COLUMNS:
        if "unstranded" not in header:
            raise ValueError("STAR Counts file is missing the required unstranded column")
        raise ValueError("STAR Counts columns do not match the required STAR - Counts schema")

    identifiers: list[str] = []
    values: list[int] = []
    version_stripped = 0
    source_rows = 0
    for line_number, line in enumerate(lines[2:], start=3):
        fields = line.split("\t")
        if len(fields) != len(_STAR_COLUMNS):
            raise ValueError(f"STAR Counts row {line_number} has an unexpected column count")
        raw_identifier = fields[0]
        if raw_identifier in _STAR_SUMMARY_IDS:
            continue
        matched = _ENSEMBL_GENE_ID.fullmatch(raw_identifier)
        if matched is None:
            raise ValueError(f"STAR Counts row {line_number} has an invalid Ensembl gene ID")
        raw_count = fields[3]
        if not raw_count.isdecimal():
            raise ValueError(
                f"STAR Counts row {line_number} unstranded count must be a nonnegative integer"
            )
        identifier = matched.group(1)
        if raw_identifier.endswith("_PAR_Y") and int(raw_count) != 0:
            raise ValueError(
                f"STAR Counts row {line_number} has a nonzero _PAR_Y count; only zero-count "
                "pseudoautosomal Y rows may fold into their X gene"
            )
        source_rows += 1
        version_stripped += int(identifier != raw_identifier)
        identifiers.append(identifier)
        values.append(int(raw_count))
    if not identifiers:
        raise ValueError("STAR Counts file contains no Ensembl gene rows")

    source_counts = pd.Series(values, index=pd.Index(identifiers, name="ensembl_gene_id"))
    counts = source_counts.groupby(level=0, sort=False).sum().astype("int64")
    counts.index.name = "ensembl_gene_id"
    counts.attrs = {
        "source_rows": source_rows,
        "version_stripped_ids": version_stripped,
        "duplicate_version_stripped_ids": source_rows - len(counts),
        "zero_counts": int((counts == 0).sum()),
    }
    return counts


def build_rna_count_matrix(
    selected: pd.DataFrame, raw_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a genes-by-selected-sample raw-count matrix from immutable STAR files.

    Args:
        selected: Selected-sample ledger enriched from the frozen manifest with
            ``sample_id``, ``rna_file_id``, and ``rna_file_name``. One row must
            represent one selected RNA sample and filename.
        raw_dir: Immutable GDC assay directory containing the declared STAR
            files. Only read; no file is created or changed.

    Returns:
        The version-stripped Ensembl genes-by-samples count matrix and a
        feature/library accounting report. Matrix columns retain selected-ledger
        order; the report contains global source/feature/missingness metrics and
        one deterministic library-size row per selected sample.

    Raises:
        ValueError: If the ledger is malformed, a selected assay file is absent,
            or parsed genes do not agree exactly in deterministic order.
    """
    _validate_selected_ledger(selected)
    directory = Path(raw_dir)
    if not directory.is_dir():
        raise ValueError(f"raw STAR Counts directory does not exist: {directory}")

    counts_by_sample: dict[str, pd.Series] = {}
    expected_index: pd.Index | None = None
    summary = dict.fromkeys(_STAR_SOURCE_METRICS, 0)
    library_rows: list[dict[str, object]] = []
    for row in selected.loc[:, list(_REQUIRED_LEDGER_COLUMNS)].itertuples(index=False):
        sample_id = str(row.sample_id)
        filename = str(row.rna_file_name)
        path = _declared_raw_file(directory, filename)
        counts = parse_star_counts(path)
        if expected_index is None:
            expected_index = counts.index
        elif not counts.index.equals(expected_index):
            raise ValueError(f"STAR Counts gene order drift for selected sample {sample_id}")
        counts_by_sample[sample_id] = counts
        for metric in summary:
            summary[metric] += int(counts.attrs[metric])
        library_rows.append(
            {
                "scope": "sample",
                "sample_id": sample_id,
                "metric": f"library_size:{sample_id}",
                "value": int(counts.sum()),
            }
        )

    if expected_index is None:
        raise ValueError("selected-sample ledger must not be empty")
    matrix = pd.DataFrame(counts_by_sample, index=expected_index, dtype="int64")
    matrix.index.name = "ensembl_gene_id"
    matrix = matrix.loc[:, selected["sample_id"].tolist()]
    missing_count = int(matrix.isna().sum().sum())
    if missing_count:
        raise ValueError("STAR Counts matrix has unexpected feature missingness")
    report_rows: list[dict[str, object]] = [
        {"scope": "matrix", "sample_id": pd.NA, "metric": metric, "value": value}
        for metric, value in summary.items()
    ]
    report_rows.extend(
        [
            {
                "scope": "matrix",
                "sample_id": pd.NA,
                "metric": "missing_feature_values",
                "value": missing_count,
            },
            {
                "scope": "matrix",
                "sample_id": pd.NA,
                "metric": "missing_feature_fraction",
                "value": 0.0,
            },
        ]
    )
    report = pd.DataFrame(report_rows + library_rows)
    return matrix, report


def _validate_selected_ledger(selected: pd.DataFrame) -> None:
    """Reject ledger ambiguity before any immutable assay file is read."""
    if not isinstance(selected, pd.DataFrame):
        raise ValueError("selected-sample ledger must be a pandas DataFrame")
    missing = sorted(set(_REQUIRED_LEDGER_COLUMNS) - set(selected.columns))
    if missing:
        raise ValueError(f"selected-sample ledger is missing required columns: {missing}")
    if selected.empty:
        raise ValueError("selected-sample ledger must not be empty")
    for column in _REQUIRED_LEDGER_COLUMNS:
        values = selected[column]
        valid_strings = values.map(lambda value: isinstance(value, str) and value)
        if values.isna().any() or not valid_strings.all():
            raise ValueError(f"selected-sample ledger {column} must contain non-empty strings")
        if values.duplicated().any():
            raise ValueError(f"selected-sample ledger has duplicate {column} values")


def _declared_raw_file(raw_dir: Path, filename: str) -> Path:
    """Resolve one manifest-derived filename without allowing directory escape."""
    candidate = (raw_dir / filename).resolve(strict=False)
    root = raw_dir.resolve(strict=True)
    if Path(filename).name != filename or not candidate.is_relative_to(root):
        raise ValueError("selected RNA filename must be a contained manifest filename")
    if not candidate.is_file():
        raise ValueError(f"selected STAR Counts file is missing: {filename}")
    return candidate


def write_rna_counts(counts: pd.DataFrame, path: Path) -> None:
    """Publish a genes-by-samples count matrix as Parquet after a reopen check.

    Args:
        counts: Nonnegative ``int64`` counts indexed by unique ``ensembl_gene_id``
            with unique sample columns.
        path: Destination Parquet file.

    Raises:
        ValueError: If identifiers are not unique, a count is not a nonnegative
            ``int64``, or the Parquet round trip changes the matrix.
    """
    if counts.index.name != "ensembl_gene_id" or not counts.index.is_unique:
        raise ValueError("RNA counts index must be unique ensembl_gene_id values")
    if not counts.columns.is_unique:
        raise ValueError("RNA counts sample columns must be unique")
    if not (counts.dtypes == np.int64).all() or (counts.to_numpy() < 0).any():
        raise ValueError("RNA counts must be nonnegative int64 values")
    table = counts.copy()
    table.columns = [str(sample) for sample in counts.columns]
    buffer = io.BytesIO()
    table.reset_index().to_parquet(buffer, engine="pyarrow", index=False, compression="zstd")
    payload = buffer.getvalue()
    reopened = read_rna_counts(io.BytesIO(payload))
    if not reopened.equals(_samples_by_gene(table)):
        raise ValueError("RNA counts Parquet round trip changed samples, genes, or counts")
    publish_bytes({resolved_destination(path): payload})


def read_rna_counts(path: Path | io.BytesIO, genes: Collection[str] | None = None) -> pd.DataFrame:
    """Read RNA counts Parquet as samples (index ``sample_id``) by Ensembl gene.

    With ``genes``, only those gene rows are read (in file order; genes the
    file lacks are skipped), without holding the whole matrix in memory.
    """
    if genes is not None:
        kept, samples, values = read_parquet_rows(path, "ensembl_gene_id", genes)
        if values.dtype != np.int64:
            raise ValueError("RNA counts Parquet must hold int64 counts")
        return pd.DataFrame(
            values.T,
            index=pd.Index(samples, dtype=str, name="sample_id"),
            columns=pd.Index(kept, dtype=str, name="ensembl_gene_id"),
        )
    table = pd.read_parquet(path, engine="pyarrow")
    if table.columns[0] != "ensembl_gene_id":
        raise ValueError("RNA counts Parquet must start with an ensembl_gene_id column")
    counts = table.set_index("ensembl_gene_id")
    if not (counts.dtypes == np.int64).all():
        raise ValueError("RNA counts Parquet must hold int64 counts")
    return _samples_by_gene(counts)


def _samples_by_gene(counts: pd.DataFrame) -> pd.DataFrame:
    frame = counts.T
    frame.index = pd.Index(frame.index.astype(str), name="sample_id")
    frame.columns = pd.Index(frame.columns.astype(str), name="ensembl_gene_id")
    return frame


__all__ = [
    "build_rna_count_matrix",
    "parse_star_counts",
    "read_rna_counts",
    "write_rna_counts",
]
