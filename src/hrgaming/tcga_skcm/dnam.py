"""Strict assembly of paired TCGA-SKCM SeSAMe level-3 450K beta values."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

_CPG_ID = re.compile(r"^cg[0-9]{8}$")
_DECLARED_NON_CPG_450K_ID = re.compile(
    r"^(?:ch\.(?:[0-9]+|X|Y)\.[0-9]+[FR]|rs[0-9]+|ctl_[A-Za-z0-9_]+)$"
)
_MISSING_TOKEN = "NA"
_BETA_SUFFIX = ".methylation_array.sesame.level3betas.txt"
_REQUIRED_LEDGER_COLUMNS = ("sample_id", "dnam_file_id", "dnam_file_name")


def parse_450k_betas(path: Path) -> pd.Series:
    """Parse one headerless GDC SeSAMe Level 3 beta-value file.

    Args:
        path: Immutable GDC TXT file. Every nonempty row must contain a
            recognized 450K CpG, chromosome, SNP, or control probe identifier
            and either a numeric beta in the closed unit interval or the exact
            declared missing token ``NA``.

    Returns:
        Float Series in source order, indexed by unique ``cg`` probe
        identifier. Declared chromosome, SNP, and control probes are validated
        but excluded from the CpG matrix. Missing values remain ``NaN`` and are
        never imputed here.

    Raises:
        ValueError: If the file is unreadable, empty, malformed, duplicated,
            uses an undeclared missing token, or contains an invalid beta.
    """
    source = Path(path)
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read 450K beta file: {source}") from exc
    if not lines:
        raise ValueError("450K beta file must contain at least one CpG row")

    identifiers: list[str] = []
    values: list[float] = []
    for line_number, line in enumerate(lines, start=1):
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"450K beta row {line_number} must contain exactly two columns")
        identifier, token = fields
        is_cpg = _CPG_ID.fullmatch(identifier) is not None
        if not is_cpg and _DECLARED_NON_CPG_450K_ID.fullmatch(identifier) is None:
            raise ValueError(f"450K beta row {line_number} has an invalid CpG probe identifier")
        if token == _MISSING_TOKEN:
            value = math.nan
        else:
            if token.strip().lower() in {"", "na", "n/a", "nan", "null", "."}:
                raise ValueError(
                    f"450K beta row {line_number} missing token must be exactly {_MISSING_TOKEN}"
                )
            try:
                value = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"450K beta row {line_number} must contain numeric beta or NA"
                ) from exc
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"450K beta row {line_number} beta must be finite and in [0, 1]")
        if is_cpg:
            identifiers.append(identifier)
            values.append(value)

    index = pd.Index(identifiers, name="cpg_id")
    if index.empty:
        raise ValueError("450K beta file must contain at least one CpG probe")
    if index.duplicated().any():
        duplicate = index[index.duplicated()].unique().tolist()
        raise ValueError(f"450K beta file has duplicate CpG probe identifiers: {duplicate}")
    return pd.Series(values, index=index, dtype="float64", name="beta")


def build_beta_matrix(selected: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Build the selected samples' level-3 betas as a samples-by-CpG matrix.

    Files are parsed one at a time into one preallocated float array, so peak memory is one matrix
    plus one file.

    Args:
        selected: Selected ledger with one unique ``sample_id``, ``dnam_file_id``, and
            ``dnam_file_name`` per row. Row order is the output sample order.
        raw_dir: Directory holding the named GDC beta files, which are only read.

    Returns:
        DataFrame: Float betas indexed by ``sample_id`` in ledger order, with the CpGs sorted
            lexically as columns. Missing betas stay ``NaN``.

    Raises:
        ValueError: If the ledger is malformed, a file is missing or invalid, or the files disagree
            on their CpG inventory.
    """
    _validate_selected_ledger(selected)
    directory = Path(raw_dir)
    if not directory.is_dir():
        raise ValueError(f"raw 450K beta directory does not exist: {directory}")
    rows = selected.loc[:, list(_REQUIRED_LEDGER_COLUMNS)].itertuples(index=False)
    values: np.ndarray | None = None
    cpgs: pd.Index | None = None
    for position, row in enumerate(rows):
        betas = parse_450k_betas(_declared_raw_file(directory, str(row.dnam_file_name)))
        if cpgs is None:
            cpgs = betas.index.sort_values()
            values = np.empty((len(selected), len(cpgs)), dtype="float64")
        elif len(betas) != len(cpgs) or not betas.index.isin(cpgs).all():
            raise ValueError(f"450K CpG inventory drift for selected sample {row.sample_id}")
        assert values is not None
        values[position] = betas.reindex(cpgs).to_numpy(dtype="float64")
    assert values is not None and cpgs is not None
    return pd.DataFrame(
        values,
        index=pd.Index(selected["sample_id"].astype(str), name="sample_id"),
        columns=pd.Index(cpgs.astype(str), name="cpg"),
        copy=False,
    )


def _validate_selected_ledger(selected: pd.DataFrame) -> None:
    if not isinstance(selected, pd.DataFrame):
        raise ValueError("selected-sample ledger must be a pandas DataFrame")
    missing = sorted(set(_REQUIRED_LEDGER_COLUMNS) - set(selected.columns))
    if missing:
        raise ValueError(f"selected-sample ledger is missing required columns: {missing}")
    if selected.empty:
        raise ValueError("selected-sample ledger must not be empty")
    for column in _REQUIRED_LEDGER_COLUMNS:
        values = selected[column]
        if (
            values.isna().any()
            or not values.map(lambda value: isinstance(value, str) and bool(value)).all()
        ):
            raise ValueError(f"selected-sample ledger {column} must contain non-empty strings")
        if values.duplicated().any():
            raise ValueError(f"selected-sample ledger has duplicate {column} values")


def _declared_raw_file(raw_dir: Path, filename: str) -> Path:
    candidate = (raw_dir / filename).resolve(strict=False)
    root = raw_dir.resolve(strict=True)
    if Path(filename).name != filename or not filename.endswith(_BETA_SUFFIX):
        raise ValueError("selected DNAm filename must be a contained SeSAMe Level 3 beta filename")
    if not candidate.is_relative_to(root):
        raise ValueError("selected DNAm filename must be contained in raw directory")
    if not candidate.is_file():
        raise ValueError(f"selected 450K beta file is missing: {filename}")
    return candidate


__all__ = ["build_beta_matrix", "parse_450k_betas"]
