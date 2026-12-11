"""Phenotype tables and beta matrices for the declared GEO DNA-methylation cohorts.

Phenotypes come from the deposited series-matrix sample characteristics. The
builder reconstructs no field from processed files. Each cohort's characteristic keys,
codes, and time units are declared once in :data:`GEO_COHORTS`, and the matching
dataset schema under ``config/schemas`` documents the same fields.

Beta matrices come from each cohort's deposited processed matrix
(:data:`BETA_SOURCES`). They are stored as Parquet with one row per CpG and one
column per GSM, because a samples-by-CpG Parquet file with ~900,000 columns
exceeds pyarrow's default footer limits; :func:`read_beta_matrix` returns the
samples-by-CpG frame.

Run as ``python -m hrgaming.geo_cohorts {phenotype,betas}``. The Snakemake rules
``build_geo_phenotype`` and ``build_geo_betas`` call it.
"""

from __future__ import annotations

import argparse
import gzip
import io
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd

from hrgaming.acquisition import read_manifest, verified_inputs
from hrgaming.arrays import read_parquet_rows
from hrgaming.geo_io import MISSING_NUMERIC_TOKENS, extract_first_numeric, parse_characteristics
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.rule_logging import add_log_arguments, rule_log

SERIES_MATRIX_SUFFIX = "_series_matrix.txt.gz"


@dataclass(frozen=True)
class Endpoint:
    """One survival endpoint read from two series-matrix characteristics.

    ``event_missing`` lists raw values the depositor defines as unknown; any
    other value that is not 0 or 1 fails the build.
    """

    name: str
    time_key: str
    event_key: str
    time_unit: Literal["months", "days"]
    event_missing: frozenset[str] = frozenset()


@dataclass(frozen=True)
class GeoCohort:
    """Characteristic keys and codes for one GEO cohort, whose first endpoint is primary.

    ``sex_codes`` maps each deposited value (compared case-insensitively) to
    ``female`` or ``male``.
    """

    age_key: str
    sex_key: str
    sex_codes: Mapping[str, str]
    endpoints: tuple[Endpoint, ...]


_LETTER_SEX = MappingProxyType({"f": "female", "m": "male"})

GEO_COHORTS: Mapping[str, GeoCohort] = MappingProxyType(
    {
        "GSE224218": GeoCohort(
            "age",
            "sex",
            MappingProxyType({"female": "female", "male": "male"}),
            (
                Endpoint("OS", "overall survival (months)", "death (0=no, 1=yes)", "months"),
                Endpoint(
                    "PFS",
                    "progression-free survival (months)",
                    "progression (0=no, 1=yes)",
                    "months",
                ),
            ),
        ),
        "GSE279950": GeoCohort(
            "age_at_diagnosis",
            "sex",
            _LETTER_SEX,
            (
                Endpoint("NTFS", "ntfstime_days", "ntfsstatus", "days"),
                Endpoint("RANOPFS", "rano_pfstime_days", "rano_pfsstatus", "days"),
            ),
        ),
        "GSE240704": GeoCohort(
            "age at time of surgery (years)",
            "sex (0=male, 1=female)",
            MappingProxyType({"0": "male", "1": "female"}),
            (
                Endpoint(
                    "OS",
                    "overall survival [months]",
                    "dead at last follow-up [0=no, 1=yes, 2=n/a]",
                    "months",
                    frozenset({"2"}),
                ),
                Endpoint(
                    "PFS",
                    "progression-free survival [months]",
                    "tumor progression [0=no, 1=yes, 2=n/a]",
                    "months",
                    frozenset({"2"}),
                ),
            ),
        ),
    }
)


@dataclass(frozen=True)
class BetaSource:
    """A deposited probe-by-sample matrix and how its sample columns name GSMs.

    ``sample_key`` is ``sentrix`` (an array barcode also present in the GSM's
    IDAT file names), ``title_suffix`` (a whole column name such as
    ``P670_001`` or ``P670_036Bis`` that ends the GSM title), or
    ``title_number`` (``SAMPLE <n>`` matching a title ending ``#<n>``).
    """

    file_name: str
    separator: str
    sample_key: Literal["sentrix", "title_suffix", "title_number"]
    drop_markers: tuple[str, ...] = field(default=("pval", "detection", "p value"))


BETA_SOURCES: Mapping[str, BetaSource] = MappingProxyType(
    {
        "GSE224218": BetaSource("GSE224218_processed_data.txt.gz", "\t", "sentrix"),
        "GSE279950": BetaSource("GSE279950_MPT_tabProcessed_PBADY.csv.gz", ",", "title_suffix"),
        "GSE240704": BetaSource("GSE240704_Matrix_normalized.txt.gz", "\t", "title_number"),
    }
)


def _cohort(dataset: str) -> GeoCohort:
    try:
        return GEO_COHORTS[dataset]
    except KeyError:
        raise KeyError(f"{dataset} is not a declared GEO cohort") from None


def _characteristics(series_matrices: Sequence[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate characteristics and ID maps across per-platform series matrices."""
    if not series_matrices:
        raise ValueError("at least one series matrix is required")
    parsed = [parse_characteristics(path) for path in series_matrices]
    characteristics = pd.concat([item[0] for item in parsed])
    id_map = pd.concat([item[1] for item in parsed])
    duplicated = characteristics.index[characteristics.index.duplicated()].unique()
    if len(duplicated):
        raise ValueError(f"duplicate GSM across series matrices: {sorted(duplicated)}")
    order = sorted(characteristics.index)
    return characteristics.loc[order], id_map.loc[order]


def _require_keys(dataset: str, characteristics: pd.DataFrame, cohort: GeoCohort) -> None:
    """Fail when a required characteristic is absent from every series matrix.

    Only sex may be absent; the builder then reports it as missing for every sample.
    """
    required = [cohort.age_key]
    for endpoint in cohort.endpoints:
        required += [endpoint.time_key, endpoint.event_key]
    absent = [key for key in required if key not in characteristics]
    if absent:
        raise ValueError(f"{dataset}: required characteristics are absent: {absent}")


def _raw_values(characteristics: pd.DataFrame, key: str) -> pd.Series:
    if key in characteristics:
        return characteristics[key]
    return pd.Series(np.nan, index=characteristics.index, dtype=object)


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def _numeric(
    dataset: str, characteristics: pd.DataFrame, key: str, missing: frozenset[str] = frozenset()
) -> pd.Series:
    """Parse one numeric characteristic and reject undeclared non-numeric text."""
    values = []
    for gsm, raw in _raw_values(characteristics, key).items():
        if _is_missing(raw) or str(raw).strip() in missing:
            values.append(np.nan)
            continue
        number = extract_first_numeric(raw)
        if np.isnan(number) and str(raw).strip().lower() not in MISSING_NUMERIC_TOKENS:
            raise ValueError(f"{dataset}: {key} value {raw!r} for {gsm} is not numeric")
        values.append(number)
    return pd.Series(values, index=characteristics.index, dtype=float)


def _event(dataset: str, characteristics: pd.DataFrame, endpoint: Endpoint) -> pd.Series:
    events = _numeric(dataset, characteristics, endpoint.event_key, endpoint.event_missing)
    invalid = events.notna() & ~events.isin([0.0, 1.0])
    if invalid.any():
        raise ValueError(
            f"{dataset}: {endpoint.event_key} has undeclared codes "
            f"{sorted(events[invalid].unique())}; only 0, 1, or a declared missing code"
        )
    return events


def _sex(dataset: str, characteristics: pd.DataFrame, cohort: GeoCohort) -> pd.Series:
    codes = {key.casefold(): value for key, value in cohort.sex_codes.items()}
    values: list[str | None] = []
    for raw in _raw_values(characteristics, cohort.sex_key):
        text = None if _is_missing(raw) else str(raw).strip()
        if not text:
            values.append(None)
        elif text.casefold() in codes:
            values.append(codes[text.casefold()])
        else:
            raise ValueError(f"{dataset}: {cohort.sex_key} value {text!r} is not a declared code")
    return pd.Series(values, index=characteristics.index, dtype="string")


def build_phenotype(dataset: str, series_matrices: Sequence[Path]) -> pd.DataFrame:
    """Build one cohort's phenotype from its deposited series matrices.

    Args:
        dataset: Declared GEO cohort accession.
        series_matrices: Every per-platform series matrix of the cohort.

    Returns:
        DataFrame: ``gsm, age, sex, <ENDPOINT>_time, <ENDPOINT>_event`` per
        endpoint (primary first), one row per GSM sorted by accession. ``sex``
        is ``female``/``male`` or missing; times keep the deposited unit.

    Raises:
        KeyError: If ``dataset`` is not declared.
        ValueError: On duplicate GSMs, an absent age, time, or event
            characteristic, non-numeric values, or undeclared codes.
    """
    cohort = _cohort(dataset)
    characteristics, _ = _characteristics(series_matrices)
    _require_keys(dataset, characteristics, cohort)
    frame = pd.DataFrame({"gsm": characteristics.index.astype(str)})
    frame["age"] = _numeric(dataset, characteristics, cohort.age_key).to_numpy()
    frame["sex"] = _sex(dataset, characteristics, cohort).array
    for endpoint in cohort.endpoints:
        frame[f"{endpoint.name}_time"] = _numeric(
            dataset, characteristics, endpoint.time_key
        ).to_numpy()
        frame[f"{endpoint.name}_event"] = _event(dataset, characteristics, endpoint).to_numpy()
    return frame


def write_phenotype(frame: pd.DataFrame, path: Path) -> None:
    """Publish a phenotype CSV transactionally after a reopen check."""
    payload = dataframe_csv_bytes(
        frame, index=False, expected_columns=tuple(frame.columns), unique_keys=("gsm",)
    )
    publish_bytes({resolved_destination(path): payload})


def _header(path: Path, separator: str) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [name.strip().strip('"') for name in handle.readline().rstrip("\n").split(separator)]


def _sample_lookup(source: BetaSource, id_map: pd.DataFrame) -> tuple[str, dict[str, str]]:
    """Return the column pattern and its key-to-GSM map for one beta source."""
    if source.sample_key == "sentrix":
        pattern = r"(\d{10,12}_R\d{2}C\d{2})"
        values = id_map["sentrix"]
    elif source.sample_key == "title_suffix":
        pattern = r"^(P\d+_\d+[A-Za-z]*)$"
        values = id_map["title"].astype(str).str.extract(r"_(P\d+_\d+[A-Za-z]*)$")[0]
    else:
        pattern = r"^SAMPLE (\d+)$"
        values = id_map["title"].astype(str).str.extract(r"#(\d+)$")[0]
    missing = [str(gsm) for gsm, key in values.items() if not isinstance(key, str)]
    if missing:
        raise ValueError(f"GSMs without a {source.sample_key} sample key: {missing}")
    lookup: dict[str, str] = {}
    for gsm, key in values.items():
        if key in lookup:
            raise ValueError(f"sample key {key} names two GSMs")
        lookup[str(key)] = str(gsm)
    return pattern, lookup


def build_beta_matrix(
    dataset: str, series_matrices: Sequence[Path], matrix_path: Path
) -> pd.DataFrame:
    """Parse one cohort's deposited beta matrix into samples by CpG.

    Sample columns and series-matrix GSMs must correspond one to one: every
    GSM needs a unique sample key and exactly one beta column.

    Args:
        dataset: GEO cohort with a deposited processed matrix.
        series_matrices: Every per-platform series matrix of the cohort.
        matrix_path: The deposited matrix named by :data:`BETA_SOURCES`.

    Returns:
        DataFrame: Float betas indexed by ``gsm`` (sorted), columns ``cpg`` in
        deposited order; detection p-value columns are dropped.

    Raises:
        ValueError: For a cohort without a deposited matrix, a GSM without a unique
            sample key, an unmapped or duplicated sample column, a GSM without a
            column, a duplicated CpG, or a beta outside [0, 1].
    """
    _cohort(dataset)
    if dataset not in BETA_SOURCES:
        raise ValueError(f"{dataset} has no deposited beta matrix")
    source = BETA_SOURCES[dataset]
    matrix_path = Path(matrix_path)
    if matrix_path.name != source.file_name:
        raise ValueError(f"{dataset}: beta matrix must be {source.file_name}")
    _, id_map = _characteristics(series_matrices)
    header = _header(matrix_path, source.separator)
    keep = [0] + [
        index
        for index, name in enumerate(header)
        if index and not any(marker in name.lower() for marker in source.drop_markers)
    ]
    pattern, lookup = _sample_lookup(source, id_map)
    columns: list[str] = []
    unmapped: list[str] = []
    for index in keep[1:]:
        name = re.sub(r"\.betavalue$", "", header[index], flags=re.IGNORECASE)
        match = re.search(pattern, name)
        gsm = lookup.get(match.group(1)) if match else None
        if gsm is None:
            unmapped.append(header[index])
        columns.append(gsm or "")
    if unmapped:
        raise ValueError(f"{dataset}: beta columns without a GSM: {unmapped}")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{dataset}: two beta columns name the same GSM")
    without_column = sorted(set(id_map.index.astype(str)) - set(columns))
    if without_column:
        raise ValueError(f"{dataset}: GSMs without a beta column: {without_column}")
    kept_names = {header[index] for index in keep}
    if len(kept_names) != len(keep):
        raise ValueError(f"{dataset}: duplicated beta column names")
    values = pd.read_csv(
        matrix_path,
        sep=source.separator,
        usecols=lambda name: name in kept_names,
        index_col=0,
        engine="c",
    ).astype("float64")
    if list(values.columns) != [header[index] for index in keep[1:]]:
        raise ValueError(f"{dataset}: beta matrix columns differ from its header")
    values.columns = pd.Index(columns)
    if values.index.has_duplicates:
        raise ValueError(f"{dataset}: duplicated CpG identifiers")
    finite = values.to_numpy()
    finite = finite[np.isfinite(finite)]
    if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
        raise ValueError(f"{dataset}: betas fall outside [0, 1]")
    betas = values.T.sort_index()
    betas.index.name = "gsm"
    betas.columns = pd.Index(betas.columns.astype(str), name="cpg")
    return betas


def write_beta_matrix(betas: pd.DataFrame, path: Path) -> None:
    """Publish a samples-by-CpG matrix as CpG-by-sample Parquet, transactionally.

    Sample identifiers (GEO GSMs or TCGA sample UUIDs) become the column names. The
    file does not store the index name, and :func:`read_beta_matrix` names it ``sample``.
    """
    if not betas.index.is_unique or betas.index.hasnans:
        raise ValueError("beta matrix index must be unique sample identifiers")
    if not betas.columns.is_unique:
        raise ValueError("beta matrix CpG columns must be unique")
    table = betas.T.astype("float64")
    table.index = pd.Index(table.index.astype(str), name="cpg")
    table.columns = [str(gsm) for gsm in betas.index]
    buffer = io.BytesIO()
    table.reset_index().to_parquet(buffer, engine="pyarrow", index=False, compression="zstd")
    payload = buffer.getvalue()
    reopened = read_beta_matrix(io.BytesIO(payload))
    if (
        reopened.shape != betas.shape
        or not reopened.index.equals(pd.Index(betas.index.astype(str)))
        or not reopened.columns.equals(pd.Index(betas.columns.astype(str), name="cpg"))
        or not np.array_equal(reopened.to_numpy(), betas.to_numpy(dtype="float64"), equal_nan=True)
    ):
        raise ValueError("beta matrix Parquet round trip changed samples, CpGs, or values")
    publish_bytes({resolved_destination(path): payload})


def read_beta_matrix(path: Path | io.BytesIO, cpgs: Collection[str] | None = None) -> pd.DataFrame:
    """Read a beta Parquet file as samples (index ``sample``) by CpG (columns ``cpg``).

    Sample identifiers are GEO GSMs or TCGA-SKCM sample UUIDs. With ``cpgs``,
    only those CpG rows are read (in file order; CpGs the file lacks are
    skipped), without holding the whole matrix in memory.
    """
    if cpgs is not None:
        kept, samples, values = read_parquet_rows(path, "cpg", cpgs)
        return pd.DataFrame(
            values.T,
            index=pd.Index(samples, dtype=str, name="sample"),
            columns=pd.Index(kept, dtype=str, name="cpg"),
        ).astype("float64")
    table = pd.read_parquet(path, engine="pyarrow")
    if table.columns[0] != "cpg":
        raise ValueError("beta Parquet must start with a cpg column")
    betas = table.set_index("cpg").T
    betas.index = pd.Index(betas.index.astype(str), name="sample")
    betas.columns = pd.Index(betas.columns.astype(str), name="cpg")
    return betas.astype("float64")


def main(argv: Sequence[str] | None = None) -> None:
    """Build one cohort's phenotype CSV or beta Parquet for the Snakemake rules."""
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("phenotype", "betas"))
    parser.add_argument("--dataset", required=True, choices=sorted(GEO_COHORTS))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        matrices = sorted(
            name for name in read_manifest(args.manifest) if name.endswith(SERIES_MATRIX_SUFFIX)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.product == "phenotype":
            frame = build_phenotype(args.dataset, verified_inputs(args.manifest, matrices))
            write_phenotype(frame, args.output)
            logger.info(
                "{}: {} samples, sex missing {}, columns {}",
                args.dataset,
                len(frame),
                int(frame["sex"].isna().sum()),
                list(frame.columns),
            )
        else:
            source = BETA_SOURCES[args.dataset]
            *verified_matrices, matrix_path = verified_inputs(
                args.manifest, [*matrices, source.file_name]
            )
            betas = build_beta_matrix(args.dataset, verified_matrices, matrix_path)
            write_beta_matrix(betas, args.output)
            logger.info("{}: betas {} samples x {} CpG", args.dataset, *betas.shape)


if __name__ == "__main__":
    main()
