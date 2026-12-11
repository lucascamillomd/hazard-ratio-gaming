"""Parse GEO series_matrix.txt.gz files into sample metadata and a data matrix.

The parser reads the gzip text directly and does not depend on GEOparse. It handles
the ``key: value`` cells of ``!Sample_characteristics_ch1`` rows and the data block
between ``!series_matrix_table_begin`` and ``!series_matrix_table_end``. Run as a
script with a series-matrix path, it prints the shapes of the parsed tables and
writes nothing.
"""

import gzip
import io
import re
from os import PathLike

import pandas as pd

MISSING_NUMERIC_TOKENS = frozenset({"", "na", "n/a", "nan", "unknown"})
"""Case-insensitive GEO characteristic tokens that the reader treats as missing numbers."""


def extract_first_numeric(value: object) -> float:
    """Extract the first embedded number from one GEO characteristic value.

    Args:
        value: Raw GEO characteristic value. ``None`` and the exact,
            case-insensitive tokens in :data:`MISSING_NUMERIC_TOKENS` are missing.

    Returns:
        The first signed integer or decimal value, or NaN when the value is a
        declared missing token or contains no number.
    """
    if value is None:
        return float("nan")
    text = str(value).strip()
    if text.lower() in MISSING_NUMERIC_TOKENS:
        return float("nan")
    match = re.search(r"-?\d+\.?\d*", text)
    return float(match.group()) if match else float("nan")


def _split_sample_values(line: str) -> list[str]:
    """Split a GEO ``!Sample_*`` header line into one unquoted value per sample.

    The function splits on tabs, drops the leading key column and strips the double
    quotes that GEO puts around each value. Both parsers below call it, so they split
    and unquote values the same way.
    """
    return [value.strip('"') for value in line.rstrip("\n").split("\t")[1:]]


def parse_characteristics(path: str | PathLike[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse sample characteristics and the sample-to-array identifier map.

    Returns the characteristic values indexed by GEO sample accession together
    with an ID map containing sample titles and any Sentrix identifiers found in
    supplementary-file names.
    """
    gsms = titles = None
    supplementary_rows = []
    characteristic_rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("!Sample_geo_accession"):
                gsms = _split_sample_values(line)
            elif line.startswith("!Sample_title"):
                titles = _split_sample_values(line)
            elif line.startswith("!Sample_supplementary_file"):
                supplementary_rows.append(_split_sample_values(line))
            elif line.startswith("!Sample_characteristics_ch"):
                characteristic_rows.append(_split_sample_values(line))
            elif line.startswith("!series_matrix_table_begin"):
                break

    if gsms is None:
        raise ValueError(f"series matrix has no sample accessions: {path}")

    records = {gsm: {} for gsm in gsms}
    for row in characteristic_rows:
        if len(row) != len(gsms):
            raise ValueError(
                f"{path}: a !Sample_characteristics_ch row has {len(row)} value(s) "
                f"but there are {len(gsms)} sample accessions "
                f"(malformed or misaligned GEO series matrix)"
            )
        for gsm, cell in zip(gsms, row, strict=True):
            if ":" in cell:
                key, value = cell.split(":", 1)
                records[gsm][key.strip().lower()] = value.strip()
    characteristics = pd.DataFrame.from_dict(records, orient="index")
    characteristics.index.name = "gsm"

    sentrix = {}
    for index, gsm in enumerate(gsms):
        identifier = None
        for row in supplementary_rows:
            match = re.search(r"(\d{10,12}_R\d{2}C\d{2})", row[index])
            if match:
                identifier = match.group(1)
                break
        sentrix[gsm] = identifier
    id_map = pd.DataFrame(
        {
            "gsm": gsms,
            "title": titles if titles else [None] * len(gsms),
            "sentrix": [sentrix[gsm] for gsm in gsms],
        }
    ).set_index("gsm")
    return characteristics, id_map


def parse_series_matrix(
    path: str | PathLike[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Parse a gzip-compressed GEO series matrix into a metadata table and a data matrix.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame | None]: The per-sample metadata, with ``gsm``
        and ``title`` as the first columns, and the probe-by-sample data matrix, or None
        when the file has no data block.
    """
    meta_rows = {}  # characteristic column name to its per-sample values
    gsms = None
    titles = None
    data_lines = []
    in_table = False
    char_counter = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                data_lines.append(line)
                continue
            if line.startswith("!Sample_geo_accession"):
                gsms = _split_sample_values(line)
            elif line.startswith("!Sample_title"):
                titles = _split_sample_values(line)
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = _split_sample_values(line)

                # Name the column after the most common key among the row's "key: value" cells.
                keys = []
                for v in vals:
                    m = re.match(r"\s*([^:]+):\s*(.*)$", v)
                    keys.append(m.group(1).strip() if m else None)
                key = pd.Series([k for k in keys if k]).mode()
                key = key.iloc[0] if len(key) else "characteristic"

                # Suffix a repeated key with #2, #3 and so on.
                char_counter[key] = char_counter.get(key, 0) + 1
                colname = key if char_counter[key] == 1 else f"{key}#{char_counter[key]}"
                cleaned = []
                for v in vals:
                    m = re.match(r"\s*[^:]+:\s*(.*)$", v)
                    cleaned.append(m.group(1).strip() if m else v.strip())
                meta_rows[colname] = cleaned

    meta = pd.DataFrame(meta_rows)
    if gsms is not None:
        meta.insert(0, "gsm", gsms)  # ty: ignore[invalid-argument-type]
    if titles is not None:
        meta.insert(1, "title", titles)  # ty: ignore[invalid-argument-type]

    data = None
    if data_lines:
        buf = io.StringIO("\n".join(data_lines))
        data = pd.read_csv(buf, sep="\t")
        first = data.columns[0]
        data = data.rename(columns={first: "probe"}).set_index("probe")
        data.columns = [c.strip('"') for c in data.columns]
    return meta, data


if __name__ == "__main__":
    import sys

    m, d = parse_series_matrix(sys.argv[1])
    print("meta", m.shape, "cols:", list(m.columns))
    print("data", None if d is None else d.shape)
