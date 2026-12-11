"""GEO series-matrix parsing and phenotype value coercion."""

import gzip
import math

import numpy as np
import pandas as pd
import pytest

from hrgaming.geo_io import extract_first_numeric, parse_characteristics, parse_series_matrix


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("age at diagnosis: 61.5 years", 61.5),
        ("follow-up: -3 months", -3.0),
        (42, 42.0),
        (None, math.nan),
        ("", math.nan),
        ("NA", math.nan),
        ("n/a", math.nan),
        ("NaN", math.nan),
        ("unknown", math.nan),
    ],
)
def test_extract_first_numeric_reads_the_first_number_or_a_declared_missing_token(value, expected):
    """The first embedded number is the value; declared GEO missing tokens become NaN."""
    np.testing.assert_equal(extract_first_numeric(value), expected)


def _series_matrix(tmp_path, text: str):
    path = tmp_path / "series_matrix.txt.gz"
    with gzip.open(path, "wt") as matrix:
        matrix.write(text)
    return path


def test_parse_characteristics_preserves_metadata_and_sentrix_mapping(tmp_path):
    """Extract characteristic values, titles, and Sentrix IDs in one pass."""
    matrix_path = _series_matrix(
        tmp_path,
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
        '!Sample_title\t"First"\t"Second"\n'
        '!Sample_supplementary_file\t"x_123456789012_R01C01.idat"\t"none"\n'
        '!Sample_characteristics_ch1\t"age: 60"\t"age: 70"\n'
        '!Sample_characteristics_ch1\t"status: alive"\t"status: dead"\n'
        "!series_matrix_table_begin\n",
    )

    characteristics, id_map = parse_characteristics(matrix_path)

    assert characteristics.to_dict(orient="index") == {
        "GSM1": {"age": "60", "status": "alive"},
        "GSM2": {"age": "70", "status": "dead"},
    }
    assert id_map.loc["GSM1"].to_dict() == {
        "title": "First",
        "sentrix": "123456789012_R01C01",
    }
    assert pd.isna(id_map.loc["GSM2", "sentrix"])


def test_parse_characteristics_rejects_row_length_mismatch(tmp_path):
    """A characteristics row narrower than the sample list fails instead of misaligning."""
    matrix_path = _series_matrix(
        tmp_path,
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
        '!Sample_title\t"First"\t"Second"\n'
        '!Sample_characteristics_ch1\t"age: 60"\n'
        "!series_matrix_table_begin\n",
    )

    with pytest.raises(
        ValueError,
        match=r"has 1 value\(s\) but there are 2 sample accessions",
    ):
        parse_characteristics(matrix_path)


def test_parse_series_matrix_returns_probe_by_sample_data(tmp_path):
    """Read the GEO table block with normalized probe and sample labels."""
    matrix_path = _series_matrix(
        tmp_path,
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
        "!series_matrix_table_begin\n"
        '"ID_REF"\t"GSM1"\t"GSM2"\n'
        '"probe-1"\t1.5\t2.5\n'
        "!series_matrix_table_end\n",
    )

    metadata, data = parse_series_matrix(matrix_path)

    assert metadata["gsm"].tolist() == ["GSM1", "GSM2"]
    assert data is not None
    assert data.index.tolist() == ["probe-1"]
    assert data.columns.tolist() == ["GSM1", "GSM2"]
    assert data.loc["probe-1"].tolist() == [1.5, 2.5]
