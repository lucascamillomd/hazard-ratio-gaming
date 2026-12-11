"""Tests for shared strict figure source-data validation primitives."""
# ruff: noqa: D103

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from hrgaming.figures.common.validation import (
    exact_columns,
    finite_real_series,
    integer_series,
    string_columns,
)


@pytest.mark.parametrize(
    "value",
    # The Fraction is 1 + 2**-53, which float conversion would round to the integer 1.
    [True, np.bool_(False), 1.5, Fraction(9007199254740993, 9007199254740992)],
    ids=("bool", "numpy-bool", "fractional-float", "fraction-rounded-by-float"),
)
def test_integer_series_rejects_booleans_and_fractional_values(value):
    with pytest.raises(ValueError, match="n must contain integer values"):
        integer_series(pd.Series([value]), "n")


def test_positive_integer_series_preserves_index_and_returns_int64():
    source = pd.Series([1.0, np.int64(2)], index=["first", "second"])

    result = integer_series(source, "n", positive=True)

    assert result.tolist() == [1, 2]
    assert result.index.equals(source.index)
    assert result.dtype == np.dtype("int64")


def test_integer_series_preserves_exact_fraction_integer_value():
    value = Fraction(9007199254740993, 1)

    result = integer_series(pd.Series([value]), "n")

    assert result.iloc[0] == 9007199254740993


def test_finite_real_series_accepts_explicit_missing_values():
    source = pd.Series([1, np.nan], index=[3, 7])

    result = finite_real_series(source, "estimate", missing=True)

    assert result.iloc[0] == 1.0
    assert np.isnan(result.iloc[1])
    assert result.index.equals(source.index)
    assert result.dtype == np.dtype(float)


def test_finite_real_series_rejects_infinity_when_nonmissing():
    with pytest.raises(ValueError, match="finite real values"):
        finite_real_series(pd.Series([np.inf]), "estimate")


def test_exact_columns_accepts_exact_order_and_rejects_reordering():
    frame = pd.DataFrame({"a": [1], "b": [2]})

    exact_columns(frame, ("a", "b"), role="source")

    with pytest.raises(ValueError, match="exact schema"):
        exact_columns(frame[["b", "a"]], ("a", "b"), role="source")


def test_string_columns_accepts_nonmissing_strings():
    string_columns(
        pd.DataFrame({"category": ["", "value"]}),
        ("category",),
        role="source",
    )


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"category": [None]}),
        pd.DataFrame({"category": [np.nan]}),
        pd.DataFrame({"category": [1]}),
        pd.DataFrame([["first", "second"]], columns=["category", "category"]),
    ],
    ids=("none", "nan", "integer", "duplicate-column-label"),
)
def test_string_columns_rejects_missing_non_string_and_duplicate_label_fields(frame):
    with pytest.raises(
        ValueError,
        match="source categorical fields must contain nonmissing strings",
    ):
        string_columns(frame, ("category",), role="source")
