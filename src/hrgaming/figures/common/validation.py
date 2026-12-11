"""Strict validation helpers shared by the figure source-data checks."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np
import pandas as pd


def exact_columns(frame: pd.DataFrame, expected: tuple[str, ...], *, role: str) -> None:
    """Require an exact ordered DataFrame schema."""
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != expected:
        raise ValueError(f"{role} columns must match the exact schema")


def string_columns(frame: pd.DataFrame, fields: tuple[str, ...], *, role: str) -> None:
    """Require selected categorical fields to contain only nonmissing strings."""
    if not isinstance(frame, pd.DataFrame) or any(
        field not in frame
        or frame.columns.tolist().count(field) != 1
        or frame[field].isna().any()
        or not frame[field].map(lambda value: isinstance(value, str)).all()
        for field in fields
    ):
        raise ValueError(f"{role} categorical fields must contain nonmissing strings")


def integer_series(series: pd.Series, name: str, *, positive: bool = False) -> pd.Series:
    """Normalize bounded integer-like real values while preserving the index."""
    bounds = np.iinfo(np.int64)
    minimum = 1 if positive else 0
    values: list[int] = []
    try:
        for value in series:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError
            if not isinstance(value, Integral):
                if not math.isfinite(value) or value != math.floor(value):
                    raise ValueError
            converted = int(value)
            if converted < minimum or converted > bounds.max:
                raise ValueError
            values.append(converted)
        return pd.Series(values, index=series.index, dtype=np.int64)
    except (OverflowError, TypeError, ValueError) as exc:
        qualifier = "positive " if positive else ""
        raise ValueError(f"{name} must contain {qualifier}integer values") from exc


def finite_real_series(
    series: pd.Series,
    name: str,
    *,
    missing: bool = False,
) -> pd.Series:
    """Normalize finite real values, optionally retaining missing sentinels."""
    values: list[float] = []
    try:
        for value in series:
            if missing and pd.isna(value):
                values.append(float("nan"))
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError
            converted = float(value)
            if not math.isfinite(converted):
                raise ValueError
            values.append(converted)
        return pd.Series(values, index=series.index, dtype=float)
    except (OverflowError, TypeError, ValueError) as exc:
        qualifier = "finite real values or missing values" if missing else "finite real values"
        raise ValueError(f"{name} must contain {qualifier}") from exc


__all__ = [
    "exact_columns",
    "finite_real_series",
    "integer_series",
    "string_columns",
]
