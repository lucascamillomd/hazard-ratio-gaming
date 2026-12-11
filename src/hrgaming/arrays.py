"""Shared array normalization helpers."""

from __future__ import annotations

import io
from collections.abc import Collection
from numbers import Integral
from pathlib import Path

import numpy as np


def as_float_vector(
    values: object,
    name: str,
    *,
    dimension_error: str | None = None,
) -> np.ndarray:
    """Return a numeric input as a validated one-dimensional float array."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a numeric one-dimensional vector") from None
    if array.ndim != 1:
        raise ValueError(dimension_error or f"{name} must be one-dimensional")
    return array


def is_strict_integer(value: object) -> bool:
    """Return whether ``value`` is an integer that is not a Python or NumPy boolean."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral)


def read_parquet_rows(
    path: Path | io.BytesIO, key: str, keep: Collection[str], *, column_batch: int = 32
) -> tuple[list[str], list[str], np.ndarray]:
    """Read only the rows of a feature-by-sample Parquet table whose ``key`` is in ``keep``.

    The function reads the key column first, then reads the sample columns
    ``column_batch`` at a time and keeps only the wanted rows. Peak memory is
    therefore the result plus one column batch, whatever the file's row-group layout.

    Args:
        path: Parquet file whose first column is ``key``, then one column per sample.
        key: Feature identifier column, for example ``cpg`` or ``ensembl_gene_id``.
        keep: Feature identifiers to read; identifiers the file lacks are skipped.
        column_batch: Sample columns decoded per read.

    Returns:
        tuple: Kept feature identifiers in file order, sample column names, and
        a features-by-samples array in the file's value type.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path)
    names = table.schema_arrow.names
    if not names or names[0] != key:
        raise ValueError(f"Parquet table must start with a {key} column")
    keys = [str(value) for value in table.read(columns=[key]).column(key).to_pylist()]
    wanted = set(keep)
    rows = np.fromiter(
        (position for position, value in enumerate(keys) if value in wanted), dtype=np.int64
    )
    samples = names[1:]
    field_type = table.schema_arrow.field(samples[0]).type if samples else pa.float64()
    values = np.empty((len(rows), len(samples)), dtype=field_type.to_pandas_dtype(), order="F")
    for start in range(0, len(samples), column_batch):
        block = table.read(columns=samples[start : start + column_batch])
        for offset, name in enumerate(block.column_names):
            values[:, start + offset] = block.column(name).take(rows).to_numpy()
        del block
    return [keys[position] for position in rows], samples, values


__all__ = ["as_float_vector", "is_strict_integer", "read_parquet_rows"]
