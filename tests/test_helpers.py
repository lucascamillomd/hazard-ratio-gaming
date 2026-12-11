"""Focused contracts for shared array and durable I/O helpers."""

from pathlib import Path

import numpy as np
import pytest

import hrgaming.io as helper_io
from hrgaming.arrays import as_float_vector
from hrgaming.io import publish_bytes, stage_bytes


def test_as_float_vector_returns_one_dimensional_float_array() -> None:
    """Normalize numeric vector-like input without changing its values."""
    result = as_float_vector([1, 2.5, 3], "score")

    assert result.dtype == np.dtype(float)
    assert result.ndim == 1
    np.testing.assert_array_equal(result, [1.0, 2.5, 3.0])


@pytest.mark.parametrize(
    ("values", "name", "kwargs", "message"),
    [
        (["not numeric"], "score", {}, r"^score must be a numeric one-dimensional vector$"),
        ([object()], "score", {}, r"^score must be a numeric one-dimensional vector$"),
        ([10**1000], "score", {}, r"^score must be a numeric one-dimensional vector$"),
        (1.0, "age", {}, r"^age must be one-dimensional$"),
        ([[1.0, 2.0]], "age", {}, r"^age must be one-dimensional$"),
        (
            [[1.0, 2.0]],
            "score",
            {"dimension_error": "score must be a one-dimensional vector"},
            r"^score must be a one-dimensional vector$",
        ),
    ],
    ids=[
        "text",
        "object",
        "integer-overflow",
        "scalar",
        "matrix",
        "matrix-with-caller-dimension-error",
    ],
)
def test_as_float_vector_rejects_non_numeric_and_non_vector_input(
    values, name, kwargs, message
) -> None:
    """Report conversion and dimensionality failures through stable public errors."""
    with pytest.raises(ValueError, match=message):
        as_float_vector(values, name, **kwargs)


def test_stage_bytes_writes_complete_payload_beside_destination(tmp_path: Path) -> None:
    """Return a durable adjacent temporary file without touching the final path."""
    destination = tmp_path / "tables" / "result.csv"
    destination.parent.mkdir()

    staged = stage_bytes(destination, b"column\nvalue\n")
    try:
        assert staged.parent == destination.parent
        assert staged != destination
        assert staged.read_bytes() == b"column\nvalue\n"
        assert not destination.exists()
    finally:
        staged.unlink(missing_ok=True)


# publish_bytes publishes a group of files all or nothing.


def test_publish_bytes_publishes_every_destination_atomically(tmp_path: Path) -> None:
    """A successful group publication writes all payloads and leaves no debris."""
    first = tmp_path / "one.csv"
    second = tmp_path / "two.csv"

    published = publish_bytes({first: b"a\n", second: b"b\n"})

    assert published == (first, second)
    assert first.read_bytes() == b"a\n"
    assert second.read_bytes() == b"b\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one.csv", "two.csv"]


def test_publish_bytes_overwrites_prior_bytes_and_deletes_its_backups(tmp_path: Path) -> None:
    """Re-publishing replaces the prior content without keeping recovery files."""
    destination = tmp_path / "one.csv"
    destination.write_bytes(b"old\n")

    publish_bytes({destination: b"new\n"})

    assert destination.read_bytes() == b"new\n"
    assert list(tmp_path.iterdir()) == [destination]


def _old_pair(directory: Path) -> tuple[Path, Path]:
    """Write a previously published two-file group and return its destinations."""
    first = directory / "one.csv"
    second = directory / "two.csv"
    first.write_bytes(b"old-one\n")
    second.write_bytes(b"old-two\n")
    return first, second


def test_publish_bytes_restores_exact_prior_bytes_when_a_later_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial failure must not leave an apparently complete mixed-version output."""
    first, second = _old_pair(tmp_path)
    real_replace = helper_io._replace_bound

    def failing_replace(source, destination, bindings):
        """Fail on the final promotion, after the first has already been replaced."""
        if destination == second and source.suffix == ".tmp":
            raise OSError("injected promotion failure")
        return real_replace(source, destination, bindings)

    monkeypatch.setattr(helper_io, "_replace_bound", failing_replace)
    with pytest.raises(OSError, match="injected promotion failure"):
        publish_bytes({first: b"new-one\n", second: b"new-two\n"})

    assert first.read_bytes() == b"old-one\n"
    assert second.read_bytes() == b"old-two\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one.csv", "two.csv"]
