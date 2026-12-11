"""Transactional publication contracts for Python pipeline outputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

import hrgaming.analysis.gaming as gaming_analysis
import hrgaming.figure_source_data as figure_source_data
import hrgaming.io as helper_io
from hrgaming.configuration import load_analysis
from hrgaming.producers import derived as derived_producer


def test_csv_bytes_reopens_and_preserves_the_pandas_serialization() -> None:
    """The helper must validate a reopened CSV without changing its exact bytes."""
    frame = pd.DataFrame({"value": [2.0, 1.0]}, index=pd.Index(["b", "a"], name="sample_id"))

    payload = helper_io.dataframe_csv_bytes(
        frame,
        index=True,
        expected_columns=("sample_id", "value"),
        unique_keys=("sample_id",),
    )

    assert payload == frame.to_csv().encode("utf-8")


def test_csv_bytes_rejects_staged_schema_or_key_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reopened staged CSV with contract drift must fail before publication."""
    frame = pd.DataFrame({"sample_id": ["a", "b"], "value": [1.0, 2.0]})
    real_read_csv = helper_io.pd.read_csv

    def drifted_read_csv(*args, **kwargs):
        reopened = real_read_csv(*args, **kwargs)
        reopened.columns = ["wrong", "value"]
        return reopened

    monkeypatch.setattr(helper_io.pd, "read_csv", drifted_read_csv)
    with pytest.raises(ValueError, match="serialized CSV columns"):
        helper_io.dataframe_csv_bytes(
            frame,
            index=False,
            expected_columns=("sample_id", "value"),
            unique_keys=("sample_id",),
        )


def test_publish_bytes_rolls_back_partial_multi_file_promotion(tmp_path: Path, monkeypatch) -> None:
    """A failed later promotion restores the exact previous bytes of the whole group."""
    finals = [tmp_path / f"table-{index}.csv" for index in range(3)]
    previous = {path: f"old-{index}\n".encode() for index, path in enumerate(finals)}
    for path, payload in previous.items():
        path.write_bytes(payload)
    real_replace = helper_io._replace_bound
    promotions = 0

    def fail_second_promotion(source, destination, bindings):
        nonlocal promotions
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.suffix == ".tmp" and destination_path in finals:
            promotions += 1
            if promotions == 2:
                raise OSError("injected promotion failure")
        return real_replace(source, destination, bindings)

    monkeypatch.setattr(helper_io, "_replace_bound", fail_second_promotion)
    with pytest.raises(OSError, match="injected promotion failure"):
        helper_io.publish_bytes(
            {path: f"new-{index}\n".encode() for index, path in enumerate(finals)}
        )

    assert {path: path.read_bytes() for path in finals} == previous


def test_primary_analysis_validation_failure_preserves_prior_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial primary grid must fail before publication and keep the prior bytes."""
    runner = gaming_analysis
    destination = tmp_path / "all_gaming_results.csv"
    destination.write_bytes(b"prior-primary\n")
    partial = pd.DataFrame(
        [{"dataset": "partial", "modality": "dnam", "clock": "clock", "method": "method"}]
    )
    monkeypatch.setattr(
        runner,
        "publish_bytes",
        lambda _payloads: pytest.fail("validation failure reached publication"),
    )

    with pytest.raises(RuntimeError, match="exact declared"):
        runner.write_gaming_results(partial, pyaging=load_analysis().pyaging, tables_dir=tmp_path)

    assert destination.read_bytes() == b"prior-primary\n"


@dataclass(frozen=True)
class GroupWriter:
    """One multi-table producer whose roles must publish as a single exact group."""

    module: object
    filenames: tuple[str, ...]
    columns: Callable[[str], Iterable[str]]
    keys: Callable[[str], Iterable[str]]
    write: Callable[[dict[str, pd.DataFrame], Path], dict[str, Path]]

    def tables(self, columns: Callable[[str], Iterable[str]]) -> dict[str, pd.DataFrame]:
        """Return one zero-valued row per role holding the columns ``columns`` names."""
        return {
            filename: pd.DataFrame([{column: 0 for column in columns(filename)}])
            for filename in self.filenames
        }


_GROUP_WRITERS = [
    pytest.param(
        GroupWriter(
            derived_producer,
            tuple(derived_producer._DERIVED_TABLE_COLUMNS),
            derived_producer._DERIVED_TABLE_COLUMNS.__getitem__,
            derived_producer._DERIVED_TABLE_KEYS.__getitem__,
            lambda tables, root: derived_producer.write_derived_tables(tables, tables_dir=root),
        ),
        id="four-derived-tables",
    ),
    pytest.param(
        GroupWriter(
            figure_source_data,
            tuple(figure_source_data.SOURCE_FILENAMES),
            figure_source_data._SOURCE_COLUMNS.__getitem__,
            figure_source_data._CURRENT_UNIQUE_CONTRACTS.__getitem__,
            lambda tables, root: figure_source_data.write_source_tables(
                tables, analysis=load_analysis(), source_data_dir=root
            ),
        ),
        id="ten-figure-sources",
    ),
]


@pytest.mark.parametrize("writer", _GROUP_WRITERS)
def test_group_writer_publishes_every_role_in_one_exact_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: GroupWriter
) -> None:
    """Every exact role destination reaches the shared group owner once, in role order."""
    tables = writer.tables(writer.columns)
    captured = []
    monkeypatch.setattr(
        writer.module,
        "publish_bytes",
        lambda payloads: captured.append(payloads) or tuple(payloads),
    )

    published = writer.write(tables, tmp_path)

    expected = [tmp_path / filename for filename in writer.filenames]
    assert len(captured) == 1
    assert list(captured[0]) == expected
    assert published == dict(zip(writer.filenames, expected, strict=True))
