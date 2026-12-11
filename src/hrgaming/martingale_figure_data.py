"""Build the aggregate martingale-residual tables for Extended Data Fig. 9.

The tables hold only binned and smoothed aggregates, never row-level data. This module
computes the bins and smooths of the in-repository frames from their analysis frames.
For the external frames it appends the provider's delivered aggregates
(:mod:`hrgaming.external_frames`) after checking them against their registry pins.
Those bins withhold each bin's extreme scores (``z_min`` and ``z_max`` are missing),
and the provider chose their bootstrap seeds.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    AnalysisFrame,
    declared_dataset_endpoints,
    declared_frame_keys,
    repository_frame_keys,
    repository_frame_modalities,
)
from hrgaming.configuration import EffectiveAnalysisConfig, MartingaleConfig, repository_pyaging
from hrgaming.core.diagnostics import MARTINGALE_BIN_COLUMNS, MARTINGALE_SMOOTH_COLUMNS
from hrgaming.core.diagnostics import martingale_source as _production_martingale_source
from hrgaming.external_frames import external_rows
from hrgaming.figures.extended_data_figure_9.source_builder import _build_frame_aggregates
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import FIGURE_INTERMEDIATES
from hrgaming.source_data_contracts import require_source_data_producer
from hrgaming.stage_provenance import StageBoundary

EXTERNAL_BOOTSTRAP_BOUNDARY = StageBoundary(
    kind="external",
    description=(
        "Pointwise percentile bootstrap bands: in-repository frame k (0-based, in "
        "in-repository publication order) resamples with seed martingale.base_seed + k; the "
        "external frames' bins and smooths, including their bootstrap and its seeds, are the "
        "provider's delivered aggregates and are not recomputed here."
    ),
    limits_reproduction=True,
)
"""Provenance of the martingale bootstrap.

In-repository frames resample with seeds derived from ``martingale.base_seed``. External
frames carry the provider's delivered bootstrap, which this stage does not recompute.
"""
BIN_FILENAME = "extended_data_figure_9_martingale_bins.csv"
SMOOTH_FILENAME = "extended_data_figure_9_martingale_smooths.csv"
PROVENANCE_FILENAME = "extended_data_figure_9_martingale_effective_config.json"
_FRAME_METADATA_COLUMNS = ["dataset", "modality", "clock", "endpoint", "orientation"]
_BIN_SOURCE_COLUMNS = [*_FRAME_METADATA_COLUMNS, *MARTINGALE_BIN_COLUMNS]
_SMOOTH_SOURCE_COLUMNS = [*_FRAME_METADATA_COLUMNS, *MARTINGALE_SMOOTH_COLUMNS]
_PRIVACY_BLACKLIST = {
    "row_id",
    "sample",
    "sample_id",
    "participant_id",
    "gsm",
    "id",
    "age",
    "time",
    "event",
    "z",
    "resid",
    "score",
}


def _validate_frame_scope(frames: Iterable[AnalysisFrame]) -> list[AnalysisFrame]:
    """Return the exact unique in-repository frames in canonical order."""
    frame_list = list(frames)
    keys = [(frame.dataset, frame.clock) for frame in frame_list]
    counts = Counter(keys)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    expected_keys = repository_frame_keys()
    expected = set(expected_keys)
    actual = set(keys)
    missing = sorted(expected.difference(actual))
    extra = sorted(actual.difference(expected))
    if len(frame_list) != len(expected_keys) or duplicates or missing or extra:
        raise RuntimeError(
            "martingale frame scope must match the exact declared keys: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}, "
            f"count={len(frame_list)}"
        )
    by_key = {key: frame for key, frame in zip(keys, frame_list, strict=True)}
    ordered = [by_key[key] for key in expected_keys]
    modalities = repository_frame_modalities()
    endpoints = declared_dataset_endpoints()
    if any(frame.modality != modalities[(frame.dataset, frame.clock)] for frame in ordered):
        raise RuntimeError("martingale frame modality must match its declaration")
    if any(frame.endpoint != endpoints[frame.dataset] for frame in ordered):
        raise RuntimeError("martingale frame endpoint must match its declaration")
    return ordered


def _frame_seed(base_seed: int, frame_index: int) -> int:
    """Derive a stable seed from the base seed and canonical frame position."""
    if isinstance(base_seed, (bool, np.bool_)) or not isinstance(base_seed, Integral):
        raise TypeError("base_seed must be an integer")
    base_seed = int(base_seed)
    if base_seed < 0:
        raise ValueError("base_seed must be nonnegative")
    return base_seed + frame_index


def _validated_control(value: int, name: str, minimum: int) -> int:
    """Return ``value`` as an int after checking it is a non-boolean integer >= ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _with_frame_metadata(table: pd.DataFrame, frame: AnalysisFrame) -> pd.DataFrame:
    """Prepend nonidentifying canonical frame metadata to an aggregate table."""
    result = table.copy(deep=True)
    metadata = {
        "dataset": frame.dataset,
        "modality": frame.modality,
        "clock": frame.clock,
        "endpoint": frame.endpoint,
        "orientation": frame.orientation,
    }
    for column in reversed(_FRAME_METADATA_COLUMNS):
        result.insert(0, column, metadata[column])
    return result


def _audit_privacy(*tables: pd.DataFrame) -> None:
    """Reject output tables with a column named like a row-level or identifying field."""
    for table in tables:
        prohibited = _PRIVACY_BLACKLIST.intersection(map(str.lower, table.columns))
        if prohibited:
            raise RuntimeError(
                f"martingale source contains prohibited columns: {sorted(prohibited)}"
            )


def external_martingale_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the external frames' delivered bins and smooths, relabelled and checked.

    Raises:
        ValueError: If a delivery lacks either table, a pin, schema, frame or count check
            fails, or a frame's orientation differs from its clock's declaration.
    """
    tables = []
    for role, columns in (
        ("martingale_bins", _BIN_SOURCE_COLUMNS),
        ("martingale_smooths", _SMOOTH_SOURCE_COLUMNS),
    ):
        table = external_rows(role, columns=tuple(columns), endpoint_column="endpoint")
        if table is None:
            raise ValueError(f"every external delivery must deliver its {role} table")
        clocks = repository_pyaging().clocks
        if (
            not table["orientation"]
            .eq([clocks[clock].orientation for clock in table["clock"]])
            .all()
        ):
            raise ValueError(f"external {role} orientation differs from the clock declaration")
        tables.append(table)
    bins, smooths = tables
    return bins, smooths


def build_martingale_source_tables(
    frames: Iterable[AnalysisFrame],
    *,
    config: MartingaleConfig,
    max_workers: int = 1,
    source=None,
    executor_factory=ProcessPoolExecutor,
    include_external: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build both aggregate source tables for the publication frame scope.

    Args:
        frames: Exact canonical in-repository analysis frames across all modalities.
        config: Immutable martingale scientific configuration.
        max_workers: Number of worker processes, each handling whole frames; 1 runs
            sequentially.
        source: Injectable scientific diagnostic callable for focused tests.
        executor_factory: Process executor; injectable to test parallel failures.
        include_external: Append the external frames' delivered aggregates; focused
            tests of the in-repository computation pass ``False``.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Aggregate bin and smooth source tables, the
        in-repository frames (seed ``base_seed`` plus the frame's in-repository index)
        followed by the external frames.
    """
    base_seed = config.base_seed
    n_boot = _validated_control(config.n_boot, "n_boot", 20)
    n_bins = _validated_control(config.n_bins, "n_bins", 2)
    x_grid_size = _validated_control(config.x_grid_size, "x_grid_size", 2)
    max_workers = _validated_control(max_workers, "max_workers", 1)
    canonical_frames = _validate_frame_scope(frames)
    payloads = [
        (
            frame_index,
            frame,
            _frame_seed(base_seed, frame_index),
            n_boot,
            n_bins,
            x_grid_size,
            config,
        )
        for frame_index, frame in enumerate(canonical_frames)
    ]
    selected_source = _production_martingale_source if source is None else source
    worker = _build_frame_aggregates
    if selected_source is not _production_martingale_source:
        worker = partial(_build_frame_aggregates, source=selected_source)
    if max_workers == 1:
        worker_results = list(map(worker, payloads))
    else:
        with executor_factory(max_workers=max_workers) as executor:
            worker_results = list(executor.map(worker, payloads))

    bin_tables = []
    smooth_tables = []
    for expected_index, (frame_index, seed, bins, smooth) in enumerate(worker_results):
        if frame_index != expected_index or seed != _frame_seed(base_seed, expected_index):
            raise RuntimeError("martingale worker result order or seed is invalid")
        frame = canonical_frames[expected_index]
        bin_tables.append(_with_frame_metadata(bins, frame))
        smooth_tables.append(_with_frame_metadata(smooth, frame))

    if include_external:
        external_bins, external_smooths = external_martingale_tables()
        bin_tables.append(external_bins)
        smooth_tables.append(external_smooths)
    all_bins = pd.concat(bin_tables, ignore_index=True)
    all_smooths = pd.concat(smooth_tables, ignore_index=True)
    _audit_privacy(all_bins, all_smooths)
    return all_bins, all_smooths


def _validate_effective_config_payload(
    payload: bytes,
    *,
    analysis: EffectiveAnalysisConfig,
    csv_payloads: dict[str, bytes],
) -> None:
    """Reopen and bind one staged effective-config sidecar to both staged CSVs.

    Args:
        payload: Staged UTF-8 JSON sidecar bytes.
        analysis: Effective analysis configuration that produced the sidecar.
        csv_payloads: Exact filename-keyed staged martingale CSV bytes.

    Raises:
        ValueError: If the JSON cannot be reopened or differs from the independently
            regenerated effective-configuration and output-digest contract.
    """
    expected_names = {BIN_FILENAME, SMOOTH_FILENAME}
    if set(csv_payloads) != expected_names:
        raise ValueError("martingale sidecar requires the exact two CSV roles")
    try:
        observed = json.loads(payload.decode("utf-8"))
        expected = json.loads(_effective_config_bytes(analysis, csv_payloads).decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("martingale effective-config sidecar is not valid UTF-8 JSON") from error
    if observed != expected:
        raise ValueError("martingale effective-config sidecar is detached from staged CSV bytes")


def _effective_config_bytes(
    analysis: EffectiveAnalysisConfig, csv_payloads: dict[str, bytes]
) -> bytes:
    """Return the sidecar JSON that ties the two CSVs to the settings this producer reads."""
    values = json.loads(analysis.canonical_json())
    consumed = {name: values[name] for name in ("tcga_skcm", "martingale", "figure_data", "run")}
    canonical = json.dumps(consumed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    document = {
        "schema_version": 2,
        "effective_values": consumed,
        "effective_sha256": sha256(canonical.encode()).hexdigest(),
        "overrides": [],
        "outputs": {
            name: sha256(payload).hexdigest() for name, payload in sorted(csv_payloads.items())
        },
    }
    return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def serialize_martingale_source_tables(
    bins: pd.DataFrame,
    smooths: pd.DataFrame,
    *,
    analysis: EffectiveAnalysisConfig,
    source_data_dir: Path = FIGURE_INTERMEDIATES,
) -> dict[Path, bytes]:
    """Serialize the two aggregate roles and their config sidecar in canonical order.

    Args:
        bins: Frame-level equal-frequency bin summaries.
        smooths: Frame-level fixed-grid LOWESS summaries.
        analysis: Immutable materialized scientific configuration.
        source_data_dir: Destination directory, injectable for isolated tests.

    Returns:
        dict[pathlib.Path, bytes]: Unpublished payloads keyed by destination path.
    """
    _audit_privacy(bins, smooths)
    if list(bins.columns) != _BIN_SOURCE_COLUMNS:
        raise RuntimeError("martingale bin source schema does not match the exact contract")
    if list(smooths.columns) != _SMOOTH_SOURCE_COLUMNS:
        raise RuntimeError("martingale smooth source schema does not match the exact contract")
    destination = Path(source_data_dir)
    if analysis.overrides and destination.resolve() == Path(FIGURE_INTERMEDIATES).resolve():
        raise ValueError("refusing to publish overridden martingale data as canonical")
    destination.mkdir(parents=True, exist_ok=True)
    rank = {key: index for index, key in enumerate(declared_frame_keys())}
    tables = {
        BIN_FILENAME: (bins, ["bin_index"]),
        SMOOTH_FILENAME: (smooths, ["x_grid"]),
    }
    payloads: dict[str, bytes] = {}
    for filename, (table, within_frame_keys) in tables.items():
        try:
            frame_rank = [
                rank[(dataset, clock)]
                for dataset, clock in table[["dataset", "clock"]].itertuples(index=False, name=None)
            ]
        except KeyError as exc:
            raise RuntimeError("martingale writer received an undeclared frame") from exc
        ordered = (
            table.assign(_frame_rank=frame_rank)
            .sort_values(
                ["_frame_rank", *within_frame_keys],
                kind="mergesort",
                na_position="last",
            )
            .drop(columns="_frame_rank")
            .reset_index(drop=True)
        )
        payloads[filename] = dataframe_csv_bytes(
            ordered,
            index=False,
            expected_columns=tuple(table.columns),
            unique_keys=("dataset", "clock", *within_frame_keys),
        )
    payloads[PROVENANCE_FILENAME] = _effective_config_bytes(analysis, payloads)
    for filename in payloads:
        require_source_data_producer(filename, "06.calculate_martingale_source_data")
    _validate_effective_config_payload(
        payloads[PROVENANCE_FILENAME],
        analysis=analysis,
        csv_payloads={name: payloads[name] for name in (BIN_FILENAME, SMOOTH_FILENAME)},
    )
    return {destination / filename: payload for filename, payload in payloads.items()}


def write_martingale_source_tables(
    bins: pd.DataFrame,
    smooths: pd.DataFrame,
    *,
    analysis: EffectiveAnalysisConfig,
    source_data_dir: Path = FIGURE_INTERMEDIATES,
) -> dict[str, Path]:
    """Publish the validated martingale source-data byte group."""
    payloads = serialize_martingale_source_tables(
        bins,
        smooths,
        analysis=analysis,
        source_data_dir=source_data_dir,
    )
    published = publish_bytes(payloads)
    return dict(zip((path.name for path in payloads), published, strict=True))
