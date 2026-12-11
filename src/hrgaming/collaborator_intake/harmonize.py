"""Strict readers for collaborator survival metadata and feature tables."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import pandas as pd

from hrgaming.collaborator_intake.manifest import (
    DNAmFeatureSpec,
    IntakeManifest,
    PhenotypicFeatureSpec,
    TranscriptomicFeatureSpec,
    validate_source_id_column,
)

_FeatureSpecT = TypeVar(
    "_FeatureSpecT", DNAmFeatureSpec, TranscriptomicFeatureSpec, PhenotypicFeatureSpec
)
# These tokens mark missing values only in declared numeric columns. Identifier
# columns ignore them, so a literal "NA" in an ID column stays a valid ID.
_NUMERIC_MISSING_TOKENS = frozenset({"", "na", "n/a", "nan"})


def _read_delimited(path: Path) -> pd.DataFrame:
    """Read a CSV or TSV file as strings after rejecting duplicate or empty header fields."""
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".tsv"}:
        raise ValueError(f"expected a CSV or TSV input, got {path.name!r}")
    delimiter = "," if suffix == ".csv" else "\t"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle, delimiter=delimiter), None)
    if not header:
        raise ValueError(f"input table {path.name!r} has no header")
    if any(not column.strip() for column in header):
        raise ValueError(f"input table {path.name!r} has an empty column identifier")
    if len(set(header)) != len(header):
        raise ValueError(f"input table {path.name!r} has duplicate column identifiers")
    return pd.read_csv(
        path,
        sep=delimiter,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )


def _validate_identifiers(values: pd.Series | pd.Index, *, context: str) -> None:
    series = pd.Series(values, dtype="object")
    if series.isna().any():
        raise ValueError(f"{context} identifiers contain missing values")
    if series.map(lambda value: not isinstance(value, str)).any():
        raise ValueError(f"{context} identifiers must be strings")
    if series.map(lambda value: not value.strip()).any():
        raise ValueError(f"{context} identifiers contain missing or blank values")
    if series.duplicated().any():
        raise ValueError(f"{context} identifiers must be unique")
    try:
        for value in series:
            hash(value)
    except TypeError as error:
        raise ValueError(f"{context} identifiers must be scalar values") from error


def _numeric_columns(frame: pd.DataFrame, columns: Iterable[str], *, context: str) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        values = result[column].mask(
            result[column].map(
                lambda value: (
                    isinstance(value, str) and value.strip().casefold() in _NUMERIC_MISSING_TOKENS
                )
            )
        )
        try:
            result[column] = pd.to_numeric(values, errors="raise").astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context} column {column!r} must be numeric") from error
        observed = result[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            raise ValueError(f"{context} column {column!r} must contain finite observed values")
    return result


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], *, context: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{context} is missing required column(s): {missing}")


def _require_feature_spec(
    manifest: IntakeManifest, expected_type: type[_FeatureSpecT], orientation: str
) -> _FeatureSpecT:
    spec = manifest.feature_spec
    if not isinstance(spec, expected_type):
        raise ValueError(f"{manifest.modality} input requires an explicit {expected_type.__name__}")
    if spec.orientation != orientation:
        raise ValueError(
            f"{manifest.modality} feature orientation must be {orientation!r}, "
            f"got {spec.orientation!r}"
        )
    return spec


def read_metadata(manifest: IntakeManifest) -> pd.DataFrame:
    """Read survival metadata into the canonical local schema.

    Rows with a missing endpoint time or event stay in the frame, and
    ``attrs["endpoint_attrition"]`` counts them per endpoint. The reader
    imputes nothing and keeps the input row order.
    """
    validate_source_id_column(manifest.source_id_column, manifest.endpoints)
    frame = _read_delimited(manifest.metadata)
    endpoint_columns = [
        column
        for endpoint in manifest.endpoints
        for column in (f"{endpoint}_time", f"{endpoint}_event")
    ]
    _require_columns(
        frame,
        [manifest.source_id_column, "age", *endpoint_columns],
        context="metadata",
    )
    if manifest.primary_endpoint not in manifest.endpoints:
        raise ValueError("metadata primary endpoint must be declared in manifest endpoints")
    if any(
        endpoint.unit not in {"days", "months", "years"} for endpoint in manifest.endpoints.values()
    ):
        raise ValueError("metadata endpoint units must be days, months, or years")

    _validate_identifiers(frame[manifest.source_id_column], context="metadata")
    result = frame[[manifest.source_id_column, "age", *endpoint_columns]].rename(
        columns={manifest.source_id_column: "source_id"}
    )
    result = _numeric_columns(result, ["age", *endpoint_columns], context="metadata")
    endpoint_attrition: dict[str, dict[str, int]] = {}
    for endpoint in manifest.endpoints:
        time_column = f"{endpoint}_time"
        event_column = f"{endpoint}_event"
        times = result[time_column]
        events = result[event_column]
        if not events.dropna().isin([0.0, 1.0]).all():
            raise ValueError(f"metadata endpoint {endpoint!r} event values must be 0 or 1")
        analyzed = times.notna() & events.notna()
        if (times[analyzed] <= 0).any():
            raise ValueError(f"metadata endpoint {endpoint!r} analyzed time must be positive")
        endpoint_attrition[endpoint] = {
            "n_total": len(result),
            "n_analyzed": int(analyzed.sum()),
            "n_missing_time": int(times.isna().sum()),
            "n_missing_event": int(events.isna().sum()),
            "n_partial": int((times.isna() ^ events.isna()).sum()),
        }
    result.attrs["endpoint_attrition"] = endpoint_attrition
    return result


def _read_arrow_or_parquet(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".arrow", ".feather"}:
        return pd.read_feather(path)
    raise ValueError("DNAm features must be an Arrow or Parquet table")


def read_dnam_features(manifest: IntakeManifest) -> pd.DataFrame:
    """Read a sample-by-CpG beta matrix declared in the manifest feature spec."""
    spec = _require_feature_spec(manifest, DNAmFeatureSpec, "sample_by_cpg")
    frame = _read_arrow_or_parquet(manifest.features)
    if not frame.columns.is_unique:
        raise ValueError("DNAm feature column identifiers must be unique")
    _require_columns(frame, [manifest.source_id_column], context="DNAm features")
    _validate_identifiers(frame[manifest.source_id_column], context="DNAm features")
    cpg_columns = [column for column in frame.columns if column != manifest.source_id_column]
    if not cpg_columns:
        raise ValueError("DNAm features must contain at least one CpG beta column")
    if any(not isinstance(column, str) or not column.strip() for column in cpg_columns):
        raise ValueError("DNAm CpG identifiers must be nonempty strings")
    result = frame[[manifest.source_id_column, *cpg_columns]].rename(
        columns={manifest.source_id_column: "source_id"}
    )
    result = _numeric_columns(result, cpg_columns, context="DNAm beta")
    observed = result[cpg_columns].to_numpy(dtype=float)
    outside_range = ((observed < 0) | (observed > 1)) & ~np.isnan(observed)
    if outside_range.any():
        raise ValueError("DNAm beta values must be between 0 and 1")
    result.attrs.update({"orientation": spec.orientation, "platform": spec.platform})
    return result


def read_transcriptomic_features(manifest: IntakeManifest) -> pd.DataFrame:
    """Read a feature-by-sample expression matrix declared in the manifest feature spec."""
    spec = _require_feature_spec(manifest, TranscriptomicFeatureSpec, "feature_by_sample")
    frame = _read_delimited(manifest.features)
    _require_columns(frame, [spec.feature_id_column], context="transcriptomic features")
    _validate_identifiers(frame[spec.feature_id_column], context="transcriptomic feature")
    sample_columns = [column for column in frame.columns if column != spec.feature_id_column]
    if not sample_columns:
        raise ValueError("transcriptomic features must contain at least one sample column")
    _validate_identifiers(pd.Index(sample_columns), context="transcriptomic sample")
    result = _numeric_columns(
        frame[[spec.feature_id_column, *sample_columns]],
        sample_columns,
        context="transcriptomic feature",
    )
    result.attrs.update(
        {
            "orientation": spec.orientation,
            "feature_id_type": spec.feature_id_type,
            "platform": spec.platform,
            "scale": spec.scale,
            "normalization": spec.normalization,
            "preprocessing": spec.preprocessing,
            "duplicate_feature_aggregation": spec.duplicate_feature_aggregation,
        }
    )
    return result


def read_phenotypic_features(manifest: IntakeManifest) -> pd.DataFrame:
    """Read a sample-by-biomarker table declared in the manifest feature spec."""
    spec = _require_feature_spec(manifest, PhenotypicFeatureSpec, "sample_by_biomarker")
    frame = _read_delimited(manifest.features)
    _require_columns(frame, [manifest.source_id_column], context="phenotypic features")
    _validate_identifiers(frame[manifest.source_id_column], context="phenotypic features")
    biomarkers = [column for column in frame.columns if column != manifest.source_id_column]
    if not biomarkers:
        raise ValueError("phenotypic features must contain at least one biomarker")
    unit_names = set(spec.biomarker_units)
    biomarker_names = set(biomarkers)
    if unit_names != biomarker_names:
        missing = sorted(biomarker_names - unit_names)
        extra = sorted(unit_names - biomarker_names)
        raise ValueError(
            f"phenotypic biomarker units must exactly match feature columns; "
            f"missing units={missing}, extra units={extra}"
        )
    result = frame[[manifest.source_id_column, *biomarkers]].rename(
        columns={manifest.source_id_column: "source_id"}
    )
    result = _numeric_columns(result, biomarkers, context="phenotypic biomarker")
    result.attrs.update(
        {
            "orientation": spec.orientation,
            "biomarker_units": dict(spec.biomarker_units),
            "assay": spec.assay,
            "fasting": spec.fasting,
        }
    )
    return result


def read_features(manifest: IntakeManifest) -> pd.DataFrame:
    """Call the feature reader that matches the manifest modality."""
    if manifest.modality == "dnam":
        return read_dnam_features(manifest)
    if manifest.modality == "transcriptomic":
        return read_transcriptomic_features(manifest)
    if manifest.modality == "phenotypic":
        return read_phenotypic_features(manifest)
    raise ValueError(f"unsupported collaborator modality {manifest.modality!r}")


def _id_values(
    value: pd.DataFrame | pd.Series | pd.Index, *, default_column: str, context: str
) -> pd.Series:
    if isinstance(value, pd.DataFrame):
        if default_column not in value:
            raise ValueError(f"{context} is missing identifier column {default_column!r}")
        return cast("pd.Series", value[default_column])
    return pd.Series(value, dtype="object")


def require_one_to_one_ids(
    metadata: pd.DataFrame | pd.Series | pd.Index,
    features: pd.DataFrame | pd.Series | pd.Index,
    *,
    metadata_id_column: str = "source_id",
    feature_id_column: str = "source_id",
) -> pd.Index:
    """Check that metadata and feature IDs match one to one and return them in metadata order."""
    metadata_ids = _id_values(metadata, default_column=metadata_id_column, context="metadata")
    feature_ids = _id_values(features, default_column=feature_id_column, context="features")
    _validate_identifiers(metadata_ids, context="metadata")
    _validate_identifiers(feature_ids, context="features")
    metadata_set = set(metadata_ids.tolist())
    feature_set = set(feature_ids.tolist())
    if metadata_set != feature_set:
        missing_from_features = sorted(str(value) for value in metadata_set - feature_set)
        missing_from_metadata = sorted(str(value) for value in feature_set - metadata_set)
        raise ValueError(
            "identifier mismatch between metadata and features; "
            f"missing from features={missing_from_features}, "
            f"missing from metadata={missing_from_metadata}"
        )
    return pd.Index(metadata_ids.tolist(), name=metadata_ids.name)
