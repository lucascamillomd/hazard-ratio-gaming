"""Immutable dataset contracts and table validation that never modifies the table."""

from __future__ import annotations

import json
import math
import operator as comparison
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from importlib import resources
from numbers import Integral, Real
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, cast
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import yaml
from jsonschema import Draft202012Validator

from hrgaming.paths import registered_processed_path

_CHECKOUT_REGISTRY_META_SCHEMA = (
    Path(__file__).parents[2] / "config" / "schemas" / "dataset_contract.schema.json"
)
_PACKAGED_REGISTRY_META_SCHEMA = ("schemas", "dataset_contract.schema.json")
_CONTRACT_FIELDS = frozenset(
    {
        "id",
        "title",
        "source",
        "received_form",
        "acquisition",
        "release_identity",
        "downloads",
        "pinned_downloads",
        "expected_files",
        "access",
        "row_grains",
        "schema",
        "upstream_source",
        "downstream_stages",
        "modalities",
        "endpoint",
        "dependence",
    }
)
_CONTRACT_REQUIRED = _CONTRACT_FIELDS - {"downloads", "pinned_downloads"}
_SCHEMA_FIELDS = frozenset(
    {"schema_version", "dataset_id", "row_grain", "fields", "ordered_keys", "rules", "joins"}
)
_FIELD_REQUIRED = frozenset(
    {"name", "type", "logical_type", "unit", "nullable", "key", "description"}
)
_FIELD_ALLOWED = _FIELD_REQUIRED | {
    "categories",
    "inclusive_range",
    "description",
    "derivation",
    "source",
}
_PRIMITIVE_TYPES = frozenset({"integer", "number", "string", "boolean", "datetime"})
_LOGICAL_TYPES = frozenset(
    {"identifier", "categorical", "continuous", "boolean", "datetime", "text"}
)
_LOGICAL_TYPES_BY_PRIMITIVE = MappingProxyType(
    {
        "integer": frozenset({"identifier", "continuous", "categorical"}),
        "number": frozenset({"identifier", "continuous", "categorical"}),
        "string": frozenset({"identifier", "categorical", "text"}),
        "boolean": frozenset({"boolean", "categorical"}),
        "datetime": frozenset({"datetime"}),
    }
)
_OPERATORS = frozenset({"lt", "le", "eq", "ge", "gt"})
_CARDINALITIES = frozenset({"one_to_one", "one_to_many", "many_to_one", "many_to_many"})
_UNMATCHED_POLICIES = frozenset({"error", "allow"})
# Fixed word lists that mark a received-form description ending in a filename as prose
# rather than a bare filename.
_RECEIVED_FORM_ACTIONS = frozenset(
    {"received", "downloaded", "provided", "supplied", "delivered", "obtained", "exported"}
)
_RECEIVED_FORM_RELATIONS = frozenset({"called", "named"})
_RECEIVED_FORM_COPULAS = frozenset({"is", "was"})


@dataclass(frozen=True)
class PinnedDownload:
    """One source file pinned by URL, byte size, and SHA-256 under a local name."""

    name: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ExpectedFile:
    """One logical file that a dataset contract declares, not yet resolved to a local path."""

    path: str
    sha256: str
    size_bytes: int | None

    def __post_init__(self) -> None:
        """Validate the logical path, the lowercase SHA-256 and the optional byte size."""
        _logical_path(self.path, "ExpectedFile path")
        if (
            type(self.sha256) is not str
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ValueError("ExpectedFile sha256 must be lowercase SHA-256")
        if self.size_bytes is not None and (
            type(self.size_bytes) is not int or self.size_bytes < 0
        ):
            raise ValueError("ExpectedFile size_bytes must be an integer >= 0")


@dataclass(frozen=True)
class FieldContract:
    """Exact type, unit, missingness, key, and value constraints for one field."""

    name: str
    primitive_type: str
    logical_type: str
    unit: str | None
    nullable: bool
    key: bool
    categories: tuple[object, ...]
    inclusive_range: tuple[int | float, int | float] | None
    description: str = ""
    derivation: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        """Validate the field declaration and copy sequence inputs into tuples."""
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("FieldContract name must be a non-empty string")
        if type(self.description) is not str:
            raise TypeError("FieldContract description must be a string")
        if not self.description.strip():
            raise ValueError("FieldContract description must be a non-empty string")
        for metadata_name in ("derivation", "source"):
            metadata = getattr(self, metadata_name)
            if metadata is not None and (type(metadata) is not str or not metadata.strip()):
                raise ValueError(f"FieldContract {metadata_name} must be null or non-empty prose")
        if self.primitive_type not in _PRIMITIVE_TYPES:
            raise ValueError("FieldContract primitive_type is unsupported")
        if self.logical_type not in _LOGICAL_TYPES_BY_PRIMITIVE[self.primitive_type]:
            raise ValueError("FieldContract logical_type is incompatible with primitive_type")
        if self.unit is not None and (type(self.unit) is not str or not self.unit.strip()):
            raise ValueError("FieldContract unit must be null or a non-empty string")
        if type(self.nullable) is not bool or type(self.key) is not bool:
            raise TypeError("FieldContract nullable and key values must be exact booleans")
        if not isinstance(self.categories, (list, tuple)):
            raise TypeError("FieldContract categories must be a sequence")
        categories = tuple(
            _normalize_declared_scalar(value, self.primitive_type, "FieldContract categories")
            for value in self.categories
        )
        tokens = tuple(_category_token(value, self.primitive_type) for value in categories)
        if len(set(tokens)) != len(tokens):
            raise ValueError("FieldContract categories must not contain duplicates")
        object.__setattr__(self, "categories", categories)
        if self.inclusive_range is not None:
            if (
                self.primitive_type not in {"integer", "number"}
                or not isinstance(self.inclusive_range, (list, tuple))
                or len(self.inclusive_range) != 2
            ):
                raise ValueError("FieldContract inclusive_range must contain two numeric bounds")
            minimum = _normalize_declared_scalar(
                self.inclusive_range[0], self.primitive_type, "FieldContract range minimum"
            )
            maximum = _normalize_declared_scalar(
                self.inclusive_range[1], self.primitive_type, "FieldContract range maximum"
            )
            if cast(float | int, minimum) > cast(float | int, maximum):
                raise ValueError("FieldContract inclusive_range must contain ordered bounds")
            object.__setattr__(self, "inclusive_range", (minimum, maximum))


@dataclass(frozen=True)
class CrossFieldRule:
    """One supported declarative comparison between two fields."""

    left: str
    operator: str
    right: str

    def __post_init__(self) -> None:
        """Validate the two field names and the comparison operator."""
        if type(self.left) is not str or not self.left.strip():
            raise ValueError("CrossFieldRule left field must be a non-empty string")
        if type(self.right) is not str or not self.right.strip():
            raise ValueError("CrossFieldRule right field must be a non-empty string")
        if type(self.operator) is not str or self.operator not in _OPERATORS:
            raise ValueError("CrossFieldRule operator is unsupported")


@dataclass(frozen=True)
class JoinExpectation:
    """One declared local-to-reference key relationship."""

    name: str
    local_fields: tuple[str, ...]
    reference_fields: tuple[str, ...]
    reference_keys: tuple[tuple[object, ...], ...]
    cardinality: str
    unmatched_policy: str

    def __post_init__(self) -> None:
        """Validate the join and copy its field and key sequences into tuples."""
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("JoinExpectation name must be a non-empty string")
        if not isinstance(self.local_fields, (list, tuple)) or not self.local_fields:
            raise ValueError("JoinExpectation local fields must be a non-empty sequence")
        if not isinstance(self.reference_fields, (list, tuple)) or not self.reference_fields:
            raise ValueError("JoinExpectation reference fields must be a non-empty sequence")
        local_fields = tuple(self.local_fields)
        reference_fields = tuple(self.reference_fields)
        all_fields = (*local_fields, *reference_fields)
        if any(type(name) is not str or not name.strip() for name in all_fields):
            raise TypeError("JoinExpectation fields must be non-empty strings")
        if len(set(local_fields)) != len(local_fields) or len(set(reference_fields)) != len(
            reference_fields
        ):
            raise ValueError("JoinExpectation fields must be unique")
        if len(local_fields) != len(reference_fields):
            raise ValueError("JoinExpectation fields must have matching arity")
        if type(self.cardinality) is not str or self.cardinality not in _CARDINALITIES:
            raise ValueError("JoinExpectation cardinality is unsupported")
        if type(self.unmatched_policy) is not str or self.unmatched_policy not in (
            _UNMATCHED_POLICIES
        ):
            raise ValueError("JoinExpectation unmatched policy is unsupported")
        if not isinstance(self.reference_keys, (list, tuple)):
            raise TypeError("JoinExpectation reference keys must be a sequence")
        object.__setattr__(self, "local_fields", local_fields)
        object.__setattr__(self, "reference_fields", reference_fields)
        frozen_keys: list[tuple[object, ...]] = []
        for key in self.reference_keys:
            if not isinstance(key, (list, tuple)):
                raise TypeError("JoinExpectation reference keys must be sequences")
            if len(key) != len(reference_fields):
                raise ValueError("JoinExpectation reference key has invalid arity")
            frozen_keys.append(
                tuple(_freeze_scalar(value, "JoinExpectation reference key") for value in key)
            )
        object.__setattr__(
            self,
            "reference_keys",
            tuple(frozen_keys),
        )


@dataclass(frozen=True)
class DatasetSchema:
    """Versioned immutable schema for a dataset at one declared row grain."""

    schema_version: int
    dataset_id: str
    row_grain: str
    fields: tuple[FieldContract, ...]
    ordered_keys: tuple[str, ...]
    rules: tuple[CrossFieldRule, ...]
    joins: tuple[JoinExpectation, ...]

    def __post_init__(self) -> None:
        """Validate the schema and the field references of its keys, rules and joins."""
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("DatasetSchema schema_version must be exact integer 1")
        if type(self.dataset_id) is not str or not self.dataset_id.strip():
            raise ValueError("DatasetSchema dataset_id must be a non-empty string")
        if type(self.row_grain) is not str or not self.row_grain.strip():
            raise ValueError("DatasetSchema row grain must be a non-empty string")
        if not isinstance(self.fields, (list, tuple)) or not self.fields:
            raise ValueError("DatasetSchema fields must be a non-empty sequence")
        if not isinstance(self.ordered_keys, (list, tuple)):
            raise TypeError("DatasetSchema ordered keys must be a sequence")
        if not isinstance(self.rules, (list, tuple)) or not isinstance(self.joins, (list, tuple)):
            raise TypeError("DatasetSchema rules and joins must be sequences")
        fields = tuple(self.fields)
        ordered_keys = tuple(self.ordered_keys)
        rules = tuple(self.rules)
        joins = tuple(self.joins)
        if any(not isinstance(field, FieldContract) for field in fields):
            raise TypeError("DatasetSchema fields must contain FieldContract values")
        names = tuple(field.name for field in fields)
        if len(set(names)) != len(names):
            raise ValueError("DatasetSchema contains duplicate field names")
        if any(type(name) is not str or not name.strip() for name in ordered_keys):
            raise TypeError("DatasetSchema ordered keys must be non-empty strings")
        if len(set(ordered_keys)) != len(ordered_keys) or any(
            name not in names for name in ordered_keys
        ):
            raise ValueError("DatasetSchema ordered keys must name unique declared fields")
        if any(not isinstance(rule, CrossFieldRule) for rule in rules):
            raise TypeError("DatasetSchema rules must contain CrossFieldRule values")
        if any(not isinstance(join, JoinExpectation) for join in joins):
            raise TypeError("DatasetSchema joins must contain JoinExpectation values")
        field_by_name = {field.name: field for field in fields}
        for rule in rules:
            if rule.left not in field_by_name or rule.right not in field_by_name:
                raise ValueError("DatasetSchema rule fields must be declared")
            primitive_pair = {
                field_by_name[rule.left].primitive_type,
                field_by_name[rule.right].primitive_type,
            }
            if len(primitive_pair) > 1 and not primitive_pair <= {"integer", "number"}:
                raise ValueError("DatasetSchema rule fields must have compatible primitive types")
        join_names = tuple(join.name for join in joins)
        if len(set(join_names)) != len(join_names):
            raise ValueError("DatasetSchema contains duplicate join names")
        for join in joins:
            if any(name not in field_by_name for name in join.local_fields):
                raise ValueError("DatasetSchema join fields must be declared")
            for key_index, key in enumerate(join.reference_keys):
                for position, value in enumerate(key):
                    field = field_by_name[join.local_fields[position]]
                    _normalize_declared_scalar(
                        value,
                        field.primitive_type,
                        f"DatasetSchema join reference key {key_index} for {field.primitive_type}",
                    )
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "ordered_keys", ordered_keys)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "joins", joins)


@dataclass(frozen=True)
class DatasetContract:
    """Complete immutable provenance and schema contract for one dataset.

    ``dependence`` is ``None`` for a cohort that is its own independent biological
    cohort. A multi-modal cohort names the dependence its modality arms share. A
    single-modality cohort whose participants are drawn from another registered
    cohort names that cohort's id, so both count as one biological cohort
    (:func:`biological_cohort`).
    """

    id: str
    title: str
    source: Mapping[str, str]
    received_form: str
    acquisition: Mapping[str, str]
    release_identity: str
    expected_files: tuple[ExpectedFile, ...]
    access: Mapping[str, str]
    row_grains: Mapping[str, str]
    schema_reference: str
    schema: DatasetSchema
    upstream_source: str
    downstream_stages: tuple[str, ...]
    modalities: tuple[str, ...] = ()
    endpoint: str = ""
    dependence: str | None = None
    downloads: tuple[str, ...] = ()
    pinned_downloads: tuple[PinnedDownload, ...] = ()

    def __post_init__(self) -> None:
        """Validate the nested values and copy caller-owned containers."""
        for name in (
            "id",
            "title",
            "release_identity",
            "schema_reference",
            "upstream_source",
        ):
            if type(getattr(self, name)) is not str or not getattr(self, name).strip():
                raise ValueError(f"DatasetContract {name} must be a non-empty string")
        _received_form(self.received_form)
        _schema_reference(self.schema_reference, "DatasetContract schema_reference")
        if type(self.schema) is not DatasetSchema:
            raise TypeError("DatasetContract schema must be an exact DatasetSchema")
        if self.id != self.schema.dataset_id:
            raise ValueError("DatasetContract id must equal schema dataset_id")
        for name in ("source", "acquisition", "access", "row_grains"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"DatasetContract {name} must be a mapping")
            if any(
                type(key) is not str or not key.strip() or type(item) is not str or not item.strip()
                for key, item in value.items()
            ):
                raise TypeError(f"{name} must map strings to strings")
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        if not isinstance(self.expected_files, (list, tuple)) or not self.expected_files:
            raise ValueError("DatasetContract expected_files must be a non-empty sequence")
        expected_files = tuple(self.expected_files)
        if any(type(item) is not ExpectedFile for item in expected_files):
            raise TypeError("DatasetContract expected_files must contain exact ExpectedFile values")
        if not isinstance(self.downstream_stages, (list, tuple)) or not self.downstream_stages:
            raise ValueError("DatasetContract downstream_stages must be a non-empty sequence")
        downstream_stages = tuple(self.downstream_stages)
        if any(type(stage) is not str or not stage.strip() for stage in downstream_stages):
            raise TypeError("DatasetContract downstream_stages must contain non-empty strings")
        if len(set(downstream_stages)) != len(downstream_stages):
            raise ValueError("DatasetContract downstream_stages must not contain duplicates")
        object.__setattr__(self, "expected_files", expected_files)
        object.__setattr__(self, "downstream_stages", downstream_stages)
        if not isinstance(self.modalities, (list, tuple)):
            raise TypeError("DatasetContract modalities must be a sequence")
        modalities = tuple(self.modalities)
        if not modalities:
            raise ValueError("DatasetContract modalities must be a non-empty sequence")
        if any(type(value) is not str or not value.strip() for value in modalities):
            raise TypeError("DatasetContract modalities must contain non-empty strings")
        if len(set(modalities)) != len(modalities):
            raise ValueError("DatasetContract modalities must be unique")
        if type(self.endpoint) is not str or not self.endpoint.strip():
            raise TypeError("DatasetContract endpoint must be a non-empty string")
        if self.dependence is not None and (
            type(self.dependence) is not str or not self.dependence.strip()
        ):
            raise ValueError("DatasetContract dependence must be null or non-empty")
        if len(modalities) > 1 and self.dependence is None:
            raise ValueError("DatasetContract multi-modal cohorts require dependence")
        if len(modalities) == 1 and self.dependence == self.id:
            raise ValueError("DatasetContract dependence must name another cohort")
        object.__setattr__(self, "modalities", modalities)
        downloads = tuple(self.downloads)
        if any(type(url) is not str or not url.startswith("https://") for url in downloads):
            raise ValueError("DatasetContract downloads must be https URLs")
        if len(set(downloads)) != len(downloads):
            raise ValueError("DatasetContract downloads must be unique")
        object.__setattr__(self, "downloads", downloads)
        pinned = tuple(self.pinned_downloads)
        if any(type(item) is not PinnedDownload for item in pinned):
            raise TypeError("DatasetContract pinned_downloads must contain PinnedDownload values")
        if len({item.name for item in pinned}) != len(pinned):
            raise ValueError("DatasetContract pinned_downloads names must be unique")
        object.__setattr__(self, "pinned_downloads", pinned)


@dataclass(frozen=True)
class Violation:
    """One deterministic machine-readable validation failure."""

    code: str
    fields: tuple[str, ...]
    row_labels: tuple[str, ...]
    count: int
    message: str

    def __post_init__(self) -> None:
        """Validate the scalar values and copy sequence inputs into tuples."""
        if type(self.code) is not str or not self.code.strip():
            raise ValueError("Violation code must be a non-empty string")
        if not isinstance(self.fields, (list, tuple)) or not self.fields:
            raise ValueError("Violation fields must be a non-empty sequence")
        if not isinstance(self.row_labels, (list, tuple)):
            raise TypeError("Violation row_labels must be a sequence")
        fields = tuple(self.fields)
        row_labels = tuple(self.row_labels)
        if any(type(field) is not str for field in fields):
            raise TypeError("Violation fields must contain exact strings")
        if any(type(label) is not str for label in row_labels):
            raise TypeError("Violation row_labels must contain exact strings")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("Violation count must be an exact positive integer")
        if row_labels and self.count != len(row_labels):
            raise ValueError("Violation count must equal the number of row_labels")
        if type(self.message) is not str or not self.message.strip():
            raise ValueError("Violation message must be a non-empty string")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "row_labels", row_labels)


@dataclass(frozen=True)
class ValidationReport:
    """Immutable validation result that lists violations and holds no filtered data."""

    dataset_id: str
    schema_version: int
    row_count: int
    checked_fields: tuple[str, ...]
    violations: tuple[Violation, ...]
    passed: bool

    def __post_init__(self) -> None:
        """Validate the report's invariants and copy caller-owned sequences into tuples."""
        if type(self.dataset_id) is not str or not self.dataset_id.strip():
            raise ValueError("ValidationReport dataset_id must be a non-empty string")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("ValidationReport schema_version must be exact integer 1")
        if type(self.row_count) is not int or self.row_count < 0:
            raise ValueError("ValidationReport row_count must be an exact non-negative integer")
        if not isinstance(self.checked_fields, (list, tuple)):
            raise TypeError("ValidationReport checked_fields must be a sequence")
        if not isinstance(self.violations, (list, tuple)):
            raise TypeError("ValidationReport violations must be a sequence")
        checked_fields = tuple(self.checked_fields)
        violations = tuple(self.violations)
        if any(type(field) is not str or not field.strip() for field in checked_fields):
            raise TypeError("ValidationReport checked_fields must contain non-empty strings")
        if len(set(checked_fields)) != len(checked_fields):
            raise ValueError("ValidationReport checked_fields must be unique")
        if any(type(violation) is not Violation for violation in violations):
            raise TypeError("ValidationReport violations must contain exact Violation values")
        if type(self.passed) is not bool:
            raise TypeError("ValidationReport passed must be an exact boolean")
        if self.passed != (not violations):
            raise ValueError(
                "ValidationReport passed must be true exactly when violations is empty"
            )
        object.__setattr__(self, "checked_fields", checked_fields)
        object.__setattr__(self, "violations", violations)


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError(f"{context} must be a mapping with string keys")
    return cast(dict[str, Any], value)


def _exact_keys(
    value: dict[str, Any], allowed: frozenset[str], required: frozenset[str], context: str
) -> None:
    unknown = sorted(set(value) - allowed)
    missing = sorted(required - set(value))
    if unknown:
        raise ValueError(f"{context} contains unknown key(s): {unknown}")
    if missing:
        raise ValueError(f"{context} is missing required field(s): {missing}")


def _text(value: object, context: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _string_mapping(value: object, names: frozenset[str], context: str) -> Mapping[str, str]:
    item = _mapping(value, context)
    _exact_keys(item, names, names, context)
    return MappingProxyType(
        {name: _text(item[name], f"{context}.{name}") for name in sorted(names)}
    )


def _string_tuple(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a non-empty list")
    result = tuple(_text(item, f"{context} stage") for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{context} must not contain duplicate stages")
    return result


def _logical_path(value: object, context: str) -> str:
    path = _text(value, context)
    portable_path = path.replace("\\", "/")
    parsed = urlsplit(portable_path)
    parts = PurePosixPath(portable_path).parts
    if (
        "\\" in path
        or portable_path in {".", "./"}
        or PurePosixPath(portable_path).is_absolute()
        or parsed.scheme
        or ".." in parts
        or any(ord(character) < 32 or ord(character) == 127 for character in path)
    ):
        raise ValueError(f"{context} must be a safe relative logical path")
    return path


def _schema_reference(value: object, context: str) -> str:
    """Return a safe logical reference that identifies a YAML schema file."""
    path = _logical_path(value, context)
    portable = path.replace("\\", "/")
    if path.endswith(("/", "\\")) or PurePosixPath(portable).suffix.casefold() not in {
        ".yaml",
        ".yml",
    }:
        raise ValueError(f"{context} must identify a YAML schema file")
    return path


def _received_form(value: object) -> str:
    description = _text(value, "received-form description")
    semantic_value = description.strip().rstrip(".!?;:,)]}\"'")
    if not any(character.isalnum() for character in semantic_value):
        raise ValueError("received-form description must be prose, not a path or URI")
    portable_value = semantic_value.replace("\\", "/")
    candidate = PurePosixPath(portable_value)
    parts = candidate.parts
    has_separator = "/" in portable_value
    tokens = semantic_value.split()
    final_token = tokens[-1]
    filename_shape = re.fullmatch(
        r"(?:[A-Za-z0-9_-]+)?\.+[A-Za-z0-9][A-Za-z0-9_-]*"
        r"(?:\.+[A-Za-z0-9][A-Za-z0-9_-]*)*",
        final_token,
    )
    numeric_decimal = re.fullmatch(r"\d+(?:\.+\d+)+", final_token)
    has_path_suffix = filename_shape is not None and numeric_decimal is None
    internal_segments = {"data", "raw", "interim", "processed", "external", "config", "schemas"}
    contains_internal_segment = any(part.casefold() in internal_segments for part in parts)
    pre_filename_text = semantic_value.rpartition(" ")[0]
    pre_filename_words = re.findall(r"[A-Za-z0-9_]+", pre_filename_text.casefold())
    has_received_action = any(word in _RECEIVED_FORM_ACTIONS for word in pre_filename_words)
    sentence_like_filename = any(word in _RECEIVED_FORM_RELATIONS for word in pre_filename_words)
    has_copular_description = (
        len(pre_filename_words) >= 4
        and pre_filename_words[0] in {"a", "an", "the"}
        and pre_filename_words[-1] in _RECEIVED_FORM_COPULAS
    )
    filename_only = has_path_suffix and not (
        has_received_action or sentence_like_filename or has_copular_description
    )
    slash_tokens = [token for token in tokens if "/" in token]
    technical_compound_in_prose = (
        len(slash_tokens) == 1
        and re.fullmatch(r"[A-Z0-9]{2,}(?:/[A-Z0-9]{2,})+", slash_tokens[0]) is not None
        and len(tokens) >= 3
    )
    separator_path = has_separator and not technical_compound_in_prose
    actual_uri = (
        "://" in portable_value
        or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:\S", semantic_value) is not None
    )
    if (
        "\\" in description
        or candidate.is_absolute()
        or ".." in parts
        or actual_uri
        or filename_only
        or contains_internal_segment
        or separator_path
    ):
        raise ValueError("received-form description must be prose, not a path or URI")
    return description


def _yaml_without_aliases(path: Path) -> dict[str, Any]:
    from hrgaming.configuration import _load_yaml_root

    text = path.read_text(encoding="utf-8")
    if any(isinstance(event, yaml.events.AliasEvent) for event in yaml.parse(text)):
        raise ValueError(f"{path.name} must not contain YAML aliases")
    return _load_yaml_root(path)


def _load_registry_meta_schema() -> dict[str, Any]:
    """Read the packaged registry meta-schema, or the source-checkout copy if that fails."""
    candidates = (
        resources.files("hrgaming").joinpath(*_PACKAGED_REGISTRY_META_SCHEMA),
        _CHECKOUT_REGISTRY_META_SCHEMA,
    )
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8")
        except (OSError, TypeError):
            continue
        try:
            schema = json.loads(text)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError("dataset contract schema resource contains invalid JSON") from error
        if not isinstance(schema, dict):
            raise ValueError("dataset contract schema resource must contain a JSON object")
        return cast(dict[str, Any], schema)
    raise ValueError("dataset contract schema resource is missing or unreadable")


def _scalar(value: object, primitive_type: str, context: str) -> object:
    numeric_value = cast(int | float, value)
    valid = {
        "integer": type(value) is int,
        "number": type(value) in {int, float}
        and not isinstance(value, bool)
        and math.isfinite(float(numeric_value)),
        "string": type(value) is str,
        "boolean": type(value) is bool,
        "datetime": type(value) is str and bool(value),
    }[primitive_type]
    if not valid:
        raise ValueError(f"{context} must match declared {primitive_type} type")
    return value


def _normalize_declared_scalar(value: object, primitive_type: str, context: str) -> object:
    """Validate and normalize one declared category or reference-key value.

    Numbers become floats with -0.0 mapped to 0.0, and datetimes become ISO strings.
    """
    if primitive_type == "integer":
        if type(value) is not int:
            raise ValueError(f"{context} must match declared integer type")
        return value
    if primitive_type == "number":
        if type(value) not in {int, float} or isinstance(value, bool):
            raise ValueError(f"{context} must match declared number type")
        numeric = float(cast(int | float, value))
        if not math.isfinite(numeric):
            raise ValueError(f"{context} must contain finite number values")
        return 0.0 if numeric == 0 else numeric
    if primitive_type == "string":
        if type(value) is not str:
            raise ValueError(f"{context} must match declared string type")
        return value
    if primitive_type == "boolean":
        if type(value) is not bool:
            raise ValueError(f"{context} must match declared boolean type")
        return value
    if type(value) is not str:
        raise ValueError(f"{context} must match declared datetime type")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must contain valid ISO datetime strings") from error
    if pd.isna(timestamp):
        raise ValueError(f"{context} must contain valid ISO datetime strings")
    return cast(pd.Timestamp, timestamp).isoformat()


def _category_token(value: object, primitive_type: str) -> str:
    """Return a canonical token, prefixed by type, for comparing categories and join keys."""
    if primitive_type == "number":
        numeric = float(cast(Real, value))
        normalized = 0.0 if numeric == 0 else numeric
        return f"number:{normalized.hex()}"
    if primitive_type == "datetime":
        timestamp = pd.Timestamp(cast(Any, value))
        return f"datetime:{cast(pd.Timestamp, timestamp).isoformat()}"
    return f"{primitive_type}:{_stable_scalar(value)}"


def _build_field(raw: object, index: int) -> FieldContract:
    context = f"schema fields[{index}]"
    item = _mapping(raw, context)
    _exact_keys(item, _FIELD_ALLOWED, _FIELD_REQUIRED, context)
    primitive = _text(item["type"], f"{context}.type")
    logical = _text(item["logical_type"], f"{context}.logical_type")
    if primitive not in _PRIMITIVE_TYPES:
        raise ValueError(f"{context}.type is unsupported")
    if logical not in _LOGICAL_TYPES:
        raise ValueError(f"{context}.logical_type is unsupported")
    if logical not in _LOGICAL_TYPES_BY_PRIMITIVE[primitive]:
        raise ValueError(f"{context}.logical_type is incompatible with {primitive}")
    if type(item["nullable"]) is not bool:
        raise ValueError(f"{context}.nullable must be boolean")
    if type(item["key"]) is not bool:
        raise ValueError(f"{context}.key must be boolean")
    unit = item["unit"]
    if unit is not None:
        unit = _text(unit, f"{context}.unit")
    categories: tuple[object, ...] = ()
    if "categories" in item:
        raw_categories = item["categories"]
        if not isinstance(raw_categories, list) or not raw_categories:
            raise ValueError(f"{context}.categories must be a non-empty list")
        categories = tuple(
            _normalize_declared_scalar(value, primitive, f"{context}.categories")
            for value in raw_categories
        )
        if len({_category_token(value, primitive) for value in categories}) != len(categories):
            raise ValueError(f"{context}.categories must not contain duplicates")
    bounds = None
    if "inclusive_range" in item:
        if primitive not in {"integer", "number"}:
            raise ValueError(f"{context}.inclusive_range must contain numeric bounds")
        raw_bounds = _mapping(item["inclusive_range"], f"{context}.inclusive_range")
        bounds_keys = frozenset({"minimum", "maximum"})
        _exact_keys(raw_bounds, bounds_keys, bounds_keys, f"{context}.inclusive_range")
        minimum = cast(
            int | float,
            _scalar(raw_bounds["minimum"], primitive, f"{context}.inclusive_range.minimum"),
        )
        maximum = cast(
            int | float,
            _scalar(raw_bounds["maximum"], primitive, f"{context}.inclusive_range.maximum"),
        )
        if float(minimum) > float(maximum):
            raise ValueError(f"{context}.inclusive_range must be ordered numeric bounds")
        bounds = (minimum, maximum)
    return FieldContract(
        _text(item["name"], f"{context}.name"),
        primitive,
        logical,
        unit,
        item["nullable"],
        item["key"],
        categories,
        bounds,
        _text(item["description"], f"{context}.description"),
        _text(item["derivation"], f"{context}.derivation")
        if item.get("derivation") is not None
        else None,
        _text(item["source"], f"{context}.source") if item.get("source") is not None else None,
    )


def _build_schema(path: Path, expected_id: str) -> DatasetSchema:
    try:
        root = _yaml_without_aliases(path)
    except Exception as error:
        message = f"dataset schema resource is missing, unreadable, or invalid: {error}"
        raise ValueError(message) from error
    _exact_keys(root, _SCHEMA_FIELDS, _SCHEMA_FIELDS, "dataset schema")
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise ValueError("dataset schema schema_version must be exact integer 1")
    dataset_id = _text(root["dataset_id"], "dataset schema dataset_id")
    if dataset_id != expected_id:
        raise ValueError("dataset schema dataset_id must match its registry contract")
    raw_fields = root["fields"]
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError("dataset schema fields must be a non-empty ordered list")
    fields = tuple(_build_field(raw, index) for index, raw in enumerate(raw_fields))
    names = tuple(field.name for field in fields)
    if len(set(names)) != len(names):
        raise ValueError("dataset schema contains duplicate field names")
    ordered = _string_tuple_or_empty(root["ordered_keys"], "dataset schema ordered_keys")
    if len(set(ordered)) != len(ordered) or any(name not in names for name in ordered):
        raise ValueError("dataset schema ordered_keys must name unique declared fields")
    rules = _build_rules(root["rules"], names)
    joins = _build_joins(root["joins"], fields)
    return DatasetSchema(
        1,
        dataset_id,
        _text(root["row_grain"], "dataset schema row_grain"),
        fields,
        ordered,
        rules,
        joins,
    )


def _string_tuple_or_empty(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    return tuple(_text(item, context) for item in value)


def _build_rules(value: object, field_names: tuple[str, ...]) -> tuple[CrossFieldRule, ...]:
    if not isinstance(value, list):
        raise ValueError("dataset schema rules must be a list")
    result = []
    keys = frozenset({"type", "left", "operator", "right"})
    for index, raw in enumerate(value):
        context = f"dataset schema rules[{index}]"
        item = _mapping(raw, context)
        _exact_keys(item, keys, keys, context)
        if item["type"] != "compare_fields":
            raise ValueError(f"{context} rule type is unsupported")
        operator = _text(item["operator"], f"{context}.operator")
        if operator not in _OPERATORS:
            raise ValueError(f"{context}.operator is unsupported")
        left, right = (
            _text(item["left"], f"{context}.left"),
            _text(item["right"], f"{context}.right"),
        )
        if left not in field_names or right not in field_names:
            raise ValueError(f"{context} fields must be declared")
        result.append(CrossFieldRule(left, operator, right))
    return tuple(result)


def _build_joins(value: object, fields: tuple[FieldContract, ...]) -> tuple[JoinExpectation, ...]:
    if not isinstance(value, list):
        raise ValueError("dataset schema joins must be a list")
    field_contracts = {field.name: field for field in fields}
    field_names = tuple(field_contracts)
    result = []
    keys = frozenset(
        {
            "name",
            "local_fields",
            "reference_fields",
            "reference_keys",
            "cardinality",
            "unmatched_policy",
        }
    )
    for index, raw in enumerate(value):
        context = f"dataset schema joins[{index}]"
        item = _mapping(raw, context)
        _exact_keys(item, keys, keys, context)
        local = _string_tuple(item["local_fields"], f"{context}.local_fields")
        reference = _string_tuple(item["reference_fields"], f"{context}.reference_fields")
        if len(local) != len(reference) or any(name not in field_names for name in local):
            raise ValueError(f"{context} join fields must have matching declared arity")
        cardinality = _text(item["cardinality"], f"{context}.cardinality")
        unmatched = _text(item["unmatched_policy"], f"{context}.unmatched_policy")
        if cardinality not in _CARDINALITIES:
            raise ValueError(f"{context}.cardinality is unsupported")
        if unmatched not in _UNMATCHED_POLICIES:
            raise ValueError(f"{context}.unmatched_policy is unsupported")
        raw_keys = item["reference_keys"]
        if not isinstance(raw_keys, list):
            raise ValueError(f"{context}.reference_keys must be a list")
        reference_keys = []
        for key_index, raw_key in enumerate(raw_keys):
            if not isinstance(raw_key, list) or len(raw_key) != len(reference):
                raise ValueError(f"{context}.reference_keys[{key_index}] has invalid arity")
            reference_keys.append(
                tuple(
                    _normalize_declared_scalar(
                        part,
                        field_contracts[local[position]].primitive_type,
                        (
                            f"{context}.reference_keys[{key_index}][{position}] "
                            f"for {field_contracts[local[position]].primitive_type} field"
                        ),
                    )
                    for position, part in enumerate(raw_key)
                )
            )
        result.append(
            JoinExpectation(
                _text(item["name"], f"{context}.name"),
                local,
                reference,
                tuple(reference_keys),
                cardinality,
                unmatched,
            )
        )
    return tuple(result)


def _freeze_scalar(value: object, context: str) -> object:
    if type(value) in {str, int, float, bool}:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{context} values must be finite scalars")
        return value
    raise ValueError(f"{context} values must be immutable scalars")


def _pinned_download(raw: object, context: str) -> PinnedDownload:
    fields = frozenset({"name", "url", "sha256", "size"})
    item = _mapping(raw, context)
    _exact_keys(item, fields, fields, context)
    digest = _text(item["sha256"], f"{context}.sha256")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context}.sha256 must be lowercase SHA-256")
    size = item["size"]
    if type(size) is not int or size < 0:
        raise ValueError(f"{context}.size must be an integer >= 0")
    url = _text(item["url"], f"{context}.url")
    if not url.startswith("https://"):
        raise ValueError(f"{context}.url must be an https URL")
    return PinnedDownload(_text(item["name"], f"{context}.name"), url, digest, size)


def _build_contract(dataset_id: str, raw: object, registry_path: Path) -> DatasetContract:
    context = f"dataset contract {dataset_id!r}"
    item = _mapping(raw, context)
    _exact_keys(item, _CONTRACT_FIELDS, _CONTRACT_REQUIRED, context)
    declared_id = _text(item["id"], f"{context}.id")
    if declared_id != dataset_id:
        raise ValueError(f"{context}.id must match registry key")
    raw_files = item["expected_files"]
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError(f"{context}.expected_files must be a non-empty list")
    files = []
    for index, raw_file in enumerate(raw_files):
        file_context = f"{context}.expected_files[{index}]"
        file_item = _mapping(raw_file, file_context)
        _exact_keys(
            file_item,
            frozenset({"name", "sha256", "size_bytes"}),
            frozenset({"name", "sha256"}),
            file_context,
        )
        digest = _text(file_item["sha256"], f"{file_context}.sha256")
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"{file_context}.sha256 must be lowercase SHA-256")
        size = file_item.get("size_bytes")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError(f"{file_context}.size_bytes must be an integer >= 0")
        files.append(
            ExpectedFile(registered_processed_path(dataset_id, file_item["name"]), digest, size)
        )
    reference = _schema_reference(item["schema"], f"{context}.schema")
    try:
        schema = _build_schema(registry_path.parent / reference, dataset_id)
    except ValueError as error:
        raise ValueError(f"{context}.schema {reference}: {error}") from error
    access = _string_mapping(
        item["access"],
        frozenset({"classification", "license", "consent", "restrictions"}),
        f"{context}.access",
    )
    if access["classification"] not in {"public", "restricted", "private", "synthetic"}:
        raise ValueError(f"{context}.access.classification is unsupported")
    modalities = _string_tuple(item["modalities"], f"{context}.modalities")
    dependence = item.get("dependence")
    if dependence is not None:
        dependence = _text(dependence, f"{context}.dependence")
    return DatasetContract(
        declared_id,
        _text(item["title"], f"{context}.title"),
        _string_mapping(item["source"], frozenset({"name", "identifier"}), f"{context}.source"),
        _received_form(item["received_form"]),
        _string_mapping(
            item["acquisition"], frozenset({"method", "manual_boundary"}), f"{context}.acquisition"
        ),
        _text(item["release_identity"], f"{context}.release_identity"),
        tuple(files),
        access,
        _string_mapping(
            item["row_grains"], frozenset({"raw", "processed", "analysis"}), f"{context}.row_grains"
        ),
        reference,
        schema,
        _text(item["upstream_source"], f"{context}.upstream_source"),
        _string_tuple(item["downstream_stages"], f"{context}.downstream_stages"),
        modalities,
        _text(item["endpoint"], f"{context}.endpoint"),
        dependence,
        tuple(_text(url, f"{context}.downloads") for url in item.get("downloads", ())),
        tuple(
            _pinned_download(raw_pin, f"{context}.pinned_downloads[{index}]")
            for index, raw_pin in enumerate(item.get("pinned_downloads", ()))
        ),
    )


def load_dataset_schema(path: Path) -> DatasetSchema:
    """Load one schema file on its own as an immutable ``DatasetSchema``."""
    schema_path = Path(path)
    try:
        root = _yaml_without_aliases(schema_path)
        dataset_id = _text(root.get("dataset_id"), "dataset schema dataset_id")
    except Exception as error:
        raise ValueError(
            f"dataset schema resource is missing, unreadable, or invalid: {error}"
        ) from error
    try:
        return _build_schema(schema_path, dataset_id)
    except ValueError as error:
        raise ValueError(f"dataset schema {dataset_id!r}: {error}") from error


def load_dataset_contracts(path: Path) -> Mapping[str, DatasetContract]:
    """Load the registry and every schema it references as immutable contracts.

    Args:
        path: Registry YAML path. The loader does not resolve or check logical data paths.

    Returns:
        Mapping[str, DatasetContract]: Read-only mapping sorted by dataset id.

    Raises:
        ValueError: If registry or schema syntax, shape, scalar type, or rule is invalid.
    """
    registry_path = Path(path)
    root = _yaml_without_aliases(registry_path)
    return datasets_from_values(root, registry_path=registry_path)


def datasets_from_values(
    root: Mapping[str, Any], *, registry_path: Path
) -> Mapping[str, DatasetContract]:
    """Validate already-parsed registry values with the same rules as a registry file."""
    registry_path = Path(registry_path)
    root = _mapping(root, "dataset contract registry")
    root_fields = frozenset({"schema_version", "datasets"})
    _exact_keys(root, root_fields, root_fields, "dataset contract registry")
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise ValueError("dataset contract registry schema_version must be exact integer 1")
    datasets = _mapping(root["datasets"], "dataset contract registry datasets")
    if not datasets:
        raise ValueError("dataset contract registry datasets must be non-empty")
    for dataset_id, raw_contract in datasets.items():
        _text(dataset_id, "dataset contract registry dataset id")
        contract = _mapping(raw_contract, f"dataset contract {dataset_id!r}")
        _exact_keys(
            contract, _CONTRACT_FIELDS, _CONTRACT_REQUIRED, f"dataset contract {dataset_id!r}"
        )
    meta_schema = _load_registry_meta_schema()
    errors = sorted(
        Draft202012Validator(meta_schema).iter_errors(root),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "root"
        raise ValueError(f"dataset contract registry {location}: {error.message}")
    result = {
        dataset_id: _build_contract(dataset_id, datasets[dataset_id], registry_path)
        for dataset_id in sorted(datasets)
    }
    _validate_cohort_dependence(result)
    return MappingProxyType(result)


def _validate_cohort_dependence(contracts: Mapping[str, DatasetContract]) -> None:
    """Require a single-modality cohort's dependence to name a registered independent cohort.

    Raises:
        ValueError: If the named cohort is unregistered or itself depends on another.
    """
    for dataset_id, contract in contracts.items():
        if contract.dependence is None or len(contract.modalities) > 1:
            continue
        parent = contracts.get(contract.dependence)
        if parent is None:
            raise ValueError(
                f"dataset contract {dataset_id!r} dependence names an unregistered cohort: "
                f"{contract.dependence!r}"
            )
        if parent.dependence is not None and len(parent.modalities) == 1:
            raise ValueError(
                f"dataset contract {dataset_id!r} dependence must name an independent cohort, "
                f"not {contract.dependence!r}"
            )


def biological_cohort(contracts: Mapping[str, DatasetContract], dataset_id: str) -> str:
    """Return the biological cohort ``dataset_id``'s participants belong to.

    It is the dataset itself unless the dataset is a single-modality cohort whose
    ``dependence`` names the registered cohort its participants are drawn from.
    """
    contract = contracts[dataset_id]
    if contract.dependence is None or len(contract.modalities) > 1:
        return dataset_id
    return contract.dependence


def _stable_scalar(value: object) -> str:
    if value is pd.NA or value is None:
        return "null"
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        timestamp = pd.Timestamp(value)
        return "NaT" if pd.isna(timestamp) else cast(pd.Timestamp, timestamp).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is float and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if type(value) in {str, int, float, bool}:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    if isinstance(value, tuple):
        return json.dumps([_stable_scalar(part) for part in value], separators=(",", ":"))
    return f"unsupported-index-type:{type(value).__module__}.{type(value).__qualname__}"


def _labels(index: pd.Index, mask: pd.Series | np.ndarray[Any, Any]) -> tuple[str, ...]:
    positions = np.flatnonzero(np.asarray(mask, dtype=bool))
    return tuple(_stable_scalar(index[position]).strip('"') for position in positions)


def _violation(
    code: str,
    fields: tuple[str, ...],
    labels: tuple[str, ...],
    message: str,
    *,
    count: int | None = None,
) -> Violation:
    return Violation(code, fields, labels, len(labels) if count is None else count, message)


def _dtype_matches(series: pd.Series, primitive: str) -> bool:
    dtype = series.dtype
    if primitive == "integer":
        return pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    if primitive == "number":
        return pd.api.types.is_float_dtype(dtype)
    if primitive == "boolean":
        return pd.api.types.is_bool_dtype(dtype)
    if primitive == "datetime":
        return pd.api.types.is_datetime64_any_dtype(dtype)
    return (
        isinstance(dtype, pd.StringDtype)
        or pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_categorical_dtype(dtype)
    )


def _value_matches(value: object, primitive: str) -> bool:
    if primitive == "integer":
        return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
    if primitive == "number":
        return (
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
        )
    if primitive == "string":
        return isinstance(value, str)
    if primitive == "boolean":
        return isinstance(value, (bool, np.bool_))
    return isinstance(value, (pd.Timestamp, datetime, date, np.datetime64))


def _outside_categories(value: object, *, primitive: str, categories: frozenset[str]) -> bool:
    """Return whether one value has the declared type but lies outside the categories."""
    return _value_matches(value, primitive) and _category_token(value, primitive) not in categories


def _value_matches_field(value: object, field: FieldContract) -> bool:
    """Return whether a value has the field's type and, if declared, one of its categories."""
    if not _value_matches(value, field.primitive_type):
        return False
    if not field.categories:
        return True
    categories = {_category_token(item, field.primitive_type) for item in field.categories}
    return _category_token(value, field.primitive_type) in categories


def _outside_range(
    value: object,
    *,
    primitive: str,
    minimum: int | float,
    maximum: int | float,
) -> bool:
    """Return whether one value has the declared type but lies outside the inclusive bounds."""
    numeric_value = cast(int | float, value)
    return _value_matches(value, primitive) and not minimum <= numeric_value <= maximum


def _compare(left: object, operator: str, right: object) -> bool:
    comparable_left = cast(Any, left)
    comparable_right = cast(Any, right)
    operation = {
        "lt": comparison.lt,
        "le": comparison.le,
        "eq": comparison.eq,
        "ge": comparison.ge,
        "gt": comparison.gt,
    }[operator]
    return bool(operation(comparable_left, comparable_right))


def validate_frame(frame: pd.DataFrame, schema: DatasetSchema) -> ValidationReport:
    """Check a frame against ``schema`` without changing its rows or values.

    Args:
        frame: Frame to check. Its rows, order, index, values, dtypes and attrs stay as
            they are.
        schema: Immutable versioned constraints to evaluate.

    Returns:
        ValidationReport: The violations, in a fixed order. Invalid rows stay in the
        frame, because the function reports them and never drops them.
    """
    violations: list[Violation] = []
    declared = tuple(field.name for field in schema.fields)
    duplicate_mask = frame.columns.duplicated(keep=False)
    duplicate_labels = tuple(
        sorted(
            {
                _stable_scalar(frame.columns[position]).strip('"')
                for position in np.flatnonzero(duplicate_mask)
            }
        )
    )
    duplicate_count = int(np.count_nonzero(duplicate_mask))
    if duplicate_labels:
        violations.append(
            _violation(
                "duplicate_field",
                duplicate_labels,
                (),
                "Dataframe column labels are duplicated.",
                count=duplicate_count,
            )
        )
    ambiguous = {name for name in declared if sum(label == name for label in frame.columns) > 1}
    missing = tuple(name for name in declared if name not in frame.columns)
    unknown = tuple(
        sorted(_stable_scalar(name).strip('"') for name in frame.columns if name not in declared)
    )
    if missing:
        violations.append(
            _violation(
                "missing_field", missing, (), "Declared fields are missing.", count=len(missing)
            )
        )
    if unknown:
        violations.append(
            _violation(
                "unknown_field", unknown, (), "Undeclared fields are present.", count=len(unknown)
            )
        )
    units = frame.attrs.get("units")
    units_map = units if isinstance(units, Mapping) else {}
    for field in schema.fields:
        if field.name not in frame.columns or field.name in ambiguous:
            continue
        series = frame[field.name]
        try:
            null_mask = series.isna()
        except Exception:
            null_mask = pd.Series(False, index=frame.index, dtype=bool)
            violations.append(
                _violation(
                    "value_type",
                    (field.name,),
                    _labels(frame.index, np.ones(len(frame), dtype=bool)),
                    "Values cannot be inspected for the declared primitive type.",
                )
            )
        try:
            dtype_matches = _dtype_matches(series, field.primitive_type)
        except Exception:
            dtype_matches = False
        if not dtype_matches:
            violations.append(
                _violation(
                    "dtype",
                    (field.name,),
                    (),
                    "Storage dtype does not match the declared primitive type.",
                    count=1,
                )
            )
        valid_mask = ~np.asarray(null_mask, dtype=bool)
        type_bad = np.zeros(len(frame), dtype=bool)
        for position in np.flatnonzero(valid_mask):
            try:
                type_bad[position] = not _value_matches(series.iloc[position], field.primitive_type)
            except Exception:
                type_bad[position] = True
        if type_bad.any():
            labels = _labels(frame.index, type_bad)
            violations.append(
                _violation(
                    "value_type",
                    (field.name,),
                    labels,
                    "Values do not match the declared primitive type.",
                )
            )
        if not field.nullable and bool(np.asarray(null_mask, dtype=bool).any()):
            labels = _labels(frame.index, null_mask)
            violations.append(
                _violation(
                    "nullability",
                    (field.name,),
                    labels,
                    "Null values violate the field declaration.",
                )
            )
        if field.unit is not None and units_map.get(field.name) != field.unit:
            violations.append(
                _violation(
                    "unit",
                    (field.name,),
                    (),
                    "Frame unit metadata does not match the declared unit.",
                    count=1,
                )
            )
        if field.unit is None and field.name in units_map and units_map[field.name] is not None:
            violations.append(
                _violation(
                    "unexpected_unit",
                    (field.name,),
                    (),
                    "Frame supplies unit metadata for a declared unitless field.",
                    count=1,
                )
            )
        if field.categories:
            category_tokens = frozenset(
                _category_token(item, field.primitive_type) for item in field.categories
            )
            bad = np.zeros(len(frame), dtype=bool)
            category_error = np.zeros(len(frame), dtype=bool)
            for position in np.flatnonzero(valid_mask & ~type_bad):
                try:
                    bad[position] = _outside_categories(
                        series.iloc[position],
                        primitive=field.primitive_type,
                        categories=category_tokens,
                    )
                except Exception:
                    category_error[position] = True
            if category_error.any():
                labels = _labels(frame.index, category_error)
                violations.append(
                    _violation(
                        "category_type",
                        (field.name,),
                        labels,
                        "Values cannot be compared with declared categories.",
                    )
                )
            if bad.any():
                labels = _labels(frame.index, bad)
                violations.append(
                    _violation(
                        "category",
                        (field.name,),
                        labels,
                        "Values fall outside declared categories.",
                    )
                )
        if field.inclusive_range is not None:
            minimum, maximum = field.inclusive_range
            bad = np.zeros(len(frame), dtype=bool)
            range_error = np.zeros(len(frame), dtype=bool)
            for position in np.flatnonzero(valid_mask & ~type_bad):
                try:
                    bad[position] = _outside_range(
                        series.iloc[position],
                        primitive=field.primitive_type,
                        minimum=minimum,
                        maximum=maximum,
                    )
                except Exception:
                    range_error[position] = True
            if range_error.any():
                labels = _labels(frame.index, range_error)
                violations.append(
                    _violation(
                        "range_type",
                        (field.name,),
                        labels,
                        "Values cannot be compared with the declared inclusive range.",
                    )
                )
            if bad.any():
                labels = _labels(frame.index, bad)
                violations.append(
                    _violation(
                        "range", (field.name,), labels, "Values fall outside the inclusive range."
                    )
                )
    key_fields = tuple(
        field.name
        for field in schema.fields
        if field.key and field.name in frame.columns and field.name not in ambiguous
    )
    if key_fields:
        try:
            key_frame = frame.loc[:, list(key_fields)]
            null_key = key_frame.isna().any(axis=1)
            if bool(null_key.any()):
                labels = _labels(frame.index, null_key)
                violations.append(
                    _violation("null_key", key_fields, labels, "Key fields contain null values.")
                )
            duplicate = key_frame.duplicated(keep=False) & ~null_key
            if bool(duplicate.any()):
                labels = _labels(frame.index, duplicate)
                violations.append(
                    _violation("duplicate_key", key_fields, labels, "Key values are duplicated.")
                )
        except Exception:
            violations.append(
                _violation(
                    "key_type",
                    key_fields,
                    _labels(frame.index, np.ones(len(frame), dtype=bool)),
                    "Key values cannot be inspected deterministically.",
                )
            )
    if schema.ordered_keys and all(
        name in frame.columns and name not in ambiguous for name in schema.ordered_keys
    ):
        order_bad = np.zeros(len(frame), dtype=bool)
        ordered_fields = tuple(
            next(field for field in schema.fields if field.name == name)
            for name in schema.ordered_keys
        )
        try:
            rows = list(frame.loc[:, list(schema.ordered_keys)].itertuples(index=False, name=None))
        except Exception:
            order_bad[:] = True
        else:
            uncomparable = np.zeros(len(frame), dtype=bool)
            for position, row in enumerate(rows):
                try:
                    uncomparable[position] = any(
                        not _value_matches(value, ordered_fields[index].primitive_type)
                        for index, value in enumerate(row)
                    )
                except Exception:
                    uncomparable[position] = True
            for position in range(1, len(rows)):
                if uncomparable[position]:
                    order_bad[position] = True
                    continue
                if uncomparable[position - 1]:
                    continue
                try:
                    order_bad[position] = rows[position] < rows[position - 1]
                except Exception:
                    order_bad[position] = True
                    uncomparable[position] = True
        if order_bad.any():
            labels = _labels(frame.index, order_bad)
            violations.append(
                _violation(
                    "order",
                    schema.ordered_keys,
                    labels,
                    "Ordered-key values are not nondecreasing.",
                )
            )
    for rule in schema.rules:
        if (
            rule.left not in frame.columns
            or rule.right not in frame.columns
            or rule.left in ambiguous
            or rule.right in ambiguous
        ):
            continue
        left, right = frame[rule.left], frame[rule.right]
        field_by_name = {field.name: field for field in schema.fields}
        left_contract = field_by_name[rule.left]
        right_contract = field_by_name[rule.right]
        try:
            comparable = ~(left.isna() | right.isna())
        except Exception:
            comparable = np.ones(len(frame), dtype=bool)
        bad = np.zeros(len(frame), dtype=bool)
        comparison_error = np.zeros(len(frame), dtype=bool)
        for position in np.flatnonzero(np.asarray(comparable, dtype=bool)):
            left_value = left.iloc[position]
            right_value = right.iloc[position]
            try:
                values_are_comparable = _value_matches_field(
                    left_value, left_contract
                ) and _value_matches_field(right_value, right_contract)
            except Exception:
                values_are_comparable = False
            if not values_are_comparable:
                comparison_error[position] = True
                continue
            try:
                bad[position] = not _compare(left_value, rule.operator, right_value)
            except Exception:
                comparison_error[position] = True
        if comparison_error.any():
            labels = _labels(frame.index, comparison_error)
            violations.append(
                _violation(
                    "cross_field_type",
                    (rule.left, rule.right),
                    labels,
                    "Cross-field values cannot be compared with the declared operator.",
                )
            )
        if bad.any():
            labels = _labels(frame.index, bad)
            violations.append(
                _violation(
                    "cross_field",
                    (rule.left, rule.right),
                    labels,
                    "Cross-field comparison is false.",
                )
            )
    for join in schema.joins:
        if not all(name in frame.columns and name not in ambiguous for name in join.local_fields):
            continue
        local_frame = frame.loc[:, list(join.local_fields)]
        join_type_error = np.zeros(len(frame), dtype=bool)
        try:
            null_join = local_frame.isna().any(axis=1)
        except Exception:
            null_join = pd.Series(False, index=frame.index, dtype=bool)
            join_type_error[:] = True
        if bool(null_join.any()):
            labels = _labels(frame.index, null_join)
            violations.append(
                _violation(
                    "join_null_key",
                    join.local_fields,
                    labels,
                    "Declared join keys contain null values.",
                )
            )
        if join.cardinality in {"one_to_one", "one_to_many"}:
            try:
                duplicated = local_frame.duplicated(keep=False) & ~null_join
                if bool(duplicated.any()):
                    labels = _labels(frame.index, duplicated)
                    violations.append(
                        _violation(
                            "join_cardinality",
                            join.local_fields,
                            labels,
                            "Local join keys violate declared cardinality.",
                        )
                    )
            except Exception:
                join_type_error[:] = True
        join_fields = tuple(
            next(field for field in schema.fields if field.name == name)
            for name in join.local_fields
        )
        try:
            reference_tokens = tuple(
                tuple(
                    _category_token(part, join_fields[position].primitive_type)
                    for position, part in enumerate(key)
                )
                for key in join.reference_keys
            )
        except Exception:
            reference_tokens = ()
            join_type_error[:] = True
        if join.cardinality in {"one_to_one", "many_to_one"}:
            duplicate_count = len(reference_tokens) - len(set(reference_tokens))
            if duplicate_count:
                violations.append(
                    _violation(
                        "join_cardinality",
                        join.reference_fields,
                        (),
                        "Reference join keys violate declared cardinality.",
                        count=duplicate_count,
                    )
                )
        if join.unmatched_policy == "error":
            reference_set = set(reference_tokens)
            unmatched = np.zeros(len(frame), dtype=bool)
            for position, key in enumerate(local_frame.itertuples(index=False, name=None)):
                try:
                    valid_key = all(
                        _value_matches(part, join_fields[key_position].primitive_type)
                        for key_position, part in enumerate(key)
                    )
                except Exception:
                    join_type_error[position] = True
                    valid_key = False
                if not null_join.iloc[position] and valid_key:
                    try:
                        token = tuple(
                            _category_token(part, join_fields[key_position].primitive_type)
                            for key_position, part in enumerate(key)
                        )
                        unmatched[position] = token not in reference_set
                    except Exception:
                        join_type_error[position] = True
            if unmatched.any():
                labels = _labels(frame.index, unmatched)
                violations.append(
                    _violation(
                        "join_unmatched",
                        join.local_fields,
                        labels,
                        "Local join keys have no declared reference match.",
                    )
                )
        if join_type_error.any():
            labels = _labels(frame.index, join_type_error)
            violations.append(
                _violation(
                    "join_type",
                    join.local_fields,
                    labels,
                    "Join keys cannot be compared with the declared reference values.",
                )
            )
    frozen = tuple(violations)
    return ValidationReport(
        schema.dataset_id, schema.schema_version, len(frame), declared, frozen, not frozen
    )
