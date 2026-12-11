"""Strict loading of local intake manifests for sensitive collaborator cohorts.

The loaded manifest holds machine paths, source identifier columns and commands,
which must stay on the local machine. Any manifest written for export must go
through :func:`safe_export_manifest`, which keeps only fields approved for transfer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAlias, cast

from hrgaming.configuration import _load_yaml_root, _require_keys
from hrgaming.paths import ROOT

EndpointUnit: TypeAlias = Literal["days", "months", "years"]
Modality: TypeAlias = Literal["dnam", "transcriptomic", "phenotypic"]
ExpressionScale: TypeAlias = Literal["linear", "logged"]

_SAFE_COHORT_ID = re.compile(r"[a-z][a-z0-9_]{2,63}\Z")
_ENDPOINT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_SAFE_EXPORT_TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,_+():;=%-]{0,199}\Z")
_SAFE_EXPORT_UNIT = re.compile(r"[A-Za-zµμ0-9%°^*()._-]+(?:/[A-Za-zµμ0-9%°^*()._-]+)*\Z")
_SUPPORTED_MODALITIES = frozenset({"dnam", "transcriptomic", "phenotypic"})
_ENDPOINT_UNITS = frozenset({"days", "months", "years"})
_SAFE_REPOSITORY_ROOT = (ROOT / "data" / "collaborator_intake").resolve()

_TOP_LEVEL_FIELDS = frozenset(
    {
        "safe_cohort_id",
        "modality",
        "metadata",
        "features",
        "source_id_column",
        "primary_endpoint",
        "endpoints",
        "work_dir",
        "export_dir",
        "environments",
        "scientific_limitations",
        "feature_spec",
    }
)
_ENDPOINT_FIELDS = frozenset({"name", "unit"})
_ENVIRONMENT_FIELDS = frozenset({"command", "readiness_command"})
_DNAM_FEATURE_FIELDS = frozenset({"orientation", "platform"})
_TRANSCRIPTOMIC_FEATURE_FIELDS = frozenset(
    {
        "orientation",
        "feature_id_column",
        "feature_id_type",
        "platform",
        "scale",
        "normalization",
        "preprocessing",
        "duplicate_feature_aggregation",
    }
)
_PHENOTYPIC_FEATURE_FIELDS = frozenset({"orientation", "biomarker_units", "assay", "fasting"})


@dataclass(frozen=True)
class EndpointSpec:
    """One survival endpoint and its follow-up time unit.

    ``name`` defines the paired metadata columns ``<name>_time`` and
    ``<name>_event``. ``unit`` is days, months, or years.
    """

    name: str
    unit: EndpointUnit


@dataclass(frozen=True)
class EnvironmentSpec:
    """Argv lists for a clock environment command and its readiness check."""

    command: tuple[str, ...]
    readiness_command: tuple[str, ...]


@dataclass(frozen=True)
class DNAmFeatureSpec:
    """Layout and array platform of a sample-by-CpG DNAm matrix."""

    orientation: Literal["sample_by_cpg"]
    platform: str


@dataclass(frozen=True)
class TranscriptomicFeatureSpec:
    """Layout, identifiers and preprocessing history of a feature-by-sample expression matrix."""

    orientation: Literal["feature_by_sample"]
    feature_id_column: str
    feature_id_type: str
    platform: str
    scale: ExpressionScale
    normalization: str
    preprocessing: str
    duplicate_feature_aggregation: str


@dataclass(frozen=True)
class PhenotypicFeatureSpec:
    """Layout, biomarker units and assay details of a sample-by-biomarker table."""

    orientation: Literal["sample_by_biomarker"]
    biomarker_units: Mapping[str, str]
    assay: str
    fasting: str


FeatureSpec: TypeAlias = DNAmFeatureSpec | TranscriptomicFeatureSpec | PhenotypicFeatureSpec


@dataclass(frozen=True)
class IntakeManifest:
    """Validated local configuration for one sensitive cohort intake.

    The four paths are absolute and resolved. Each lies outside the repository
    or beneath its ignored ``data/collaborator_intake`` tree. Source identifier
    columns, paths and commands stay local, and :func:`safe_export_manifest`
    leaves them out.
    """

    safe_cohort_id: str
    modality: Modality
    metadata: Path
    features: Path
    source_id_column: str
    primary_endpoint: str
    endpoints: Mapping[str, EndpointSpec]
    work_dir: Path
    export_dir: Path
    environments: Mapping[str, EnvironmentSpec]
    scientific_limitations: Mapping[str, str]
    feature_spec: FeatureSpec


# This differs from hrgaming.configuration._reject_unknown_keys on purpose. Converting
# the keys to strings before sorting means unknown top-level keys of mixed types, such
# as a string and an integer, still raise ValueError and not TypeError.
def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], *, context: str
) -> None:
    unknown = sorted(str(key) for key in set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unknown key(s): {unknown}")


def _require_mapping(value: object, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context} keys must be strings")
    return cast("dict[str, Any]", value)


def _require_nonempty_string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _require_endpoint_name(value: object, *, context: str) -> str:
    name = _require_nonempty_string(value, context=context)
    if _ENDPOINT_NAME.fullmatch(name) is None:
        raise ValueError(
            f"{context} must match [A-Za-z][A-Za-z0-9_]{{0,63}} "
            "(1-64 letters, digits, or underscores, starting with a letter)"
        )
    return name


def _resolve_local_path(value: object, *, manifest_dir: Path, context: str) -> Path:
    raw_path = Path(_require_nonempty_string(value, context=context)).expanduser()
    resolved = (raw_path if raw_path.is_absolute() else manifest_dir / raw_path).resolve()
    repository_root = ROOT.resolve()
    if resolved.is_relative_to(repository_root) and not resolved.is_relative_to(
        _SAFE_REPOSITORY_ROOT
    ):
        raise ValueError(
            f"{context} resolves to unsafe repository path {resolved}; local intake paths "
            "inside the repository must be beneath data/collaborator_intake"
        )
    return resolved


def _load_endpoints(value: object) -> Mapping[str, EndpointSpec]:
    if not isinstance(value, list) or not value:
        raise ValueError("manifest endpoints must be a non-empty list")
    endpoints: dict[str, EndpointSpec] = {}
    for index, raw_endpoint in enumerate(value):
        context = f"manifest endpoint {index}"
        endpoint = _require_mapping(raw_endpoint, context=context)
        _reject_unknown_keys(endpoint, _ENDPOINT_FIELDS, context=context)
        _require_keys(endpoint, _ENDPOINT_FIELDS, context=context)
        name = _require_endpoint_name(endpoint["name"], context=f"{context} name")
        raw_unit = endpoint["unit"]
        if not isinstance(raw_unit, str) or raw_unit not in _ENDPOINT_UNITS:
            raise ValueError(
                f"{context} unit must be one of {sorted(_ENDPOINT_UNITS)}, got {raw_unit!r}"
            )
        if name in endpoints:
            raise ValueError(f"duplicate endpoint name {name!r}")
        endpoints[name] = EndpointSpec(name=name, unit=cast("EndpointUnit", raw_unit))
    return MappingProxyType(endpoints)


def _load_argv(value: object, *, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a non-empty argv list")
    if any(not isinstance(argument, str) or not argument for argument in value):
        raise ValueError(f"{context} arguments must be non-empty strings")
    return tuple(cast("list[str]", value))


def _load_environments(value: object) -> Mapping[str, EnvironmentSpec]:
    raw_environments = _require_mapping(value, context="manifest environments")
    if not raw_environments:
        raise ValueError("manifest environments must be a non-empty mapping")
    environments: dict[str, EnvironmentSpec] = {}
    for name, raw_environment in raw_environments.items():
        _require_nonempty_string(name, context="environment name")
        context = f"manifest environment {name!r}"
        environment = _require_mapping(raw_environment, context=context)
        _reject_unknown_keys(environment, _ENVIRONMENT_FIELDS, context=context)
        _require_keys(environment, _ENVIRONMENT_FIELDS, context=context)
        environments[name] = EnvironmentSpec(
            command=_load_argv(environment["command"], context=f"{context} command"),
            readiness_command=_load_argv(
                environment["readiness_command"], context=f"{context} readiness_command"
            ),
        )
    return MappingProxyType(environments)


def _load_scientific_limitations(value: object) -> Mapping[str, str]:
    raw_limitations = _require_mapping(value, context="manifest scientific_limitations")
    limitations: dict[str, str] = {}
    for clock, reason in raw_limitations.items():
        limitations[_require_nonempty_string(clock, context="limitation clock")] = (
            _require_nonempty_string(reason, context=f"limitation reason for {clock!r}")
        )
    return MappingProxyType(limitations)


def _require_literal(value: object, expected: str, *, context: str) -> str:
    if value != expected:
        raise ValueError(f"{context} must be {expected!r}, got {value!r}")
    return expected


def _load_feature_spec(value: object, *, modality: Modality) -> FeatureSpec:
    raw = _require_mapping(value, context="manifest feature_spec")
    if modality == "dnam":
        _reject_unknown_keys(raw, _DNAM_FEATURE_FIELDS, context="manifest feature_spec")
        _require_keys(raw, _DNAM_FEATURE_FIELDS, context="manifest feature_spec")
        _require_literal(raw["orientation"], "sample_by_cpg", context="feature_spec orientation")
        return DNAmFeatureSpec(
            orientation="sample_by_cpg",
            platform=_require_nonempty_string(raw["platform"], context="feature_spec platform"),
        )
    if modality == "transcriptomic":
        _reject_unknown_keys(raw, _TRANSCRIPTOMIC_FEATURE_FIELDS, context="manifest feature_spec")
        _require_keys(raw, _TRANSCRIPTOMIC_FEATURE_FIELDS, context="manifest feature_spec")
        _require_literal(
            raw["orientation"], "feature_by_sample", context="feature_spec orientation"
        )
        scale = raw["scale"]
        if not isinstance(scale, str) or scale not in {"linear", "logged"}:
            raise ValueError("feature_spec scale must be 'linear' or 'logged'")
        return TranscriptomicFeatureSpec(
            orientation="feature_by_sample",
            feature_id_column=_require_nonempty_string(
                raw["feature_id_column"], context="feature_spec feature_id_column"
            ),
            feature_id_type=_require_nonempty_string(
                raw["feature_id_type"], context="feature_spec feature_id_type"
            ),
            platform=_require_nonempty_string(raw["platform"], context="feature_spec platform"),
            scale=cast("ExpressionScale", scale),
            normalization=_require_nonempty_string(
                raw["normalization"], context="feature_spec normalization"
            ),
            preprocessing=_require_nonempty_string(
                raw["preprocessing"], context="feature_spec preprocessing"
            ),
            duplicate_feature_aggregation=_require_nonempty_string(
                raw["duplicate_feature_aggregation"],
                context="feature_spec duplicate_feature_aggregation",
            ),
        )

    _reject_unknown_keys(raw, _PHENOTYPIC_FEATURE_FIELDS, context="manifest feature_spec")
    _require_keys(raw, _PHENOTYPIC_FEATURE_FIELDS, context="manifest feature_spec")
    _require_literal(raw["orientation"], "sample_by_biomarker", context="feature_spec orientation")
    raw_units = _require_mapping(raw["biomarker_units"], context="feature_spec biomarker_units")
    if not raw_units:
        raise ValueError("feature_spec biomarker_units must be non-empty")
    units = {
        _require_nonempty_string(name, context="biomarker name"): _require_nonempty_string(
            unit, context=f"unit for biomarker {name!r}"
        )
        for name, unit in raw_units.items()
    }
    return PhenotypicFeatureSpec(
        orientation="sample_by_biomarker",
        biomarker_units=MappingProxyType(units),
        assay=_require_nonempty_string(raw["assay"], context="feature_spec assay"),
        fasting=_require_nonempty_string(raw["fasting"], context="feature_spec fasting"),
    )


def validate_source_id_column(source_id_column: str, endpoints: Mapping[str, EndpointSpec]) -> None:
    """Reject a source identifier column name that collides with age or an endpoint column."""
    reserved = {
        "age",
        *(column for endpoint in endpoints for column in (f"{endpoint}_time", f"{endpoint}_event")),
    }
    if source_id_column in reserved:
        raise ValueError(
            f"source_id_column {source_id_column!r} collides with the required metadata "
            "age or endpoint columns; choose a distinct source identifier column"
        )


def load_intake_manifest(path: Path | str) -> IntakeManifest:
    """Load and strictly validate one local collaborator intake manifest.

    The loader resolves relative paths against the manifest's directory. It
    rejects any path inside the repository that is not beneath the ignored
    ``data/collaborator_intake`` tree.

    Raises:
        ValueError: If the YAML has duplicate or unknown fields, invalid types
            or values, incoherent endpoints, or unsafe repository-local paths.
    """
    manifest_path = Path(path).expanduser().resolve()
    root = _load_yaml_root(manifest_path)
    _reject_unknown_keys(root, _TOP_LEVEL_FIELDS, context="intake manifest")
    _require_keys(root, _TOP_LEVEL_FIELDS, context="intake manifest")

    safe_cohort_id = _require_nonempty_string(root["safe_cohort_id"], context="safe_cohort_id")
    if _SAFE_COHORT_ID.fullmatch(safe_cohort_id) is None:
        raise ValueError(
            "safe_cohort_id must match [a-z][a-z0-9_]{2,63} "
            "(3-64 lowercase letters, digits, or underscores)"
        )

    raw_modality = root["modality"]
    if not isinstance(raw_modality, str) or raw_modality not in _SUPPORTED_MODALITIES:
        raise ValueError(
            f"modality must be one of {sorted(_SUPPORTED_MODALITIES)}, got {raw_modality!r}"
        )

    endpoints = _load_endpoints(root["endpoints"])
    primary_endpoint = _require_endpoint_name(root["primary_endpoint"], context="primary_endpoint")
    if primary_endpoint not in endpoints:
        raise ValueError(f"primary_endpoint {primary_endpoint!r} is not declared in endpoints")
    source_id_column = _require_nonempty_string(
        root["source_id_column"], context="source_id_column"
    )
    validate_source_id_column(source_id_column, endpoints)

    manifest_dir = manifest_path.parent
    modality = cast("Modality", raw_modality)
    return IntakeManifest(
        safe_cohort_id=safe_cohort_id,
        modality=modality,
        metadata=_resolve_local_path(
            root["metadata"], manifest_dir=manifest_dir, context="metadata"
        ),
        features=_resolve_local_path(
            root["features"], manifest_dir=manifest_dir, context="features"
        ),
        source_id_column=source_id_column,
        primary_endpoint=primary_endpoint,
        endpoints=endpoints,
        work_dir=_resolve_local_path(
            root["work_dir"], manifest_dir=manifest_dir, context="work_dir"
        ),
        export_dir=_resolve_local_path(
            root["export_dir"], manifest_dir=manifest_dir, context="export_dir"
        ),
        environments=_load_environments(root["environments"]),
        scientific_limitations=_load_scientific_limitations(root["scientific_limitations"]),
        feature_spec=_load_feature_spec(root["feature_spec"], modality=modality),
    )


def _safe_export_text(value: str, *, context: str, source_id_column: str) -> str:
    if _SAFE_EXPORT_TEXT.fullmatch(value) is None:
        raise ValueError(
            f"{context} must be safe export text without paths, controls, or unsupported symbols"
        )
    source_token = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(source_id_column)}(?![A-Za-z0-9_])")
    if source_token.search(value):
        raise ValueError(f"{context} must not contain the local source_id_column")
    return value


def _safe_feature_spec(manifest: IntakeManifest) -> dict[str, object]:
    spec = manifest.feature_spec

    def safe_text(value: str, context: str) -> str:
        return _safe_export_text(value, context=context, source_id_column=manifest.source_id_column)

    if manifest.modality == "dnam" and isinstance(spec, DNAmFeatureSpec):
        return {
            "orientation": spec.orientation,
            "platform": safe_text(spec.platform, "feature_spec platform"),
        }
    if manifest.modality == "transcriptomic" and isinstance(spec, TranscriptomicFeatureSpec):
        return {
            "orientation": spec.orientation,
            "feature_id_column": safe_text(
                spec.feature_id_column, "feature_spec feature_id_column"
            ),
            "feature_id_type": safe_text(spec.feature_id_type, "feature_spec feature_id_type"),
            "platform": safe_text(spec.platform, "feature_spec platform"),
            "scale": spec.scale,
            "normalization": safe_text(spec.normalization, "feature_spec normalization"),
            "preprocessing": safe_text(spec.preprocessing, "feature_spec preprocessing"),
            "duplicate_feature_aggregation": safe_text(
                spec.duplicate_feature_aggregation,
                "feature_spec duplicate_feature_aggregation",
            ),
        }
    if manifest.modality == "phenotypic" and isinstance(spec, PhenotypicFeatureSpec):
        units: dict[str, str] = {}
        for biomarker, unit in spec.biomarker_units.items():
            safe_biomarker = safe_text(biomarker, "feature_spec biomarker name")
            if _SAFE_EXPORT_UNIT.fullmatch(unit) is None:
                raise ValueError(f"unit for biomarker {biomarker!r} must be a safe scientific unit")
            units[safe_biomarker] = unit
        return {
            "orientation": spec.orientation,
            "biomarker_units": units,
            "assay": safe_text(spec.assay, "feature_spec assay"),
            "fasting": safe_text(spec.fasting, "feature_spec fasting"),
        }
    raise ValueError(f"feature_spec type does not match declared modality {manifest.modality!r}")


def safe_export_manifest(manifest: IntakeManifest) -> dict[str, object]:
    """Return the manifest fields approved for transfer as a YAML-serializable mapping.

    The mapping holds the cohort ID, modality, endpoints and feature spec. It
    leaves out local paths, the source identifier column, environment commands
    and scientific limitations.
    """
    return {
        "safe_cohort_id": manifest.safe_cohort_id,
        "modality": manifest.modality,
        "primary_endpoint": manifest.primary_endpoint,
        "endpoints": [
            {"name": endpoint.name, "unit": endpoint.unit}
            for endpoint in manifest.endpoints.values()
        ],
        "feature_spec": _safe_feature_spec(manifest),
    }
