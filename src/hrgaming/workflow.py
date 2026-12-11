"""Configuration authentication shared by Snakemake rules and package producers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from jsonschema import Draft202012Validator

from hrgaming.configuration import (
    ANALYSIS_CONCERNS,
    _build_cox_fit,
    _load_yaml_root,
    _validate_closed_schema,
    _yaml_mapping,
    analysis_from_values,
    concern_file_paths,
    validate_workflow_configuration,
)
from hrgaming.data_contracts import datasets_from_values
from hrgaming.io import publish_bytes
from hrgaming.paths import ROOT
from hrgaming.producer_provenance import build_producer_context
from hrgaming.stage_provenance import InputIdentity, StageBoundary, StageContext

PERMITTED_ENVIRONMENT_INPUTS = (
    "HRGAMING_ROOT",
    "NATURE_FIGURE_VALIDATOR",
    "CUDA_VISIBLE_DEVICES",
    "HF_TOKEN",
)


def canonical_json(value: object) -> str:
    """Serialize explicit rule parameters without NaN or lossy scalar coercion."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _configuration_bytes(analysis_directory: Path, datasets_path: Path) -> dict[str, bytes]:
    """Read every configuration file once, keyed by its repository-relative identifier."""
    payloads = {
        f"config/analysis/{path.name}": path.read_bytes()
        for path in concern_file_paths(analysis_directory)
    }
    payloads["config/datasets.yaml"] = Path(datasets_path).read_bytes()
    return payloads


def configuration_manifest_document(
    analysis_directory: Path, datasets_path: Path
) -> dict[str, Any]:
    """Return the configuration manifest document for the current configuration files.

    This is the document :func:`write_configuration_manifest` publishes; heavy
    rules record it in their provenance without depending on the manifest file.
    """
    return _manifest_document_and_values(analysis_directory, datasets_path)[0]


def _manifest_document_and_values(
    analysis_directory: Path, datasets_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the manifest document and the versioned values it authenticates."""
    analysis_directory, datasets_path = Path(analysis_directory), Path(datasets_path)
    before = _configuration_bytes(analysis_directory, datasets_path)
    effective = {
        name: section
        for path in concern_file_paths(analysis_directory)
        for name, section in _load_yaml_root(path).items()
    }
    analysis = validate_workflow_configuration(effective, analysis_directory, datasets_path)
    datasets = _load_yaml_root(datasets_path)
    if before != _configuration_bytes(analysis_directory, datasets_path):
        raise ValueError("configuration changed while building its manifest")
    if dict(analysis.source_files) != {
        identifier: hashlib.sha256(payload).hexdigest()
        for identifier, payload in before.items()
        if identifier.startswith("config/analysis/")
    }:
        raise ValueError("analysis values are detached from their source bytes")
    document = {
        "schema_version": 1,
        "sources": {
            "analysis": {
                "identifier": "config/analysis",
                "files": dict(analysis.source_files),
                "canonical_values_sha256": analysis.effective_sha256,
                "values": json.loads(analysis.canonical_json()),
            },
            "datasets": {
                "identifier": "config/datasets.yaml",
                "sha256": hashlib.sha256(before["config/datasets.yaml"]).hexdigest(),
                "canonical_values_sha256": hashlib.sha256(
                    canonical_json(datasets).encode()
                ).hexdigest(),
                "values": datasets,
            },
        },
        "computed": {
            "effective_analysis_sha256": analysis.effective_sha256,
            "weak_identification_precision": analysis.cox_fit.weak_identification_precision,
        },
        "environment": [
            {"name": name, "present": name in os.environ} for name in PERMITTED_ENVIRONMENT_INPUTS
        ],
    }
    authenticate_configuration_manifest(document, consumed=effective)
    return document, effective


def write_configuration_manifest(
    destination: Path, analysis_directory: Path, datasets_path: Path
) -> None:
    """Publish authenticated versioned values, computed values and redacted presence."""
    document, effective = _manifest_document_and_values(analysis_directory, datasets_path)
    payload = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    # Reopen the exact bytes before entering the shared rollback-safe publication boundary.
    authenticate_configuration_manifest(json.loads(payload), consumed=effective)
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes({destination: payload})


def authenticate_configuration_manifest(
    document: Mapping[str, Any],
    *,
    consumed: Mapping[str, object],
    historical_commit: str | None = None,
    precomputed_addition: bool = False,
) -> Mapping[str, Any]:
    """Bind explicitly declared rule parameters to their validated manifest values.

    ``precomputed_addition`` is set only by :func:`validate_recorded_configuration` for a
    report :func:`precomputed_addition_record` identified as authorized.
    """
    if set(document) != {"schema_version", "sources", "computed", "environment"}:
        raise ValueError("configuration manifest has missing or unknown fields")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("configuration manifest version is unsupported")
    sources = document["sources"]
    if not isinstance(sources, dict) or set(sources) != {"analysis", "datasets"}:
        raise ValueError("configuration manifest must authenticate both registries")
    expected_sources = {
        "analysis": ("config/analysis", "files"),
        "datasets": ("config/datasets.yaml", "sha256"),
    }
    for name, source in sources.items():
        identifier, identity_field = expected_sources[name]
        source_fields = {"identifier", identity_field, "canonical_values_sha256", "values"}
        if not isinstance(source, dict) or set(source) != source_fields:
            raise ValueError("configuration manifest source fields are invalid")
        if source["identifier"] != identifier:
            raise ValueError("configuration manifest source identity is invalid")
        digests = (
            list(source["files"].values())
            if name == "analysis" and isinstance(source["files"], dict)
            else [source[identity_field]]
        )
        if any(
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            for digest in digests
        ):
            raise ValueError("configuration manifest source hash is invalid")
        value_digest = source["canonical_values_sha256"]
        if value_digest != hashlib.sha256(canonical_json(source["values"]).encode()).hexdigest():
            raise ValueError("configuration manifest canonical values hash is detached")
    values = sources["analysis"]["values"]
    computed = document["computed"]
    if not isinstance(values, dict) or not isinstance(computed, dict):
        raise ValueError("configuration manifest values are invalid")
    if set(computed) != {"effective_analysis_sha256", "weak_identification_precision"}:
        raise ValueError("configuration manifest computed fields are invalid")
    value_hash = hashlib.sha256(canonical_json(values).encode()).hexdigest()
    if computed["effective_analysis_sha256"] != value_hash:
        raise ValueError("configuration manifest hash is detached from its values")
    if precomputed_addition:
        if historical_commit not in {_TCGA_NORMAL_COMMIT, _PYAGING_UPGRADE_COMMIT}:
            raise ValueError(f"{PRECOMPUTED_ADDITION} exception requires an authorized commit")
        if not predates_precomputed(values):
            raise ValueError(f"{PRECOMPUTED_ADDITION} exception requires a predating snapshot")
        precision = _authenticate_precomputed_addition(
            values, sources["analysis"]["files"], historical_commit
        )
    elif historical_commit is None or set(values) == set(ANALYSIS_CONCERNS):
        analysis = analysis_from_values(values, source_files=sources["analysis"]["files"])
        precision = analysis.cox_fit.weak_identification_precision
    else:
        precision = _authenticate_historical_analysis(
            values, sources["analysis"]["files"], historical_commit
        )
    _validate_closed_schema(sources["datasets"]["values"], "datasets")
    datasets_from_values(sources["datasets"]["values"], registry_path=ROOT / "config/datasets.yaml")
    if canonical_json(computed["weak_identification_precision"]) != canonical_json(precision):
        raise ValueError("configuration manifest computed precision differs from its fit ladder")
    environment = document["environment"]
    if not isinstance(environment, list) or any(
        not isinstance(item, dict)
        or set(item) != {"name", "present"}
        or type(item["present"]) is not bool
        for item in environment
    ):
        raise ValueError("configuration manifest must record environment presence only")
    if [item["name"] for item in environment] != list(PERMITTED_ENVIRONMENT_INPUTS):
        raise ValueError("configuration manifest environment names are invalid")
    _require_consumed_values(values, consumed, "analysis")
    return document


def _historical_git_environment() -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update({"GIT_GRAFT_FILE": os.devnull, "GIT_NO_REPLACE_OBJECTS": "1"})
    return environment


def _historical_git_inventory(commit: str, directory: str) -> set[str]:
    """Return every file path under ``directory`` at ``commit`` (empty if unavailable)."""
    result = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", directory],
        cwd=ROOT,
        capture_output=True,
        check=False,
        env=_historical_git_environment(),
    )
    if result.returncode:
        raise ValueError(f"historical configuration commit is unavailable: {commit}")
    return set(result.stdout.decode().splitlines())


def _historical_git_bytes(commit: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        env=_historical_git_environment(),
    )
    if result.returncode:
        raise ValueError(f"historical configuration commit/source is unavailable: {path}")
    return result.stdout


_HISTORICAL_CONCERNS = frozenset(ANALYSIS_CONCERNS) - {"known_hr_simulation", "tcga_normal"}
"""Concerns of the one supported older record, which predates the two subtracted here."""


def _authenticate_historical_analysis(
    values: Mapping[str, Any],
    source_files: Mapping[str, str],
    commit: str,
    *,
    concerns: frozenset[str] = _HISTORICAL_CONCERNS,
) -> float:
    """Bind the supported recorded schema to exact producer-commit sources and schemas."""
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("historical configuration requires an exact producer commit")
    if set(values) != concerns or set(source_files) != {
        f"config/analysis/{name}.yaml" for name in concerns
    }:
        raise ValueError("historical configuration concern inventory is unsupported")
    if _historical_git_inventory(commit, "config/analysis") != set(source_files):
        raise ValueError("historical configuration commit/source inventory differs")
    for name in sorted(concerns):
        identifier = f"config/analysis/{name}.yaml"
        payload = _historical_git_bytes(commit, identifier)
        if hashlib.sha256(payload).hexdigest() != source_files[identifier]:
            raise ValueError(f"historical configuration source hash differs: {identifier}")
        source = _yaml_mapping(payload, identifier)
        if set(source) != {name} or canonical_json(source[name]) != canonical_json(values[name]):
            raise ValueError(f"historical configuration values differ from source: {identifier}")
        schema_path = f"workflow/schemas/analysis/{name}.schema.yaml"
        schema = _yaml_mapping(_historical_git_bytes(commit, schema_path), schema_path)
        Draft202012Validator.check_schema(schema)
        errors = list(Draft202012Validator(schema).iter_errors(source))
        if errors:
            raise ValueError(f"historical configuration schema {name}: {errors[0].message}")
    return _build_cox_fit(values["cox_fit"]).weak_identification_precision


# Named exception PRECOMPUTED_ADDITION. It covers exactly the twelve heavy provenance record files
# named below, which were written before ``pyaging.precomputed`` existed: the TCGA-NORMAL
# acquisition, cohort and RNA-matrix records (commit 6b41d5c3) and the nine Stage 03 pyaging,
# CpGPT-proxy and CpGPT-repeatability records (commit 2c445840). Each is pinned by the SHA-256 of
# its canonical content (``canonical_json`` of the whole record), so an altered copy (another stage,
# commit, input, output, source hash or value) is a different record and falls outside the
# exception. A pinned record's snapshot then authenticates against its producing commit in the same
# way as the historical concern inventory above, and only if adding the current ``precomputed``
# section and its precomputed-only clocks makes it valid under the current validator. Its consumed
# ``pyaging`` section must equal the current one without those additions. Every other record or
# difference fails.
PRECOMPUTED_ADDITION = "pyaging.precomputed"
_TCGA_NORMAL_COMMIT = "6b41d5c3627cf8bec80c626f68ee98e72fb5e22b"
_PYAGING_UPGRADE_COMMIT = "2c445840bb123826bf3e56e955fe9f0f9b5c496a"
PRECOMPUTED_ADDITION_RECORDS: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "650c82f7eaff3349cc3f6376687440e81761edc5ab195efbe336af9964bbab9a": (
            "01.acquire",
            "TCGA-NORMAL",
            _TCGA_NORMAL_COMMIT,
        ),
        "4437b19742f6e145d55b6528fb19c63c872e22429bd47ce010e096385e6fe13c": (
            "01.build_cohort",
            "TCGA-NORMAL",
            _TCGA_NORMAL_COMMIT,
        ),
        "ab43c6d3e5217f7a152b8f87802b890bcf502aec3b3b582fc55938599632bc4b": (
            "02.build_rna_counts",
            "TCGA-NORMAL",
            _TCGA_NORMAL_COMMIT,
        ),
        "eb3627ddbdfeae599a7502aed6b68da6fa98f0afb3c6854ae9173ce6e1eecb0d": (
            "03.cpgpt_repeatability",
            "GSE224218",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "4ce78faa07b4b9ae77365117df114a7ae54c6335c7c5290e071875cef53993d9": (
            "03.score_cpgpt_proxies",
            "GSE224218",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "bb51374057a53cf096d1df2079d3c2e664be7082b0791885423f1fc1ca58447c": (
            "03.score_cpgpt_proxies",
            "TCGA-SKCM",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "65c60335e4d37f456e412b3324a021a132816132c06245c60726375012132a9b": (
            "03.score_pyaging_bloodchem",
            "NHANES_III",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "50524079a03a9d0175627f7b5a088a92295848d4e66fa6731974ae17ce0eae51": (
            "03.score_pyaging_bloodchem",
            "NHANES_IV",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "7a3a3eafb07914cc3d77163286f29c35df98e570b08b45e7e1e1c00aa47e33ed": (
            "03.score_pyaging_dnam",
            "GSE224218",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "94a6bb1943e7cb45700fc7246d0f37888837f3efa20b0ee8f822b97117ce9a68": (
            "03.score_pyaging_dnam",
            "TCGA-SKCM",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "61b3b327886ea3671fbbd88381afcdfc18812fe68bc5bc56986fae079d720328": (
            "03.score_pyaging_proteomic",
            "MGH_COVID19",
            _PYAGING_UPGRADE_COMMIT,
        ),
        "b68eb9c38649fc5ced6d761e619d1e5cf7d74c9c74a5e9d7ab9cd7ed66b27a4f": (
            "03.score_pyaging_transcriptomic",
            "TCGA-NORMAL",
            _PYAGING_UPGRADE_COMMIT,
        ),
    }
)
"""Canonical-content SHA-256 of each authorized record, with its (stage, dataset, commit)."""


def record_content_sha256(stage_report: Mapping[str, Any]) -> str:
    """Return the SHA-256 of a record's canonical JSON (independent of key order and spacing)."""
    return hashlib.sha256(canonical_json(stage_report).encode("utf-8")).hexdigest()


def precomputed_addition_record(stage_report: Mapping[str, Any]) -> bool:
    """Return whether a stage report is one of the twelve authorized exception records.

    A report whose snapshot does not fall in the exception's scope returns ``False``.

    Raises:
        ValueError: If the snapshot falls in the scope but the report is not, byte for
            byte in canonical form, one of the pinned records.
    """
    snapshot = stage_report.get("configuration_snapshot")
    manifest = snapshot.get("manifest") if isinstance(snapshot, Mapping) else None
    values = (
        manifest.get("sources", {}).get("analysis", {}).get("values", {})
        if isinstance(manifest, Mapping)
        else {}
    )
    if not isinstance(values, Mapping) or not predates_precomputed(values):
        return False
    labels = PRECOMPUTED_ADDITION_RECORDS.get(record_content_sha256(stage_report))
    if labels is None or (
        stage_report.get("stage_identifier"),
        stage_report.get("producing_git_commit"),
    ) != (labels[0], labels[2]):
        raise ValueError(
            f"{PRECOMPUTED_ADDITION} exception refused: the record is not one of the "
            "authorized records"
        )
    return True


def expected_consumed_configuration(
    stage_report: Mapping[str, Any], current_consumed: Mapping[str, object]
) -> Mapping[str, object]:
    """Return the consumed settings a recorded report must equal exactly.

    For an authorized ``PRECOMPUTED_ADDITION`` record this is the current consumed
    configuration without the addition (an addition-only comparison, as for the SKCM
    proteomic modality); for every other report it is the current one unchanged.
    """
    pyaging = current_consumed.get("pyaging")
    if (
        not precomputed_addition_record(stage_report)
        or not isinstance(pyaging, Mapping)
        or "precomputed" not in pyaging
    ):
        return current_consumed
    return {**current_consumed, "pyaging": _without_precomputed_addition(pyaging)}


def _current_pyaging() -> Mapping[str, Any]:
    """Return the current versioned ``pyaging`` values (``config/analysis/pyaging.yaml``)."""
    return _load_yaml_root(ROOT / "config/analysis/pyaging.yaml")["pyaging"]


def _precomputed_only_clocks(pyaging: Mapping[str, Any]) -> frozenset[str]:
    """Return the clocks named only by ``precomputed`` (no pyaging model)."""
    named = {
        score["clock"]
        for entry in pyaging.get("precomputed", {}).values()
        for score in entry["scores"]
    }
    return frozenset(clock for clock in named if pyaging["clocks"][clock]["pyaging_name"] is None)


def predates_precomputed(values: Mapping[str, Any]) -> bool:
    """Return whether recorded values fall in the ``PRECOMPUTED_ADDITION`` scope.

    The scope is the complete current concern inventory with a ``pyaging`` section that
    lacks ``precomputed``; the older historical inventory is not part of it.
    """
    pyaging = values.get("pyaging")
    return (
        set(values) == set(ANALYSIS_CONCERNS)
        and isinstance(pyaging, Mapping)
        and "precomputed" not in pyaging
    )


def _without_precomputed_addition(pyaging: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``pyaging`` values without the precomputed section and its own clocks."""
    stripped = json.loads(canonical_json(pyaging))
    only = _precomputed_only_clocks(stripped)
    stripped.pop("precomputed", None)
    stripped["clocks"] = {
        name: clock for name, clock in stripped["clocks"].items() if name not in only
    }
    return stripped


def _authenticate_precomputed_addition(
    values: Mapping[str, Any], source_files: Mapping[str, str], commit: str
) -> float:
    """Authenticate a snapshot that differs from the current schema only by the addition."""
    precision = _authenticate_historical_analysis(
        values, source_files, commit, concerns=frozenset(ANALYSIS_CONCERNS)
    )
    current = _current_pyaging()
    only = _precomputed_only_clocks(current)
    recorded = values["pyaging"]
    if not isinstance(recorded, Mapping) or set(recorded.get("clocks", {})) & only:
        raise ValueError(f"{PRECOMPUTED_ADDITION} exception: recorded clocks overlap the addition")
    supplemented = json.loads(canonical_json(values))
    supplemented["pyaging"]["precomputed"] = current["precomputed"]
    supplemented["pyaging"]["clocks"].update({name: current["clocks"][name] for name in only})
    try:
        analysis_from_values(supplemented, source_files=source_files)
    except ValueError as error:
        raise ValueError(
            f"{PRECOMPUTED_ADDITION} exception: the snapshot differs from the current schema "
            f"by more than the addition: {error}"
        ) from error
    return precision


def _require_consumed_values(
    recorded: Mapping[str, Any], consumed: Mapping[str, object], location: str
) -> None:
    """Match every declared leaf without making unrelated settings dependencies."""
    for field, expected in consumed.items():
        key = f"{location}.{field}"
        if field not in recorded:
            raise ValueError(f"rule parameter {key!r} is missing from configuration manifest")
        actual = recorded[field]
        if isinstance(expected, Mapping) and isinstance(actual, Mapping):
            _require_consumed_values(actual, cast(Mapping[str, object], expected), key)
        elif canonical_json(actual) != canonical_json(expected):
            raise ValueError(f"rule parameter {key!r} differs from configuration manifest")


def read_configuration_manifest(path: Path, *, consumed: Mapping[str, object]) -> Mapping[str, Any]:
    """Read an existing manifest before a result producer can execute."""
    document = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique_json_object)
    if not isinstance(document, dict):
        raise ValueError("configuration manifest must be an object")
    return authenticate_configuration_manifest(document, consumed=consumed)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate configuration manifest key: {key}")
        result[key] = value
    return result


def build_workflow_context(
    stage_identifier: str,
    *,
    manifest_path: Path,
    consumed: Mapping[str, object],
    inputs: Iterable[Path],
    implementation_sources: Iterable[Path],
    root: Path,
    input_identities: Iterable[InputIdentity] = (),
    package_names: Iterable[str] = ("hrgaming",),
    seed: int | None = None,
    randomness_scope: str = "deterministic",
    boundaries: Iterable[StageBoundary] = (),
) -> StageContext:
    """Bind a producer to explicit params and the exact authenticated configuration."""
    document = read_configuration_manifest(manifest_path, consumed=consumed)
    root = Path(root).resolve(strict=True)
    source = document["sources"]["analysis"]
    recorded_files: dict[str, tuple[str, object]] = {}
    for identifier, digest in source["files"].items():
        concern = Path(identifier).stem
        recorded_files[identifier] = (digest, {concern: source["values"][concern]})
    datasets = document["sources"]["datasets"]
    recorded_files[datasets["identifier"]] = (datasets["sha256"], datasets["values"])
    for identifier, (digest, values) in recorded_files.items():
        path = root / identifier
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"configuration manifest source changed: {identifier}")
        if canonical_json(_load_yaml_root(path)) != canonical_json(values):
            raise ValueError(f"configuration manifest source values differ: {identifier}")
    analysis = analysis_from_values(source["values"], source_files=source["files"])
    context = build_producer_context(
        stage_identifier,
        analysis,
        inputs=(*inputs, manifest_path, root / "config/datasets.yaml"),
        implementation_sources=implementation_sources,
        input_identities=input_identities,
        package_names=package_names,
        seed=seed,
        randomness_scope=randomness_scope,
        boundaries=boundaries,
        root=root,
    )
    return replace(
        context,
        configuration_snapshot={"manifest": document, "consumed": dict(consumed)},
    )


def validate_recorded_configuration(
    stage_report: Mapping[str, Any], *, current_consumed: Mapping[str, object]
) -> None:
    """Authenticate historical full configuration while comparing only consumed settings."""
    snapshot = stage_report.get("configuration_snapshot")
    if not isinstance(snapshot, dict) or set(snapshot) != {"manifest", "consumed"}:
        raise ValueError("stage report requires a complete configuration snapshot")
    recorded = snapshot["consumed"]
    authorized = precomputed_addition_record(stage_report)
    expected = expected_consumed_configuration(stage_report, current_consumed)
    if canonical_json(recorded) != canonical_json(expected):
        raise ValueError("stage report consumed configuration differs from current rule params")
    commit = stage_report.get("producing_git_commit")
    manifest = authenticate_configuration_manifest(
        snapshot["manifest"],
        consumed=recorded,
        historical_commit=commit if isinstance(commit, str) else "",
        precomputed_addition=authorized,
    )
    inputs = stage_report.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("stage report requires configuration input identities")

    def recorded_input(identifier: str) -> Mapping[str, Any]:
        matches = [
            item
            for item in inputs
            if isinstance(item, dict) and item.get("identifier") == identifier
        ]
        if len(matches) != 1:
            raise ValueError(f"stage report requires one {identifier} input identity")
        return matches[0]

    for identifier, digest in manifest["sources"]["analysis"]["files"].items():
        if recorded_input(identifier).get("sha256") != digest:
            raise ValueError("stage report analysis input identity differs from its snapshot")
    manifest_input = recorded_input("results/reports/configuration_manifest.json")
    payload = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if manifest_input.get("sha256") != hashlib.sha256(payload).hexdigest() or manifest_input.get(
        "size_bytes"
    ) != len(payload):
        raise ValueError("stage report manifest bytes differ from its input identity")
    expected = manifest["computed"]["effective_analysis_sha256"]
    if (
        any(
            stage_report.get(field) != expected
            for field in ("canonical_config_sha256", "effective_config_sha256")
        )
        or stage_report.get("override_ledger") != []
    ):
        raise ValueError("stage report configuration identity differs from its snapshot")
