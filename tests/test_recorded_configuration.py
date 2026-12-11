"""Tests for the PRECOMPUTED_ADDITION exception for heavy provenance records.

Twelve heavy record files predate the ``pyaging.precomputed`` field. The exception pins
each by the SHA-256 of its canonical content. A record authenticates against its producing
commit only if it is one of those twelve, unchanged, and the addition is its one difference
from the current schema. Every other record, and every altered copy of a pinned one, must fail.

Historical authentication reads analysis sources and their inventory at the producing
commit. The fixture-backed tests serve both from
``tests/fixtures/historical_analysis_sources.json`` and forbid any live Git call, so they
pass without history; the real-Git tests prove the fixture equals Git where history exists.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from typing import Any

import pytest
from conftest import requires_committed_results

from hrgaming import workflow
from hrgaming.configuration import load_analysis
from hrgaming.paths import ROOT
from hrgaming.tcga_skcm import verification as skcm_verification
from hrgaming.workflow import (
    PRECOMPUTED_ADDITION,
    PRECOMPUTED_ADDITION_RECORDS,
    authenticate_configuration_manifest,
    canonical_json,
    precomputed_addition_record,
    predates_precomputed,
    record_content_sha256,
    validate_recorded_configuration,
)

RECORDS = ROOT / "results/reports/provenance"
FIXTURE = ROOT / "tests/fixtures/historical_analysis_sources.json"
TCGA_NORMAL_COMMIT = "6b41d5c3627cf8bec80c626f68ee98e72fb5e22b"
PYAGING_UPGRADE_COMMIT = "2c445840bb123826bf3e56e955fe9f0f9b5c496a"
HISTORICAL_INVENTORY_COMMIT = "7041b337e888bce1859b2467bc9b00137dc34e2a"
IDENTICAL_CONFIGURATION_COMMIT = "f" * 40
"""A synthetic commit whose analysis sources are byte-identical to 2c445840's."""
NAMED_RECORDS = {
    "01_acquire_TCGA-NORMAL": ("01.acquire", "TCGA-NORMAL", TCGA_NORMAL_COMMIT),
    "01_build_cohort_TCGA-NORMAL": ("01.build_cohort", "TCGA-NORMAL", TCGA_NORMAL_COMMIT),
    "02_build_rna_counts_TCGA-NORMAL": ("02.build_rna_counts", "TCGA-NORMAL", TCGA_NORMAL_COMMIT),
    "03_cpgpt_repeatability_GSE224218": (
        "03.cpgpt_repeatability",
        "GSE224218",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_cpgpt_proxies_GSE224218": (
        "03.score_cpgpt_proxies",
        "GSE224218",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_cpgpt_proxies_TCGA-SKCM": (
        "03.score_cpgpt_proxies",
        "TCGA-SKCM",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_bloodchem_NHANES_III": (
        "03.score_pyaging_bloodchem",
        "NHANES_III",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_bloodchem_NHANES_IV": (
        "03.score_pyaging_bloodchem",
        "NHANES_IV",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_dnam_GSE224218": (
        "03.score_pyaging_dnam",
        "GSE224218",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_dnam_TCGA-SKCM": (
        "03.score_pyaging_dnam",
        "TCGA-SKCM",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_proteomic_MGH_COVID19": (
        "03.score_pyaging_proteomic",
        "MGH_COVID19",
        PYAGING_UPGRADE_COMMIT,
    ),
    "03_score_pyaging_transcriptomic_TCGA-NORMAL": (
        "03.score_pyaging_transcriptomic",
        "TCGA-NORMAL",
        PYAGING_UPGRADE_COMMIT,
    ),
}
PYAGING_RECORD = "03_score_pyaging_dnam_GSE224218"
REFUSED = f"{PRECOMPUTED_ADDITION} exception refused"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"fixture repeats a key: {keys}")
    return dict(pairs)


def _fixture_sources() -> dict[str, dict[str, Any]]:
    """Load the fixture, refusing a repeated key (which plain JSON loading would collapse)."""
    return json.loads(FIXTURE.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


@pytest.fixture
def historical_sources(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Serve committed sources and inventories from the fixture; forbid live Git."""
    sources = _fixture_sources()
    sources[IDENTICAL_CONFIGURATION_COMMIT] = sources[PYAGING_UPGRADE_COMMIT]

    def show(commit: str, path: str) -> bytes:
        try:
            return sources[commit]["files"][path].encode("utf-8")
        except KeyError:
            raise ValueError(
                f"historical configuration commit/source is unavailable: {path}"
            ) from None

    def inventory(commit: str, directory: str) -> set[str]:
        try:
            return set(sources[commit]["inventory"][directory])
        except KeyError:
            raise ValueError(f"historical configuration commit is unavailable: {commit}") from None

    def no_git(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"a fixture-backed test called a subprocess: {args}")

    monkeypatch.setattr(workflow, "_historical_git_bytes", show)
    monkeypatch.setattr(workflow, "_historical_git_inventory", inventory)
    monkeypatch.setattr(workflow.subprocess, "run", no_git)
    yield


def _record(name: str) -> dict[str, Any]:
    return json.loads((RECORDS / f"{name}.json").read_text())


def _current_values() -> dict[str, Any]:
    return json.loads(load_analysis().canonical_json())


def _current_consumed(record: dict[str, Any]) -> dict[str, Any]:
    values = _current_values()
    return {name: values[name] for name in record["configuration_snapshot"]["consumed"]}


def _recorded_values(record: dict[str, Any]) -> dict[str, Any]:
    return record["configuration_snapshot"]["manifest"]["sources"]["analysis"]["values"]


def _validate(record: dict[str, Any]) -> None:
    validate_recorded_configuration(record, current_consumed=_current_consumed(record))


def _commit_available(commit: str) -> bool:
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True
    )
    return result.returncode == 0


def _rehash(manifest: dict[str, Any]) -> dict[str, Any]:
    """Keep a tampered manifest internally consistent so the value check is reached."""
    source = manifest["sources"]["analysis"]
    digest = hashlib.sha256(canonical_json(source["values"]).encode()).hexdigest()
    source["canonical_values_sha256"] = digest
    manifest["computed"]["effective_analysis_sha256"] = digest
    return manifest


@requires_committed_results
def test_the_pins_are_exactly_the_twelve_named_record_files() -> None:
    """Each named record has one pin, holding its canonical-content hash and readable labels."""
    assert sorted(PRECOMPUTED_ADDITION_RECORDS.values()) == sorted(NAMED_RECORDS.values())
    for name, labels in NAMED_RECORDS.items():
        assert PRECOMPUTED_ADDITION_RECORDS[record_content_sha256(_record(name))] == labels
    assert {commit for *_, commit in PRECOMPUTED_ADDITION_RECORDS.values()} == {
        TCGA_NORMAL_COMMIT,
        PYAGING_UPGRADE_COMMIT,
    }


@requires_committed_results
def test_every_present_predating_record_is_one_of_the_named_records() -> None:
    """Of the tracked records, exactly the twelve named ones predate the addition."""
    in_scope = {
        path.stem
        for path in sorted(RECORDS.glob("*.json"))
        if predates_precomputed(_recorded_values(json.loads(path.read_text())))
    }
    assert in_scope == set(NAMED_RECORDS)
    assert all(precomputed_addition_record(_record(name)) for name in NAMED_RECORDS)


@pytest.mark.usefixtures("historical_sources")
@pytest.mark.parametrize("name", sorted(NAMED_RECORDS))
@requires_committed_results
def test_each_named_record_authenticates_with_the_current_consumed_configuration(
    name: str,
) -> None:
    """Each named record authenticates against its commit's sources and current params."""
    _validate(_record(name))


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_another_commit_with_identical_configuration_is_rejected() -> None:
    """Identical sources under an undeclared commit do not make an authorized record."""
    record = _record(PYAGING_RECORD)
    record["producing_git_commit"] = IDENTICAL_CONFIGURATION_COMMIT
    with pytest.raises(ValueError, match=REFUSED):
        _validate(record)
    manifest = record["configuration_snapshot"]["manifest"]
    with pytest.raises(ValueError, match="requires an authorized commit"):
        authenticate_configuration_manifest(
            manifest,
            consumed={},
            historical_commit=IDENTICAL_CONFIGURATION_COMMIT,
            precomputed_addition=True,
        )


def _forge_stage(record: dict[str, Any]) -> None:
    record["stage_identifier"] = "03.score_cpgpt_proxies"


def _forge_undeclared_stage(record: dict[str, Any]) -> None:
    record["stage_identifier"] = "03.undeclared_stage"


def _forge_precomputed_input(record: dict[str, Any]) -> None:
    record["inputs"].append(
        {
            "identifier": "data/processed/NHANES_DNAM/NHANES_DNAM.csv",
            "media_type": None,
            "role": None,
            "sha256": "0" * 64,
            "size_bytes": 1,
        }
    )


def _forge_precomputed_output(record: dict[str, Any]) -> None:
    record["outputs"].append({"destination": "data/processed/NHANES_DNAM/NHANES_DNAM.csv"})


def _forge_prefixed_output(record: dict[str, Any]) -> None:
    record["outputs"].append({"destination": "data/processed/GSE224218_unrelated_table.csv"})


def _forge_other_dataset(record: dict[str, Any]) -> None:
    for output in record["outputs"]:
        output["destination"] = output["destination"].replace("GSE224218", "MGH_COVID19")


def _forge_hash(identifier: str, key: str = "inputs", field: str = "identifier"):
    def forge(record: dict[str, Any]) -> None:
        (item,) = [item for item in record[key] if item[field] == identifier]
        item["sha256"] = "0" * 64

    return forge


FORGED_VARIANTS = {
    "allowlisted CpGPT stage": _forge_stage,
    "undeclared stage": _forge_undeclared_stage,
    "added NHANES_DNAM input": _forge_precomputed_input,
    "added NHANES_DNAM output": _forge_precomputed_output,
    "unrelated GSE224218_ output": _forge_prefixed_output,
    "thirteenth dataset": _forge_other_dataset,
    "zeroed output hash": _forge_hash(
        "data/processed/GSE224218_clock_predictions.csv", "outputs", "destination"
    ),
    "zeroed implementation source hash": _forge_hash("src/hrgaming/scoring/pyaging.py"),
    "zeroed dataset registry hash": _forge_hash("config/datasets.yaml"),
}


@pytest.mark.usefixtures("historical_sources")
@pytest.mark.parametrize("variant", sorted(FORGED_VARIANTS))
@requires_committed_results
def test_forged_copies_of_an_authorized_record_are_rejected(variant: str) -> None:
    """Each forged variant of a genuine record falls outside the pins."""
    record = _record(PYAGING_RECORD)
    FORGED_VARIANTS[variant](record)
    with pytest.raises(ValueError, match=REFUSED):
        _validate(record)


def _leaves(value: object, path: tuple[object, ...] = ()) -> Iterator[tuple[object, ...]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield path


def _changed(value: object) -> object:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + "0"
    return "0"


@pytest.mark.parametrize("name", sorted(NAMED_RECORDS))
@requires_committed_results
def test_changing_any_single_field_of_an_authorized_record_rejects_it(name: str) -> None:
    """The pins bind every leaf of every record, so one changed value leaves the exception."""
    record = _record(name)
    leaves = list(_leaves(record))
    assert len(leaves) > 100
    for path in leaves:
        *parents, last = path
        container: Any = record
        for key in parents:
            container = container[key]
        original = container[last]
        container[last] = _changed(original)
        try:
            in_scope = predates_precomputed(_recorded_values(record))
            if in_scope:
                with pytest.raises(ValueError, match=REFUSED):
                    precomputed_addition_record(record)
        finally:
            container[last] = original
    assert precomputed_addition_record(record)


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_without_the_exception_a_predating_snapshot_fails_the_current_schema() -> None:
    """Authentication outside the authorized-record path applies the current schema."""
    manifest = _record(PYAGING_RECORD)["configuration_snapshot"]["manifest"]
    with pytest.raises(ValueError):
        authenticate_configuration_manifest(manifest, consumed={}, historical_commit=None)
    with pytest.raises(ValueError):
        authenticate_configuration_manifest(
            manifest, consumed={}, historical_commit=PYAGING_UPGRADE_COMMIT
        )
    with pytest.raises(ValueError, match="requires an authorized commit"):
        authenticate_configuration_manifest(
            manifest, consumed={}, historical_commit="", precomputed_addition=True
        )


@pytest.mark.parametrize("name", ["01_build_cohort_NHANES_III", "01_build_cohort_NHANES_IV"])
@requires_committed_results
def test_older_inventory_records_are_outside_the_exception_and_still_fail(name: str) -> None:
    """Records of the older concern inventory are not excused and still fail."""
    record = _record(name)
    assert record["producing_git_commit"] == HISTORICAL_INVENTORY_COMMIT
    assert not precomputed_addition_record(record)
    with pytest.raises(ValueError, match="consumed configuration differs"):
        _validate(record)


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_a_changed_consumed_value_is_rejected() -> None:
    """Any consumed difference beyond the addition still fails."""
    record = _record(PYAGING_RECORD)
    consumed = _current_consumed(record)
    clock = next(iter(consumed["pyaging"]["clocks"]))
    consumed["pyaging"]["clocks"][clock]["pyaging_name"] = "a_different_model"
    with pytest.raises(ValueError, match="consumed configuration differs"):
        validate_recorded_configuration(record, current_consumed=consumed)


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_a_snapshot_value_that_differs_from_its_commit_is_rejected() -> None:
    """Snapshot values must equal the producing commit's sources."""
    manifest = copy.deepcopy(_record(PYAGING_RECORD)["configuration_snapshot"]["manifest"])
    values = manifest["sources"]["analysis"]["values"]
    clock = next(iter(values["pyaging"]["clocks"]))
    values["pyaging"]["clocks"][clock]["pyaging_name"] = "a_different_model"
    with pytest.raises(ValueError, match="historical configuration values differ"):
        authenticate_configuration_manifest(
            _rehash(manifest),
            consumed={},
            historical_commit=PYAGING_UPGRADE_COMMIT,
            precomputed_addition=True,
        )


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_the_other_authorized_commit_does_not_authenticate_the_snapshot() -> None:
    """The snapshot binds only to its own producing commit's sources."""
    manifest = _record(PYAGING_RECORD)["configuration_snapshot"]["manifest"]
    with pytest.raises(ValueError, match="historical configuration"):
        authenticate_configuration_manifest(
            manifest,
            consumed={},
            historical_commit=TCGA_NORMAL_COMMIT,
            precomputed_addition=True,
        )


def _source_files() -> dict[str, str]:
    return _record(PYAGING_RECORD)["configuration_snapshot"]["manifest"]["sources"]["analysis"][
        "files"
    ]


def _snapshot_without_addition(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Current values minus the addition, with commit binding stubbed out (tested above)."""
    monkeypatch.setattr(workflow, "_authenticate_historical_analysis", lambda *_, **__: 0.0)
    values = _current_values()
    values["pyaging"] = workflow._without_precomputed_addition(values["pyaging"])
    return values


@requires_committed_results
def test_the_addition_alone_is_excused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Values that lack only the addition are accepted."""
    values = _snapshot_without_addition(monkeypatch)
    assert predates_precomputed(values)
    workflow._authenticate_precomputed_addition(values, _source_files(), PYAGING_UPGRADE_COMMIT)


@requires_committed_results
def test_any_other_schema_difference_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A further schema difference fails even when the addition is supplied."""
    values = _snapshot_without_addition(monkeypatch)
    values["pyaging"]["unrecognized_setting"] = 1
    with pytest.raises(ValueError, match="by more than the addition"):
        workflow._authenticate_precomputed_addition(values, _source_files(), PYAGING_UPGRADE_COMMIT)


@requires_committed_results
def test_recorded_clocks_that_overlap_the_addition_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot already holding precomputed-only clocks is not the addition case."""
    values = _snapshot_without_addition(monkeypatch)
    current = _current_values()["pyaging"]
    for clock in workflow._precomputed_only_clocks(current):
        values["pyaging"]["clocks"][clock] = current["clocks"][clock]
    with pytest.raises(ValueError, match="overlap the addition"):
        workflow._authenticate_precomputed_addition(values, _source_files(), PYAGING_UPGRADE_COMMIT)


def test_the_older_concern_inventory_is_not_in_scope() -> None:
    """Values missing a whole concern fall outside the exception."""
    values = _current_values()
    values["pyaging"] = workflow._without_precomputed_addition(values["pyaging"])
    del values["tcga_normal"]
    assert not predates_precomputed(values)


def _skcm_record(stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    contract = next(c for c in skcm_verification._record_contracts() if c.stage == stage)
    record = _record(f"{stage.replace('.', '_', 1)}_TCGA-SKCM")
    values = _current_values()
    return record, {name: values[name] for name in (*contract.sections, "run")}


@pytest.mark.usefixtures("historical_sources")
@pytest.mark.parametrize("stage", ["03.score_cpgpt_proxies", "03.score_pyaging_dnam"])
@requires_committed_results
def test_skcm_verifier_accepts_both_authorized_skcm_records(stage: str) -> None:
    """The SKCM bundle's second consumed comparison honours the same exception."""
    record, consumed = _skcm_record(stage)
    skcm_verification._validate_provenance_configuration(record, consumed)


@pytest.mark.usefixtures("historical_sources")
@pytest.mark.parametrize("stage", ["03.score_cpgpt_proxies", "03.score_pyaging_dnam"])
@requires_committed_results
def test_skcm_verifier_rejects_any_other_consumed_difference(stage: str) -> None:
    """Only the addition is excused, so a changed consumed clock still fails the bundle."""
    record, consumed = _skcm_record(stage)
    clock = next(iter(consumed["pyaging"]["clocks"]))
    consumed["pyaging"]["clocks"][clock]["pyaging_name"] = "a_different_model"
    with pytest.raises(ValueError, match="consumed configuration differs"):
        skcm_verification._validate_provenance_configuration(record, consumed)


@pytest.mark.usefixtures("historical_sources")
@requires_committed_results
def test_skcm_verifier_rejects_an_unauthorized_skcm_record() -> None:
    """The SKCM comparison does not excuse a predating record under another commit."""
    record, consumed = _skcm_record("03.score_pyaging_dnam")
    record["producing_git_commit"] = IDENTICAL_CONFIGURATION_COMMIT
    with pytest.raises(ValueError, match=REFUSED):
        skcm_verification._validate_provenance_configuration(record, consumed)


def _without_proteomics(record: dict[str, Any]) -> dict[str, Any]:
    """Delete the proteomic modality and its clocks from the recorded consumed settings."""
    pyaging = record["configuration_snapshot"]["consumed"]["pyaging"]
    pyaging["modalities"].pop("proteomic")
    pyaging["clocks"] = {
        name: clock for name, clock in pyaging["clocks"].items() if clock["modality"] != "proteomic"
    }
    return record


@pytest.mark.usefixtures("historical_sources")
@pytest.mark.parametrize("stage", ["03.score_cpgpt_proxies", "03.score_pyaging_dnam"])
@requires_committed_results
def test_skcm_verifier_rejects_a_record_without_its_proteomic_settings(stage: str) -> None:
    """Deleting the proteomic modality does not open a shape-based exception."""
    record, consumed = _skcm_record(stage)
    with pytest.raises(ValueError, match=REFUSED):
        skcm_verification._validate_provenance_configuration(_without_proteomics(record), consumed)


@pytest.mark.parametrize("stage", ["03.score_cpgpt_proxies", "03.score_pyaging_dnam"])
@requires_committed_results
def test_skcm_second_comparison_alone_rejects_the_proteomic_deletion(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even past the shared validator, the SKCM comparison admits no missing modality."""
    monkeypatch.setattr(skcm_verification, "validate_recorded_configuration", lambda *_, **__: None)
    monkeypatch.setattr(
        skcm_verification, "expected_consumed_configuration", lambda _record, current: current
    )
    record, consumed = _skcm_record(stage)
    consumed = {
        **consumed,
        "pyaging": workflow._without_precomputed_addition(consumed["pyaging"]),
    }
    skcm_verification._validate_provenance_configuration(record, consumed)
    with pytest.raises(ValueError, match="consumed configuration differs"):
        skcm_verification._validate_provenance_configuration(_without_proteomics(record), consumed)


def test_fixture_holds_exactly_the_two_authorized_commits() -> None:
    """Nothing beyond the two authorized commits, each with its analysis inventory."""
    sources = _fixture_sources()
    assert set(sources) == {TCGA_NORMAL_COMMIT, PYAGING_UPGRADE_COMMIT}
    for commit, entry in sources.items():
        assert list(entry) == ["files", "inventory"], commit
        assert list(entry["inventory"]) == ["config/analysis"], commit
        listed = entry["inventory"]["config/analysis"]
        # An exact, sorted list without repeats (as git ls-tree prints it).
        assert listed == sorted(set(listed)), commit
        schemas = [
            path.replace("config/analysis/", "workflow/schemas/analysis/").replace(
                ".yaml", ".schema.yaml"
            )
            for path in listed
        ]
        assert sorted(entry["files"]) == sorted([*listed, *schemas]), commit


def _require_history(commit: str) -> None:
    if _commit_available(commit):
        return
    if os.environ.get("CI"):
        pytest.fail(f"CI must fetch full history: commit {commit[:8]} is absent")
    pytest.skip(f"producing commit {commit[:8]} is absent from this clone")


@pytest.mark.parametrize("commit", [TCGA_NORMAL_COMMIT, PYAGING_UPGRADE_COMMIT])
@requires_committed_results
def test_fixture_sources_are_the_committed_bytes(commit: str) -> None:
    """The fixture's bytes and inventory equal Git at both commits."""
    _require_history(commit)
    entry = _fixture_sources()[commit]
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", "config/analysis"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()
    assert entry["inventory"]["config/analysis"] == listing
    for path, text in entry["files"].items():
        assert workflow._historical_git_bytes(commit, path) == text.encode("utf-8"), path


@pytest.mark.parametrize("name", sorted(NAMED_RECORDS))
@requires_committed_results
def test_each_named_record_authenticates_against_git(name: str) -> None:
    """The named records authenticate against the real Git history."""
    _require_history(NAMED_RECORDS[name][2])
    _validate(_record(name))
