"""Stage 06 envelopes bind the external frames they read and state their randomness."""

from __future__ import annotations

import hashlib
import json

import pytest
from conftest import requires_committed_results

from hrgaming.configuration import load_analysis
from hrgaming.external_frames import EXTERNAL_FRAMES_PATH, delivered_table_paths
from hrgaming.martingale_figure_data import EXTERNAL_BOOTSTRAP_BOUNDARY
from hrgaming.paths import REPORTS, ROOT

MARTINGALE_REPORT = REPORTS / "stage_06_calculate_martingale_source_data.json"
FIGURE_SOURCE_REPORT = REPORTS / "stage_06_calculate_figure_source_data.json"


def _report(path):
    if not path.is_file():
        pytest.skip(f"{path.name} is not built in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


def _external_identifiers() -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for path in (EXTERNAL_FRAMES_PATH, *delivered_table_paths())
    }


@pytest.mark.parametrize("path", [MARTINGALE_REPORT, FIGURE_SOURCE_REPORT])
def test_stage06_envelopes_bind_the_external_declaration_and_deliveries(path):
    """The clock mapping, inventory, bins and smooths are recorded inputs with their bytes."""
    inputs = {item["identifier"]: item for item in _report(path)["inputs"]}
    missing = _external_identifiers() - set(inputs)
    assert not missing
    for identifier in _external_identifiers():
        digest = hashlib.sha256((ROOT / identifier).read_bytes()).hexdigest()
        assert inputs[identifier]["sha256"] == digest


def test_martingale_envelope_states_its_seeded_bootstrap():
    """The 200-replicate bootstrap is seeded (base_seed + frame index); MESA's is the provider's."""
    report = _report(MARTINGALE_REPORT)
    assert report["randomness_scope"] == "seeded"
    assert report["seed"] == load_analysis().martingale.base_seed
    boundaries = [(item["kind"], item["description"]) for item in report["boundaries"]]
    assert boundaries == [
        (EXTERNAL_BOOTSTRAP_BOUNDARY.kind, EXTERNAL_BOOTSTRAP_BOUNDARY.description)
    ]


def _captured_context(monkeypatch, build):
    """Call a Stage 06 context builder, capturing what it binds instead of hashing files."""
    from hrgaming import workflow_cli

    captured = {}
    monkeypatch.setattr(
        workflow_cli,
        "build_workflow_context",
        lambda stage, **kwargs: captured.update(kwargs, stage=stage),
    )
    monkeypatch.setattr(workflow_cli, "resolve_adopted_analysis_inputs", lambda *_: ())
    build(workflow_cli)
    return captured


@requires_committed_results
def test_figure_source_context_binds_the_external_inputs(monkeypatch):
    """The one figure-source context builder lists the declaration and every delivery."""
    captured = _captured_context(
        monkeypatch, lambda cli: cli.figure_source_context(ROOT / "manifest.json", {})
    )
    assert captured["stage"] == "06.calculate_figure_source_data"
    assert {EXTERNAL_FRAMES_PATH, *delivered_table_paths()} <= set(captured["inputs"])


@requires_committed_results
def test_martingale_context_binds_inputs_and_states_randomness(monkeypatch):
    """The one martingale context builder binds deliveries, the seed and the boundary."""
    analysis = load_analysis()
    captured = _captured_context(
        monkeypatch,
        lambda cli: cli.martingale_source_context(ROOT / "manifest.json", {}, analysis),
    )
    assert {EXTERNAL_FRAMES_PATH, *delivered_table_paths()} <= set(captured["inputs"])
    assert captured["seed"] == analysis.martingale.base_seed
    assert captured["randomness_scope"] == "seeded"
    assert captured["boundaries"] == (EXTERNAL_BOOTSTRAP_BOUNDARY,)


@pytest.mark.parametrize("command", ["figure-source", "martingale-source"])
@requires_committed_results
def test_standalone_scripts_run_the_workflow_job(command, monkeypatch, tmp_path):
    """Both scripts are thin wrappers that dispatch the rule's job with its parameters."""
    from runner_loader import load_runner

    from hrgaming import workflow_cli

    script = {
        "figure-source": "src/hrgaming/cli/calculate_figure_source_data.py",
        "martingale-source": "src/hrgaming/cli/calculate_martingale_source_data.py",
    }[command]
    text = (ROOT / script).read_text(encoding="utf-8")
    assert f'run_standalone_stage06("{command}")' in text
    assert "build_producer_context" not in text and "publish_stage" not in text
    load_runner(script)
    calls = []
    monkeypatch.setattr(workflow_cli, "main", lambda argv: calls.append(argv))
    monkeypatch.setitem(workflow_cli.STAGE06_LOGS, command, tmp_path / "stage.log")
    workflow_cli.run_standalone_stage06(command)
    (argv,) = calls
    assert argv[0] == command and argv[argv.index("--manifest") + 1].endswith(
        "results/reports/configuration_manifest.json"
    )
    sections = {
        "figure-source": workflow_cli.FIGURE_SOURCE_SECTIONS,
        "martingale-source": workflow_cli.MARTINGALE_SECTIONS,
    }[command]
    assert set(json.loads(argv[argv.index("--parameters") + 1])) == {*sections, "run"}
