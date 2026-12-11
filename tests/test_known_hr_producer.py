"""Stage 05 publication of the known-HR simulation tables."""

from __future__ import annotations

import json
import shutil
from dataclasses import fields
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
import yaml

from hrgaming import producer_provenance, workflow_cli
from hrgaming.configuration import load_analysis
from hrgaming.paths import ROOT
from hrgaming.producers import analysis as producers
from hrgaming.sensitivity import known_hr_simulation as simulation
from hrgaming.stage_provenance import StageContext
from hrgaming.workflow import canonical_json, write_configuration_manifest

REPORT = "results/reports/stage_05_calculate_known_hr_simulation.json"
TABLES = {
    "truth": "known_hr_simulation_truth.csv",
    "replicates": "known_hr_simulation_replicates.csv",
    "summary": "known_hr_simulation_summary.csv",
}
TINY = {
    "replicates": 2,
    "truth_cohort_n": 5000,
    "effect_sweep_true_hrs": [1.5],
    "size_sweep_ns": [100, 300],
}
# The cells are effect HR 1.5 at n300 (shared with the size sweep), size n100, and the
# two stress cells.
TINY_CELLS = 4


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a repository root outside git with a tiny simulation design and a current manifest."""
    root = tmp_path / "repository"
    shutil.copytree(ROOT / "config", root / "config")
    shutil.copyfile(ROOT / "uv.lock", root / "uv.lock")
    concern = root / "config/analysis/known_hr_simulation.yaml"
    document = yaml.safe_load(concern.read_text(encoding="utf-8"))
    document["known_hr_simulation"].update(TINY)
    concern.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    (root / "results/reports").mkdir(parents=True)
    (root / "results/tables").mkdir(parents=True)
    write_configuration_manifest(
        root / "results/reports/configuration_manifest.json",
        root / "config/analysis",
        root / "config/datasets.yaml",
    )
    monkeypatch.setattr(workflow_cli, "ROOT", root)
    monkeypatch.setattr(producer_provenance, "repository_commit", lambda _root: "a" * 40)
    return root


def _parameters(root: Path, sections: tuple[str, ...] | None = None) -> str:
    values = json.loads(load_analysis(root / "config/analysis").canonical_json())
    if sections is None:
        sections = tuple(field.name for field in fields(producers.KnownHrSimulationParams))
    return canonical_json({name: values[name] for name in (*sections, "run")})


def _run(root: Path, *, workers: int = 1, parameters: str | None = None) -> None:
    workflow_cli.main(
        [
            "simulation",
            "--parameters",
            parameters if parameters is not None else _parameters(root),
            "--manifest",
            str(root / "results/reports/configuration_manifest.json"),
            "--report",
            str(root / REPORT),
            "--table-dir",
            str(root / "results/tables"),
            "--workers",
            str(workers),
            "--log",
            str(root / "results/logs/stage_05_calculate_known_hr_simulation.log"),
        ]
    )


def _published(root: Path) -> dict[Path, bytes]:
    paths = (*(root / "results/tables" / name for name in TABLES.values()), root / REPORT)
    return {path: path.read_bytes() for path in paths}


def test_publishes_exactly_the_three_tables_with_declared_columns_and_rows(repository: Path):
    """Truth is one row per cell; replicates and summary carry six state-estimator rows."""
    _run(repository)
    assert sorted(path.name for path in (repository / "results/tables").iterdir()) == sorted(
        TABLES.values()
    )
    truth, replicates, summary = (
        pd.read_csv(repository / "results/tables" / TABLES[role])
        for role in ("truth", "replicates", "summary")
    )
    assert list(truth.columns) == list(simulation.TRUTH_COLUMNS)
    assert list(replicates.columns) == list(simulation.REPLICATE_COLUMNS)
    assert list(summary.columns) == list(simulation.SUMMARY_COLUMNS)
    assert len(truth) == TINY_CELLS
    assert len(replicates) == TINY_CELLS * TINY["replicates"] * 6
    assert len(summary) == TINY_CELLS * 6
    assert not replicates.duplicated(["cell_id", "replicate", "score_state", "estimator"]).any()


def test_worker_count_changes_neither_tables_nor_report(repository: Path):
    """The worker count is an execution setting, so every published byte stays the same."""
    _run(repository, workers=1)
    serial = _published(repository)
    _run(repository, workers=2)
    assert _published(repository) == serial


def test_failure_during_the_run_leaves_published_tables_untouched(
    repository: Path, monkeypatch: pytest.MonkeyPatch
):
    """A replicate chunk that fails aborts before publication; prior bytes survive."""
    _run(repository)
    before = _published(repository)
    calls = 0
    real_worker = simulation._chunk_worker

    def fail_second(payload):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected replicate failure")
        return real_worker(payload)

    monkeypatch.setattr(simulation, "_chunk_worker", fail_second)
    with pytest.raises(RuntimeError, match="injected replicate failure"):
        _run(repository)
    assert calls == 2
    assert _published(repository) == before


def test_producer_requires_the_exact_three_table_roles(tmp_path: Path):
    """Table roles and destination names are checked before any simulation runs."""
    analysis = load_analysis()
    params = producers.KnownHrSimulationParams(
        analysis.known_hr_simulation, analysis.robust_hr, analysis.fixed_attacks, analysis.cox_fit
    )
    paths = {role: tmp_path / name for role, name in TABLES.items()}
    for table_paths in (
        {role: path for role, path in paths.items() if role != "summary"},
        {**paths, "summary": tmp_path / "summary.csv"},
    ):
        with pytest.raises(ValueError, match="known-HR"):
            producers.produce_known_hr_simulation(
                params,
                cast(StageContext, None),
                table_paths=table_paths,
                report_path=tmp_path / "report.json",
                workers=1,
                log=print,
            )
