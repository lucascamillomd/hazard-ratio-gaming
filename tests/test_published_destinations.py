"""Only the Stage 05 merge writes the merged publication tables, by any spelling or role."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from conftest import requires_committed_results

from hrgaming import paths
from hrgaming.configuration import load_analysis
from hrgaming.external_frames import read_csv_exact
from hrgaming.io import publish_bytes
from hrgaming.paths import (
    FIGURE_INTERMEDIATES,
    MERGE_STAGE,
    TABLES,
    merge_owned_paths,
    require_not_merge_owned,
    require_repository_destination,
    same_location,
)
from hrgaming.producer_provenance import output_payloads
from hrgaming.stage_provenance import StageContext, publish_stage

_HASH = "a" * 64


def _context(stage: str) -> StageContext:
    return StageContext(
        stage_identifier=stage,
        producing_git_commit="b" * 40,
        canonical_config_sha256=_HASH,
        effective_config_sha256=_HASH,
        override_ledger=(),
        seed=None,
        randomness_scope="deterministic",
        inputs=(),
        environment_identity={"python_version": "3.11", "package_versions": {}},
        container_identity=None,
        boundaries=(),
    )


def _case_alias(path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return an upper-cased spelling of ``path``'s results directory component.

    On a case-sensitive volume the alias is a different location, so the case-folding rule
    is exercised by declaring the volume case-insensitive.
    """
    relative = path.relative_to(paths.ROOT)
    parts = list(relative.parts)
    parts[1] = parts[1].upper()
    alias = paths.ROOT.joinpath(*parts)
    if not paths._case_insensitive(path):
        monkeypatch.setattr(paths, "_case_insensitive", lambda _path: True)
    return alias


def _symlink_alias(target: Path, tmp_path: Path) -> Path:
    link = tmp_path / "alias"
    link.symlink_to(target, target_is_directory=target.is_dir())
    return link


@pytest.mark.parametrize("owned", merge_owned_paths(), ids=lambda path: path.name)
def test_every_spelling_of_a_merge_owned_path_is_refused(owned, tmp_path, monkeypatch):
    """Exact, dotted, symlinked and case-aliased spellings all name the published file."""
    spellings = [
        owned,
        owned.parent / "." / owned.name,
        _symlink_alias(owned.parent, tmp_path) / owned.name,
        _case_alias(owned, monkeypatch),
    ]
    for spelling in spellings:
        assert same_location(spelling, owned), spelling
        with pytest.raises(ValueError, match="only stage"):
            require_not_merge_owned(spelling)
    # The merge itself writes each table only where it resolves to the canonical path.
    for spelling in spellings[:3]:
        require_not_merge_owned(spelling, stage=MERGE_STAGE)
    with pytest.raises(ValueError, match="own output"):
        require_not_merge_owned(spellings[3], stage=MERGE_STAGE)


def test_in_repository_and_other_paths_stay_writable(tmp_path):
    """The guard is exact and does not refuse in-repository tables or unrelated files."""
    for path in (
        TABLES / "in_repository" / "forest_hr_ci.csv",
        TABLES / "known_hr_simulation_summary.csv",
        tmp_path / "forest_hr_ci.csv",
    ):
        require_not_merge_owned(path)


@pytest.mark.parametrize("directory", [TABLES, FIGURE_INTERMEDIATES], ids=["tables", "sources"])
def test_writer_directories_refuse_every_spelling(directory, tmp_path, monkeypatch):
    """A per-frame writer cannot reach the published directories through an alias."""
    for spelling in (
        directory,
        _symlink_alias(directory, tmp_path),
        _case_alias(directory / "x", monkeypatch).parent,
    ):
        with pytest.raises(ValueError, match="merged publication tables"):
            require_repository_destination(spelling)


def test_forest_and_ph_serializers_refuse_aliases(tmp_path, monkeypatch):
    """Case aliases (and symlinks) of the forest and PH tables are refused."""
    from hrgaming.producers import forest, ph

    analysis = load_analysis()
    empty = pd.DataFrame()
    alias = _case_alias(TABLES / "forest_hr_ci.csv", monkeypatch).parent
    rows_path = paths.REPOSITORY_TABLES / "forest_hr_ci.csv"
    if rows_path.is_file():
        rows = read_csv_exact(rows_path)
        assert forest.serialize_forest_results(rows, pyaging=analysis.pyaging)
        with pytest.raises(ValueError, match="merged publication tables"):
            forest.serialize_forest_results(rows, pyaging=analysis.pyaging, tables_dir=alias)
    for table_path, source_path in (
        (alias / "ph_assumption_tests.csv", tmp_path / "source.csv"),
        (
            tmp_path / "table.csv",
            _case_alias(paths.MERGED_PH_SOURCE, monkeypatch),
        ),
        (_symlink_alias(TABLES, tmp_path) / "ph_assumption_tests.csv", tmp_path / "s.csv"),
    ):
        with pytest.raises(ValueError, match="merged publication tables"):
            ph._serialize_output_pair(empty, empty, table_path=table_path, source_path=source_path)


@requires_committed_results
def test_publish_bytes_refuses_a_merge_owned_destination_from_any_producer(tmp_path):
    """The shared publisher itself refuses, so no direct writer can bypass the guard."""
    alias = _symlink_alias(TABLES, tmp_path) / "forest_hr_ci.csv"
    with pytest.raises(ValueError, match="only stage"):
        publish_bytes({alias: b"x"})


@pytest.mark.parametrize("role", ["output", "report"])
@requires_committed_results
def test_stage_publication_refuses_merge_owned_paths_in_every_role(role, tmp_path):
    """A stage other than the merge cannot publish a published table as output or report."""
    published = TABLES / "forest_hr_ci.csv"
    before = published.read_bytes() if published.is_file() else None
    output = published if role == "output" else tmp_path / "output.csv"
    report = published if role == "report" else tmp_path / "report.json"
    with pytest.raises(ValueError, match="only stage"):
        publish_stage(output_payloads({output: b"a,b\n1,2\n"}), report, _context("04.forest"))
    if before is not None:
        assert published.read_bytes() == before
    assert not os.path.exists(tmp_path / "report.json")


def _forest_spellings(tmp_path, monkeypatch):
    owned = TABLES / "forest_hr_ci.csv"
    return [
        owned,
        _symlink_alias(TABLES, tmp_path / "log") / "forest_hr_ci.csv",
        _case_alias(owned, monkeypatch),
    ]


@pytest.mark.parametrize("stage", ["04.forest", MERGE_STAGE])
def test_no_stage_logs_into_a_published_table(stage, tmp_path, monkeypatch):
    """A job's log is a file the job writes, so no stage, the merge included, may log there."""
    from hrgaming.stage_logging import configure_stage_logging

    (tmp_path / "log").mkdir()
    for spelling in _forest_spellings(tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="merged publication table"):
            with configure_stage_logging(stage, log_dir=tmp_path, log_path=spelling, context={}):
                pass


def test_heavy_rule_logs_cannot_name_a_published_table(tmp_path, monkeypatch):
    """The heavy rules' log sink is checked the same way."""
    import argparse

    from hrgaming.rule_logging import rule_log

    (tmp_path / "log").mkdir()
    for spelling in _forest_spellings(tmp_path, monkeypatch):
        args = argparse.Namespace(log=spelling, file_level="INFO", console_level="INFO")
        with pytest.raises(ValueError, match="merged publication table"):
            with rule_log(args):
                pass


@requires_committed_results
def test_the_merge_report_cannot_be_a_published_table(tmp_path, monkeypatch):
    """Even the merge cannot send its report (manifest) to a protected table."""
    (tmp_path / "log").mkdir()
    for spelling in _forest_spellings(tmp_path, monkeypatch):
        with pytest.raises(ValueError, match=r"only stage|must be canonical|parent does not exist"):
            publish_stage(
                output_payloads({tmp_path / "forest.csv": b"a\n1\n"}),
                spelling,
                _context(MERGE_STAGE),
            )


def test_the_merge_writes_a_table_only_under_its_own_canonical_path(tmp_path, monkeypatch):
    """The merge's own output is accepted only at the exact canonical spelling."""
    owned = TABLES / "forest_hr_ci.csv"
    require_not_merge_owned(owned, stage=MERGE_STAGE)
    (tmp_path / "log").mkdir()
    spellings = _forest_spellings(tmp_path, monkeypatch)
    require_not_merge_owned(spellings[1], stage=MERGE_STAGE)  # a symlink resolves to it
    with pytest.raises(ValueError, match="own output"):
        require_not_merge_owned(spellings[2], stage=MERGE_STAGE)  # a case alias does not
    for role in ("manifest", "log"):
        with pytest.raises(ValueError, match="own output"):
            require_not_merge_owned(owned, stage=MERGE_STAGE, role=role)


def test_merge_roles_bind_each_table_to_its_own_path(tmp_path):
    """A table role naming another table's path, or a report on a table, is refused."""
    from hrgaming.producers.external_merge import (
        MERGED_TABLES,
        PH_SOURCE_FILENAME,
        require_canonical_merge_outputs,
    )

    canonical = {
        **{spec.filename: (TABLES / spec.filename).resolve() for spec in MERGED_TABLES},
        PH_SOURCE_FILENAME: paths.MERGED_PH_SOURCE.resolve(),
        "report": tmp_path / "report.json",
    }
    require_canonical_merge_outputs(canonical)
    swapped = {
        **canonical,
        "forest_hr_ci.csv": canonical["robust_validation.csv"],
        "robust_validation.csv": canonical["forest_hr_ci.csv"],
    }
    with pytest.raises(ValueError, match="canonical published table"):
        require_canonical_merge_outputs(swapped)
    elsewhere = {**canonical, "forest_hr_ci.csv": tmp_path / "forest_hr_ci.csv"}
    with pytest.raises(ValueError, match="canonical published table"):
        require_canonical_merge_outputs(elsewhere)
    with pytest.raises(ValueError, match="only stage"):
        require_canonical_merge_outputs(
            {**canonical, "report": (TABLES / "forest_hr_ci.csv").resolve()}
        )
