"""Explicit settings and complete-publication contracts for the Stage 04 and 05 producers."""

from pathlib import Path

import pandas as pd
import pytest

from hrgaming.configuration import load_analysis
from hrgaming.producers import analysis as producer
from hrgaming.stage_provenance import StageContext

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


def test_ph_producer_rejects_partial_group_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing ED8 source cannot replace either accepted file or the report."""
    analysis = load_analysis()
    params = producer.PhAnalysisParams(
        analysis.tcga_skcm, analysis.tcga_normal, analysis.fixed_attacks, analysis.pyaging
    )
    table_path = tmp_path / "ph_assumption_tests.csv"
    source_path = tmp_path / "extended_data_figure_8_ph.csv"
    report_path = tmp_path / "stage_04_calculate_ph_tests.json"
    prior = {
        path: f"prior-{path.name}\n".encode() for path in (table_path, source_path, report_path)
    }
    for path, payload in prior.items():
        path.write_bytes(payload)
    monkeypatch.setattr(
        producer.ph,
        "calculate_ph_outputs",
        lambda _frames, _params: (pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setattr(
        producer.ph,
        "_serialize_output_pair",
        lambda *_args, **_kwargs: {table_path: b"new-table\n"},
    )
    monkeypatch.setattr(
        producer,
        "publish_stage",
        lambda *_args: pytest.fail("partial group reached publication"),
    )

    with pytest.raises(ValueError, match="output group differs"):
        producer.produce_ph(
            (),
            params,
            _context("04.calculate_ph_tests"),
            table_path=table_path,
            source_path=source_path,
            report_path=report_path,
            log=lambda _message: None,
        )

    assert {path: path.read_bytes() for path in prior} == prior


def test_sweep_doses_reject_invalid_declared_grids() -> None:
    """A leaf-level rule parameter cannot bypass the ordered dose contract."""
    with pytest.raises(ValueError, match="log1p_doses"):
        producer.SweepDosesParams((2, 1), (0.0, 0.5))
    with pytest.raises(ValueError, match="age_blend_doses"):
        producer.SweepDosesParams((0, 1), (0.5, 0.5))

    configured = load_analysis().sweeps
    accepted = producer.SweepDosesParams(configured.log1p_doses, configured.age_blend_doses)
    assert accepted.log1p_doses == configured.log1p_doses
    assert accepted.age_blend_doses == configured.age_blend_doses
