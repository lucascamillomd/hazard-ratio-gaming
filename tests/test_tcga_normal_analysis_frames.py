"""Fixture-backed contracts for diagnosis-origin TCGA-NORMAL frames."""

import hashlib
from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest

import hrgaming.analysis_frames as frames_module
from hrgaming.analysis_population_contract import build_population_contract
from hrgaming.configuration import load_analysis
from hrgaming.paths import tcga_normal_path, transcriptomic_scores

ANALYSIS = load_analysis()
CLOCKS = ("tage_mortality", "tage_chronoage", "pasta_reg", "pasta")


@pytest.fixture
def tables():
    """Create the pinned population size with independent scores and permuted rows."""
    n = 718
    ids = [f"sample-{index:04d}" for index in range(n)]
    phenotype = pd.DataFrame(
        {
            "sample_id": ids,
            "case_id": [f"case-{index:04d}" for index in range(n)],
            "barcode": [f"TCGA-AA-{index:04d}" for index in range(n)],
            "project_id": [f"TCGA-P{index % 23}" for index in range(n)],
            "age_years": np.linspace(30.0, 85.0, n),
            "female": np.arange(n) % 2,
            "time_days": np.arange(1, n + 1, dtype=float),
            "event": (np.arange(n) < 260).astype(int),
        }
    )
    scores = pd.DataFrame(
        {"sample_id": ids, **{clock: np.arange(n) + i * 10.0 for i, clock in enumerate(CLOCKS)}}
    )
    cfg = replace(
        ANALYSIS.tcga_normal,
        screen_sample_ids_sha256=hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
    )
    return phenotype, scores.iloc[::-1], cfg


def test_normal_frames_keep_all_patients_scores_endpoints_and_accounting(tables):
    """Join by sample, retain all 718 patients and 260 events, and keep diagnosis time."""
    phenotype, scores, cfg = tables
    frames = list(frames_module._build_tcga_normal_frames(phenotype, scores, cfg, ANALYSIS.pyaging))
    assert [(frame.dataset, frame.clock) for frame in frames] == [
        ("TCGA-NORMAL", c) for c in CLOCKS
    ]
    for i, frame in enumerate(frames):
        assert (frame.n, frame.n_events) == (718, 260)
        assert frame.modality == "transcriptomic"
        assert frame.endpoint == "overall_survival_from_diagnosis"
        assert frame.orientation == ANALYSIS.pyaging.clocks[frame.clock].orientation
        np.testing.assert_array_equal(frame.subject_id, phenotype.sample_id)
        np.testing.assert_array_equal(frame.age, phenotype.age_years)
        np.testing.assert_array_equal(frame.time, phenotype.time_days)
        np.testing.assert_array_equal(frame.event, phenotype.event)
        np.testing.assert_array_equal(frame.score, (np.arange(718) + i * 10.0) * frame.orientation)
        assert frame.accounting is not None
        assert frame.accounting.input_rows == 718
        assert frame.accounting.exclusions_by_reason == {"excluded_any": 0}
        assert frame.accounting.permitted_missing_counts == {
            "age": 0,
            "time": 0,
            "event": 0,
            "score": 0,
        }
        assert frame.accounting.source_path_identity == (
            "data/processed/TCGA-NORMAL/phenotype.csv",
            "data/processed/TCGA-NORMAL_transcriptomic_scores.csv",
        )
    assert all(f.accounting is frames[0].accounting for f in frames)
    contract = build_population_contract(frames)
    items = cast(list[dict[str, object]], contract["frames"])
    assert {item["dependence_label"] for item in items} == {"independent_cohort"}
    assert {tuple(cast(list[str], item["canonical_clock_inventory"])) for item in items} == {CLOCKS}


@pytest.mark.parametrize(
    "drift", ["duplicate", "missing", "extra", "missing_clock", "unknown_clock", "nan", "inf"]
)
def test_normal_rejects_score_drift_without_complete_case_filtering(tables, drift):
    """No malformed score file may silently change the clinical population."""
    phenotype, scores, cfg = tables
    scores = scores.copy()
    if drift == "duplicate":
        scores = pd.concat([scores, scores.iloc[[0]]])
    elif drift == "missing":
        scores = scores.iloc[:-1]
    elif drift == "extra":
        scores.loc[scores.index[0], "sample_id"] = "unknown"
    elif drift == "missing_clock":
        scores = scores.drop(columns="pasta")
    elif drift == "unknown_clock":
        scores["unregistered"] = 1.0
    else:
        scores.loc[scores.index[0], "pasta"] = np.nan if drift == "nan" else np.inf
    with pytest.raises(ValueError, match="TCGA-NORMAL"):
        frames_module._build_tcga_normal_frames(phenotype, scores, cfg, ANALYSIS.pyaging)


@pytest.mark.parametrize(
    "drift",
    [
        "duplicate_sample",
        "duplicate_case",
        "null_id",
        "blank_id",
        "age",
        "time",
        "event",
        "female",
        "project",
        "unknown",
        "missing",
        "count",
        "events",
        "identity",
    ],
)
def test_normal_rejects_clinical_population_drift(tables, drift):
    """Fail on invalid domains, changed identities, schema drift, or pinned-count drift."""
    phenotype, scores, cfg = tables
    phenotype = phenotype.copy()
    if drift in {"duplicate_sample", "duplicate_case"}:
        col = "sample_id" if drift == "duplicate_sample" else "case_id"
        phenotype.loc[1, col] = phenotype.loc[0, col]
    elif drift == "null_id":
        phenotype.loc[0, "case_id"] = None
    elif drift == "blank_id":
        phenotype.loc[0, "sample_id"] = " "
    elif drift in {"age", "time", "event", "female"}:
        column, value = {
            "age": ("age_years", np.nan),
            "time": ("time_days", 0),
            "event": ("event", 2),
            "female": ("female", 2),
        }[drift]
        phenotype.loc[0, column] = value
    elif drift == "project":
        phenotype["project_id"] = "TCGA-ONE"
    elif drift == "unknown":
        phenotype["unregistered"] = 1
    elif drift == "missing":
        phenotype = phenotype.drop(columns="age_years")
    elif drift == "count":
        phenotype = phenotype.iloc[:-1]
        scores = scores.loc[scores.sample_id.isin(phenotype.sample_id)]
    elif drift == "events":
        phenotype.loc[0, "event"] = 0
    else:
        cfg = replace(cfg, screen_sample_ids_sha256="0" * 64)
    with pytest.raises(ValueError, match="TCGA-NORMAL"):
        frames_module._build_tcga_normal_frames(phenotype, scores, cfg, ANALYSIS.pyaging)


def test_normal_iterator_reads_declared_csvs_without_skcm_inputs(tables, tmp_path, monkeypatch):
    """Exercise real CSV loading and path routing with the normal-only fixture artifacts."""
    phenotype, scores, cfg = tables
    monkeypatch.setattr(frames_module, "ROOT", tmp_path)
    phenotype_path = tmp_path / "data/processed/TCGA-NORMAL/phenotype.csv"
    score_path = tmp_path / "data/processed/TCGA-NORMAL_transcriptomic_scores.csv"
    phenotype_path.parent.mkdir(parents=True)
    phenotype.to_csv(phenotype_path, index=False)
    scores.to_csv(score_path, index=False)
    monkeypatch.setattr(frames_module, "tcga_normal_path", lambda stage, name: phenotype_path)
    monkeypatch.setattr(frames_module, "transcriptomic_scores", lambda dataset: score_path)
    frames = list(frames_module.iter_tcga_normal_analysis_frames(cfg, ANALYSIS.pyaging))
    assert len(frames) == 4
    assert {(frame.n, frame.n_events) for frame in frames} == {(718, 260)}


@pytest.mark.skipif(
    not transcriptomic_scores("TCGA-NORMAL").is_file(),
    reason="requires adopted TCGA-NORMAL scores from Task 7",
)
def test_adopted_normal_frames_have_pinned_population():
    """Verify the published cohort when its score checkpoint is available."""
    assert tcga_normal_path("processed", "phenotype.csv").is_file()
    frames = list(
        frames_module.iter_tcga_normal_analysis_frames(ANALYSIS.tcga_normal, ANALYSIS.pyaging)
    )
    assert len(frames) == 4
    assert {(frame.n, frame.n_events) for frame in frames} == {(718, 260)}
