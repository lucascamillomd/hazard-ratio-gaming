"""Normal-tissue count assembly, eligible scoring population and exact screen gate."""

import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from _data_scoring_support import log_arguments

from hrgaming.configuration import load_analysis
from hrgaming.scoring import pyaging


def normal_config(**changes):
    """Pin the small test population using the production sample-ID recipe."""
    return replace(
        load_analysis().tcga_normal,
        **dict(
            expected_scoring_cases=2,
            expected_scoring_events=1,
            expected_projects=1,
            screen_sample_ids_sha256=hashlib.sha256(b"s1\ns2\n").hexdigest(),
        )
        | changes,
    )


def phenotype():
    """Unsorted eligible rows have distinct covariates and one excluded matrix sample."""
    return pd.DataFrame(
        dict(
            sample_id=["s2", "s1"],
            case_id=["c2", "c1"],
            barcode=["TCGA-AB-0002", "TCGA-AB-0001"],
            project_id=["TCGA-BRCA", "TCGA-BRCA"],
            age_years=[65.0, 40.0],
            female=[0, 1],
            time_days=[20.0, 10.0],
            event=[0, 1],
        )
    )


def counts():
    """Counts include a clinically ineligible selected sample that must never score."""
    return pd.DataFrame({"ENSG000001": [20, 999, 10]}, index=pd.Index(["s2", "excluded", "s1"]))


def test_inputs_sort_exact_eligible_set_and_align_clinical_covariates():
    """Scoring all selected samples or aligning by row position changes these outputs."""
    inputs = pyaging.tcga_normal_inputs(counts(), phenotype(), normal_config())
    assert inputs.features.index.tolist() == ["s1", "s2"]
    assert inputs.features["ENSG000001"].tolist() == [10, 20]
    assert inputs.age.tolist() == [40.0, 65.0]
    assert inputs.female is not None
    assert inputs.female.tolist() == [1.0, 0.0]
    assert inputs.features.index.equals(inputs.age.index)
    assert inputs.features.index.equals(inputs.female.index)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda ph: ph.iloc[:1], "expected_scoring_cases"),
        (lambda ph: ph.assign(sample_id=["s2", "different"]), "screen_sample_ids_sha256"),
        (lambda ph: ph.assign(sample_id=["s1", "s1"]), "unique"),
        (lambda ph: ph.assign(case_id=["c1", "c1"]), "unique"),
        (lambda ph: ph.assign(age_years=[np.nan, 40.0]), "age_years"),
        (lambda ph: ph.assign(female=[np.nan, 1]), "female"),
        (lambda ph: ph.assign(female=[2, 1]), "female"),
        (lambda ph: ph.assign(event=[0, 0]), "expected_scoring_events"),
    ],
)
def test_inputs_reject_population_and_covariate_drift(change, match):
    """Invalid eligible rows must fail before any imputation or prediction."""
    with pytest.raises(ValueError, match=match):
        pyaging.tcga_normal_inputs(counts(), change(phenotype()), normal_config())


def test_inputs_reject_missing_or_duplicate_matrix_samples():
    """Missing samples and duplicate assay rows cannot silently change the tAge centre."""
    for matrix in (counts().iloc[:1], pd.concat([counts(), counts().iloc[:1]])):
        with pytest.raises(ValueError, match=r"scoring samples|unique"):
            pyaging.tcga_normal_inputs(matrix, phenotype(), normal_config())


def test_normal_rna_adapter_and_parquet_round_trip(tmp_path):
    """The normal ledger must select its own STAR files and retain raw counts."""
    from hrgaming.tcga_normal.rna import build_rna_count_matrix, write_rna_counts
    from hrgaming.tcga_skcm.rna import read_rna_counts

    raw = Path(__file__).parent / "fixtures/tcga_skcm/rna"
    selected = pd.DataFrame(
        dict(
            sample_id=["s2", "s1"],
            file_id=["f2", "f1"],
            file_name=[
                "sample-b.rna_seq.augmented_star_gene_counts.tsv",
                "sample-a.rna_seq.augmented_star_gene_counts.tsv",
            ],
        )
    )
    matrix, report = build_rna_count_matrix(selected, raw)
    assert matrix.columns.tolist() == ["s2", "s1"]
    assert matrix.loc["ENSG000001"].tolist() == [13, 18]
    assert report.loc[report.metric.eq("library_size:s2"), "value"].item() == 20
    output = tmp_path / "rna_counts.parquet"
    write_rna_counts(matrix, output)
    reread = read_rna_counts(output, {"ENSG000001"})
    assert reread.index.tolist() == ["s2", "s1"]
    assert reread["ENSG000001"].tolist() == [13, 18]


@pytest.fixture
def screen(tmp_path):
    """A small reference CSV is pinned independently of untracked exploratory files."""
    path = tmp_path / "screen.csv"
    path.write_bytes(
        b"sample_id,tage_mortality,tage_chronoage,pasta_reg,pasta\ns1,1.0,0.25,40.0,41.0\ns2,2.0,0.5,50.0,51.0\n"
    )
    cfg = normal_config(screen_scores_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # pandas accepts round_trip at runtime; its bundled annotation omits it.
    scores = pd.read_csv(path, float_precision="round_trip").set_index("sample_id")  # ty: ignore[no-matching-overload]
    return path, cfg, scores


def test_cli_scores_once_on_eligible_set_and_publishes_all_reports(tmp_path, monkeypatch):
    """The tcga-normal CLI must route RNA and score all configured clocks together."""
    from hrgaming.score_contracts import FILL_REPORT_COLUMNS
    from hrgaming.tcga_skcm.rna import write_rna_counts

    matrix = tmp_path / "counts.parquet"
    write_rna_counts(counts().T.rename_axis("ensembl_gene_id"), matrix)
    pheno = tmp_path / "phenotype.csv"
    phenotype().to_csv(pheno, index=False)
    config_dir = tmp_path / "analysis"
    shutil.copytree(Path(__file__).parents[1] / "config/analysis", config_dir)
    normal_yaml = config_dir / "tcga_normal.yaml"
    document = yaml.safe_load(normal_yaml.read_text())
    for key in (
        "expected_scoring_cases",
        "expected_scoring_events",
        "expected_projects",
        "screen_sample_ids_sha256",
    ):
        document["tcga_normal"][key] = getattr(normal_config(), key)
    normal_yaml.write_text(yaml.safe_dump(document))
    analysis = load_analysis(config_dir)
    monkeypatch.setattr(pyaging, "verify_model_pins", lambda *_args, **_kwargs: {})
    calls = []

    def predict(load, *, modality, clock_ids, config, models, proxies):
        calls.append((modality, tuple(clock_ids)))
        inputs = load(frozenset({"ENSG000001"}))
        assert inputs.features.index.tolist() == ["s1", "s2"]
        assert inputs.age.tolist() == [40.0, 65.0]
        assert inputs.female.tolist() == [1.0, 0.0]
        scores = pd.DataFrame({clock: inputs.features["ENSG000001"] / 10.0 for clock in clock_ids})
        return pyaging.CohortScores(
            scores,
            pd.DataFrame(columns=pd.Index(FILL_REPORT_COLUMNS)),
            pd.DataFrame(columns=pd.Index(pyaging.FEATURE_FILL_COLUMNS)),
            pd.DataFrame(columns=pd.Index(pyaging.RANGE_REPORT_COLUMNS)),
        )

    monkeypatch.setattr(pyaging, "score_cohort", predict)
    output = tmp_path / "TCGA-NORMAL_transcriptomic_scores.csv"
    pyaging.main(
        [
            "tcga-normal",
            "--dataset",
            "TCGA-NORMAL",
            "--matrix",
            str(matrix),
            "--phenotype",
            str(pheno),
            "--pins",
            "pins.json",
            "--analysis",
            str(config_dir),
            "--output",
            str(output),
            *log_arguments(tmp_path / "score.log"),
        ]
    )
    assert calls == [("transcriptomic", tuple(analysis.pyaging.modalities["transcriptomic"]))]
    table = pd.read_csv(output)
    assert table.sample_id.tolist() == ["s1", "s2"]
    assert table.columns.tolist() == [
        "sample_id",
        "tage_mortality",
        "tage_chronoage",
        "pasta_reg",
        "pasta",
    ]
    assert table.tage_mortality.tolist() == [1.0, 2.0]
    assert all(path.exists() for path in pyaging.report_paths(output))
