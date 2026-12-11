"""Tests for the pyaging 0.6.2 scorer: input AnnData, units, fill accounting, and model pins."""

from __future__ import annotations

import hashlib
import os
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _data_scoring_support import hub_snapshot, pin_snapshot

from hrgaming.configuration import load_analysis
from hrgaming.scoring import models

CONFIG = load_analysis().pyaging
PROXY_FEATURES = CONFIG.cpgpt_proxy_features

# Deterministic stand-ins for the pyaging model feature lists the tests use.
FAKE_FEATURES = {
    "tage": ("16870", "18707", "67388"),
    "tagemortality": ("16870", "18707", "67388"),
    "reg": ("ENSG00000141510", "ENSG00000012048"),
    "pasta": ("ENSG00000141510", "ENSG00000012048"),
    "phenoage": ("albumin", "creatinine", "c_reactive_protein", "age"),
    "kdmage": ("albumin", "creatinine", "glucose", "age", "female"),
    "homeostaticdysregulation": ("albumin", "creatinine", "female"),
    "grimage2": ("cg1", "cg2", "female", "age"),
    "altumage": ("cg1", "cg2", "cg3"),
    "organagechronologicalolink1500conventional": ("IL6", "CXCL8", "ABSENT1"),
    "organagemortalityolink1500conventional": ("IL6", "CXCL8", "ABSENT1"),
    "organagechronologicalolink1500organismal": ("IL6", "ABSENT2"),
    "organagemortalityolink1500organismal": ("IL6", "ABSENT2"),
}
FAKE_SCORES = {"tage": 48.0, "tagemortality": 0.25, "reg": 40.0, "pasta": 41.0}


def _verified_models(root: Path, names: list[str]) -> dict[str, tuple[models.VerifiedFile, ...]]:
    """Return small stand-in model files with their real sizes and SHA-256, as verification does."""
    verified = {}
    for name in names:
        files = [(f"{name}.pt", f"weights of {name}".encode())]
        if name in models.TAGE_CLOCKS:
            files.append((models.TAGE_GENE_MAPPING[1], b"species,source_id\nhuman,ENSG1\n"))
        rows = []
        for filename, payload in files:
            path = pin_snapshot(root, f"pyaging/{name}", "e" * 40, filename, payload)
            rows.append(
                models.VerifiedFile(
                    name,
                    f"pyaging/{name}",
                    "e" * 40,
                    filename,
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    path,
                )
            )
        verified[name] = tuple(rows)
    return verified


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Provide the scorer with pyaging's ``predict_age`` and model feature lists faked.

    ``scorer.test_models`` holds verified stand-in files for every faked clock, so
    the scorer's own verification and offline logic runs around the fake.
    """
    pyaging = pytest.importorskip("pyaging")
    from hrgaming.scoring import pyaging as subject

    calls: list[str] = []
    offline: list[bool] = []

    def fake_predict_age(adata, clock_names, verbose=True, **_kwargs):
        names = [clock_names] if isinstance(clock_names, str) else list(clock_names)
        for name in names:
            calls.append(name)
            offline.append(os.environ.get("HF_HUB_OFFLINE") == "1")
            features = subject.clock_features(name, None)
            missing = [feature for feature in features if feature not in adata.var_names]
            adata.uns[f"{name}_missing_features"] = missing
            adata.uns[f"{name}_percent_na"] = 100 * len(missing) / len(features)
            if name in FAKE_SCORES:
                adata.obs[name] = FAKE_SCORES[name]
            else:
                present = [feature for feature in features if feature in adata.var_names]
                adata.obs[name] = np.asarray(adata[:, present].X).sum(axis=1)

    def fake_features(name: str, _models: object = None) -> tuple[str, ...]:
        if name in FAKE_FEATURES:
            return FAKE_FEATURES[name]
        if name == "cpgptgrimage3":
            return PROXY_FEATURES.head
        if name in PROXY_FEATURES.grimage2:
            return ("cg1", "age")
        raise KeyError(name)

    monkeypatch.setattr(pyaging.pred, "predict_age", fake_predict_age)
    monkeypatch.setattr(subject, "clock_features", fake_features)
    monkeypatch.setattr(subject, "calls", calls, raising=False)
    monkeypatch.setattr(subject, "offline", offline, raising=False)
    names = [*FAKE_FEATURES, "cpgptgrimage3", *PROXY_FEATURES.grimage2]
    monkeypatch.setattr(
        subject, "test_models", _verified_models(tmp_path / "hub", names), raising=False
    )
    return subject


def _counts(columns: list[str]) -> pd.DataFrame:
    values = np.arange(1, 3 * len(columns) + 1, dtype="int64").reshape(3, len(columns))
    return pd.DataFrame(values, index=pd.Index(["s1", "s2", "s3"]), columns=pd.Index(columns))


def _age() -> pd.Series:
    return pd.Series([50.0, 60.0, 70.0], index=pd.Index(["s1", "s2", "s3"]))


def _female() -> pd.Series:
    return pd.Series([1.0, 0.0, 1.0], index=pd.Index(["s1", "s2", "s3"]))


def _adata(scorer, features: pd.DataFrame, *, human: bool = False, sex: bool = True):
    """Return the scorer's median-imputed AnnData for three samples aged 50, 60 and 70."""
    return scorer.build_adata(
        features,
        age=_age(),
        female=_female() if sex else None,
        species_human=human,
        imputer_strategy="median",
    )


def test_tage_is_rescaled_to_human_years_and_mortality_is_not(scorer) -> None:
    """The 48 mouse-scaled months from pyaging become 122.5 human years; log10 HR is unchanged."""
    adata = _adata(scorer, _counts(["ENSG00000141510", "ENSG00000012048"]), human=True)
    scores, _ = scorer.score_clocks(
        adata, ("tage_chronoage", "tage_mortality"), CONFIG, models=scorer.test_models
    )
    assert scores["tage_chronoage"].tolist() == pytest.approx([122.5] * 3, abs=1e-12)
    assert scores["tage_mortality"].tolist() == [0.25] * 3


def test_repository_clock_ids_index_the_scores(scorer) -> None:
    """Score columns are repository ids in request order, rows are the samples."""
    adata = _adata(scorer, _counts(["ENSG00000141510", "ENSG00000012048"]), human=True)
    clocks = ("tage_mortality", "tage_chronoage", "pasta_reg", "pasta")
    scores, fill = scorer.score_clocks(adata, clocks, CONFIG, models=scorer.test_models)
    assert scores.columns.tolist() == list(clocks)
    assert scores.index.tolist() == ["s1", "s2", "s3"]
    assert scorer.calls == ["tagemortality", "tage", "reg", "pasta"]
    assert set(fill["clock"]) == set(clocks)
    assert fill.columns.tolist() == list(scorer.FILL_REPORT_COLUMNS)


def test_human_species_column_is_one_for_every_sample(scorer) -> None:
    """Without ``human`` = 1 pyaging would score the cohort as mouse."""
    counts = _counts(["ENSG00000141510"])
    human = _adata(scorer, counts, human=True)
    assert human[:, "human"].X.ravel().tolist() == [1.0, 1.0, 1.0]
    other = _adata(scorer, counts)
    assert "human" not in other.var_names
    assert other.var_names.tolist() == ["ENSG00000141510", "age", "female"]


def test_missing_rna_counts_are_refused(scorer) -> None:
    """A median-filled count is invisible to tAge fill accounting (mouse Entrez features)."""
    counts = _counts(["ENSG00000141510", "ENSG00000012048"]).astype(float)
    counts.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="counts must not be missing"):
        _adata(scorer, counts, human=True)


def test_tage_reference_group_is_refused(scorer) -> None:
    """The tAge clocks centre on the whole cohort; a reference group is never set."""
    adata = _adata(scorer, _counts(["ENSG00000141510"]), human=True)
    adata.obs["tage_reference_group"] = [1, 0, 0]
    with pytest.raises(ValueError, match="tage_reference_group"):
        scorer.score_clocks(adata, ("tage_chronoage",), CONFIG, models=scorer.test_models)
    assert scorer.calls == []


def test_ensembl_version_suffixes_are_stripped(scorer) -> None:
    """``ENSG00000141510.17`` must reach Pasta and tAge as ``ENSG00000141510``."""
    adata = _adata(scorer, _counts(["ENSG00000141510.17", "ENSG00000012048.23", "cg1"]), human=True)
    assert adata.var_names.tolist()[:3] == ["ENSG00000141510", "ENSG00000012048", "cg1"]
    _, fill = scorer.score_clocks(adata, ("pasta",), CONFIG, models=scorer.test_models)
    assert fill["features_filled_absent"].tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        _adata(scorer, _counts(["ENSG00000141510.17", "ENSG00000141510.18"]), human=True)


def _blood(columns: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(columns, index=pd.Index(["s1", "s2", "s3"]))


@pytest.mark.parametrize(
    "crp",
    [pytest.param(None, id="column_absent"), pytest.param([np.nan] * 3, id="all_values_missing")],
)
def test_missing_phenoage_input_fails_before_prediction(scorer, crp) -> None:
    """PhenoAge has no reference values and pyaging would substitute 0, so the run fails.

    An all-missing column is dropped like an absent one, never median-filled to zero.
    """
    blood = {"albumin": [40.0, 41.0, 42.0], "creatinine": [80.0, 81.0, 82.0]}
    if crp is not None:
        blood["c_reactive_protein"] = crp
    adata = _adata(scorer, _blood(blood))
    assert "c_reactive_protein" not in adata.var_names
    with pytest.raises(scorer.MissingNoReferenceInputError, match="c_reactive_protein"):
        scorer.score_clocks(adata, ("phenoage",), CONFIG, models=scorer.test_models)
    assert scorer.calls == []


def test_fill_report_counts_one_median_cell_and_one_absent_feature(scorer) -> None:
    """Layer 1 fills one cell in s2; layer 2 fills the absent glucose column for all."""
    adata = _adata(
        scorer, _blood({"albumin": [40.0, np.nan, 42.0], "creatinine": [80.0, 81.0, 82.0]})
    )
    assert adata[:, "albumin"].X.ravel().tolist() == [40.0, 41.0, 42.0]
    scores, fill = scorer.score_clocks(adata, ("kdm",), CONFIG, models=scorer.test_models)
    assert scores.columns.tolist() == ["kdm"]
    fill = fill.set_index("sample")
    assert fill["clock"].unique().tolist() == ["kdm"]
    assert fill["features_total"].tolist() == [5, 5, 5]
    assert fill["features_filled_absent"].tolist() == [1, 1, 1]
    assert fill["features_filled_median"].tolist() == [0, 1, 0]
    assert fill["reference_sex"].tolist() == [False, False, False]


def test_partially_observed_sex_is_median_filled_and_counted(scorer) -> None:
    """Missing sex values are layer-1 filled like any supplied feature."""
    female = pd.Series([1.0, np.nan, 0.0, 1.0], index=pd.Index(["a", "b", "c", "d"]))
    adata = scorer.build_adata(
        pd.DataFrame({"albumin": [40.0, 41.0, 42.0, 43.0]}, index=pd.Index(["a", "b", "c", "d"])),
        age=pd.Series([50.0, 60.0, 70.0, 80.0], index=pd.Index(["a", "b", "c", "d"])),
        female=female,
        species_human=False,
        imputer_strategy="median",
    )
    assert adata[:, "female"].X.ravel().tolist() == [1.0, 1.0, 0.0, 1.0]
    _, fill = scorer.score_clocks(adata, ("hd",), CONFIG, models=scorer.test_models)
    assert fill.set_index("sample")["features_filled_median"].tolist() == [0, 1, 0, 0]
    assert not fill["reference_sex"].any()


def test_missing_sex_column_uses_reference_sex_and_says_so(scorer) -> None:
    """A cohort without deposited sex scores with pyaging's reference sex, flagged."""
    adata = _adata(
        scorer, _blood({"albumin": [40.0, 41.0, 42.0], "creatinine": [80.0, 81.0, 82.0]}), sex=False
    )
    assert "female" not in adata.var_names
    _, fill = scorer.score_clocks(adata, ("hd", "kdm"), CONFIG, models=scorer.test_models)
    by_clock = fill.groupby("clock")["reference_sex"].all()
    assert by_clock.to_dict() == {"hd": True, "kdm": True}
    assert fill.loc[fill["clock"] == "hd", "features_filled_absent"].tolist() == [1, 1, 1]


def test_build_adata_requires_aligned_finite_inputs(scorer) -> None:
    """Age and sex must index the same samples as the features."""
    features = _blood({"albumin": [40.0, 41.0, 42.0]})
    with pytest.raises(ValueError, match="index"):
        scorer.build_adata(
            features,
            age=_age().iloc[::-1],
            female=None,
            species_human=False,
            imputer_strategy="median",
        )
    with pytest.raises(ValueError, match="reserved"):
        _adata(scorer, features.assign(age=1.0), sex=False)


def test_cpgpt_head_input_has_the_exact_24_column_order(scorer) -> None:
    """The head input holds age, seven GrimAge2 proxies and 16 CpGPT proxies in pyaging's order."""
    index = pd.Index(["s1", "s2", "s3"])
    grimage2 = pd.DataFrame(
        {name: [1.0, 2.0, 3.0] for name in PROXY_FEATURES.grimage2}, index=index
    )
    proteins = pd.DataFrame(
        {name: [0.1, 0.2, 0.3] for name in reversed(PROXY_FEATURES.proteins)},
        index=index[::-1],
    )
    head = scorer.cpgptgrimage3_head_input(_age(), grimage2, proteins, PROXY_FEATURES)
    assert head.columns.tolist() == list(PROXY_FEATURES.head)
    assert len(PROXY_FEATURES.head) == 24
    assert PROXY_FEATURES.head[:7] == (
        "age",
        "grimage2timp1",
        "grimage2packyrs",
        "grimage2logcrp",
        "grimage2adm",
        "grimage2leptin",
        "grimage2gdf15",
    )
    assert PROXY_FEATURES.head[-1] == "cpgpt_il5"
    assert head["age"].tolist() == [50.0, 60.0, 70.0]
    with pytest.raises(scorer.MissingNoReferenceInputError, match="cpgpt_il5"):
        scorer.cpgptgrimage3_head_input(
            _age(), grimage2, proteins.drop(columns="cpgpt_il5"), PROXY_FEATURES
        )
    with pytest.raises(ValueError, match="samples"):
        scorer.cpgptgrimage3_head_input(_age(), grimage2, proteins.iloc[:2], PROXY_FEATURES)


def test_cpgptgrimage3_is_scored_from_proxies_and_needs_them(scorer) -> None:
    """The scorer predicts proxies from the betas, then scores the head on 24 columns."""
    betas = pd.DataFrame(
        {"cg1": [0.1, 0.2, 0.3], "cg2": [0.5, 0.6, 0.7]}, index=pd.Index(["s1", "s2", "s3"])
    )
    adata = _adata(scorer, betas)
    with pytest.raises(ValueError, match="proxies"):
        scorer.score_clocks(adata, ("cpgptgrimage3",), CONFIG, models=scorer.test_models)
    proteins = pd.DataFrame(
        {name: [0.1, np.nan, 0.3] for name in PROXY_FEATURES.proteins},
        index=pd.Index(["s1", "s2", "s3"]),
    )
    scores, fill = scorer.score_clocks(
        adata,
        ("grimage2", "cpgptgrimage3"),
        CONFIG,
        models=scorer.test_models,
        proxies=proteins,
    )
    assert scores.columns.tolist() == ["grimage2", "cpgptgrimage3"]
    assert scorer.calls == ["grimage2", *PROXY_FEATURES.grimage2, "cpgptgrimage3"]
    labels = scorer.fill_report_clocks(("grimage2", "cpgptgrimage3"), CONFIG)
    assert labels == (
        "grimage2",
        *(f"cpgptgrimage3.{proxy}" for proxy in PROXY_FEATURES.grimage2),
        "cpgptgrimage3",
    )
    assert fill["clock"].drop_duplicates().tolist() == list(labels)
    assert (fill["clock"].value_counts() == 3).all()
    head = fill[fill["clock"] == "cpgptgrimage3"].set_index("sample")
    assert head["features_total"].tolist() == [24, 24, 24]
    assert head["features_filled_median"].tolist() == [0, 16, 0]
    # The fake head score sums its 24 inputs. For s1 these are age 50, seven GrimAge2
    # proxies (each cg1 + age) and 16 CpGPT proxies of 0.1.
    expected_s1 = 50.0 + 7 * (0.1 + 50.0) + 16 * 0.1
    assert scores.loc["s1", "cpgptgrimage3"] == pytest.approx(expected_s1)


def test_cpgptgrimage3_refuses_a_contract_that_differs_from_the_model(scorer) -> None:
    """The configured head order must equal the cpgptgrimage3 model's features."""
    from hrgaming.configuration import CpGPTProxyFeatures

    head = PROXY_FEATURES.head
    swapped = CpGPTProxyFeatures(head=(head[0], head[2], head[1], *head[3:]))
    betas = pd.DataFrame({"cg1": [0.1, 0.2, 0.3]}, index=pd.Index(["s1", "s2", "s3"]))
    adata = _adata(scorer, betas)
    proteins = pd.DataFrame(
        {name: [0.1, 0.2, 0.3] for name in PROXY_FEATURES.proteins}, index=adata.obs_names
    )
    with pytest.raises(ValueError, match="cpgpt_proxy_features"):
        scorer.score_clocks(
            adata,
            ("cpgptgrimage3",),
            replace(CONFIG, cpgpt_proxy_features=swapped),
            models=scorer.test_models,
            proxies=proteins,
        )


def test_proxies_table_is_read_with_string_sample_identifiers(scorer, tmp_path) -> None:
    """The scoring CLI reads the CpGPT proxies table keyed by its identifier column."""
    path = tmp_path / "proxies.csv"
    path.write_text("sample_id,cpgpt_il5\n0012,0.5\nGSM1,-1.25\n")
    proxies = scorer.read_proxies(path)
    assert proxies.index.tolist() == ["0012", "GSM1"]
    assert proxies["cpgpt_il5"].tolist() == [0.5, -1.25]


def test_range_report_counts_without_altering_values(scorer) -> None:
    """Values outside pyaging's registry range are reported, never clipped."""
    adata = _adata(
        scorer, _blood({"albumin": [4.0, 41.0, 420.0], "creatinine": [80.0, 81.0, 82.0]})
    )
    report = scorer.range_report(adata, "bloodchem").set_index("feature")
    assert report.loc["albumin", ["n_below", "n_above"]].tolist() == [1, 1]
    assert report.loc["albumin", ["min", "max"]].tolist() == [4.0, 420.0]
    assert report.loc["albumin", ["registry_low", "registry_high"]].tolist() == [10.0, 70.0]
    assert report.loc["age", ["n_below", "n_above"]].tolist() == [0, 0]
    assert adata[:, "albumin"].X.ravel().tolist() == [4.0, 41.0, 420.0]
    betas = _adata(
        scorer,
        pd.DataFrame(
            {"cg1": [0.1, 1.2, 0.3], "cg2": [0.5, 0.6, 0.7]}, index=pd.Index(["s1", "s2", "s3"])
        ),
    )
    dnam = scorer.range_report(betas, "dnam").set_index("feature")
    assert dnam.loc["cg1", "n_above"] == 1
    assert "cg2" not in dnam.index


def test_score_cohort_writes_contract_tables(scorer, tmp_path: Path) -> None:
    """Scores, fill, feature-fill, and range reports publish as one group."""
    output = tmp_path / "bloodchem" / "NHANES_III.csv"
    requested: list[object] = []

    def load(needed):
        requested.append(needed)
        frame = _blood({"albumin": [40.0, np.nan, 42.0], "creatinine": [80.0, 81.0, 82.0]})
        return scorer.CohortInputs(frame, _age(), _female())

    result = scorer.score_cohort(
        load, modality="bloodchem", clock_ids=("kdm",), config=CONFIG, models=scorer.test_models
    )
    assert requested == [None]
    table = pd.DataFrame({"sampleID": ["s1", "s2", "s3"], "kdm": result.scores["kdm"].to_numpy()})
    written = scorer.publish_scores(table, result, output)
    assert [path.name for path in written] == [
        "NHANES_III.csv",
        "NHANES_III_fill_report.csv",
        "NHANES_III_feature_fill_report.csv",
        "NHANES_III_range_report.csv",
    ]
    feature_fill = pd.read_csv(output.with_name("NHANES_III_feature_fill_report.csv"))
    assert feature_fill.to_dict("records") == [
        {"clock": "kdm", "feature": "glucose", "layer": "absent", "n_samples": 3},
        {"clock": "kdm", "feature": "albumin", "layer": "median", "n_samples": 1},
    ]


def test_score_cohort_reads_only_the_features_the_clocks_use(scorer, monkeypatch) -> None:
    """DNAm reads the union of model CpGs; RNA the tAge map's genes plus Pasta's."""
    requested: list[object] = []

    def load(needed):
        requested.append(needed)
        frame = pd.DataFrame(
            {"cg1": [0.1, 0.2, 0.3], "cg2": [0.5, 0.6, 0.7], "cg3": [0.2, 0.2, 0.2]},
            index=pd.Index(["s1", "s2", "s3"]),
        )
        return scorer.CohortInputs(frame, _age(), _female())

    scorer.score_cohort(
        load,
        modality="dnam",
        clock_ids=("grimage2", "altumage"),
        config=CONFIG,
        models=scorer.test_models,
    )
    assert requested == [frozenset({"cg1", "cg2", "cg3", "female", "age"})]
    monkeypatch.setattr(scorer, "tage_input_genes", lambda _name, _models: frozenset({"ENSG1"}))
    needed = scorer.needed_features("transcriptomic", ("tage_chronoage", "pasta"), CONFIG, None)
    assert needed == {
        "ENSG1",
        "ENSG00000141510",
        "ENSG00000012048",
    }
    assert scorer.needed_features("bloodchem", ("kdm",), CONFIG, None) is None


def test_matrix_readers_return_only_requested_rows(tmp_path: Path) -> None:
    """The beta and RNA readers take a feature set and read nothing else."""
    from hrgaming.geo_cohorts import read_beta_matrix, write_beta_matrix
    from hrgaming.tcga_skcm.rna import read_rna_counts, write_rna_counts

    betas = pd.DataFrame(
        [[0.1, 0.2, np.nan], [0.4, 0.5, 0.6]],
        index=pd.Index(["S1", "S2"], name="sample"),
        columns=pd.Index(["cg01", "cg02", "cg03"], name="cpg"),
    )
    write_beta_matrix(betas, tmp_path / "betas.parquet")
    subset = read_beta_matrix(tmp_path / "betas.parquet", {"cg03", "cg01", "cg99"})
    pd.testing.assert_frame_equal(subset, betas.loc[:, ["cg01", "cg03"]])
    counts = pd.DataFrame(
        {"S1": [1, 2, 3], "S2": [4, 5, 6]},
        index=pd.Index(["ENSG1", "ENSG2", "ENSG3"], name="ensembl_gene_id"),
        dtype="int64",
    )
    write_rna_counts(counts, tmp_path / "counts.parquet")
    genes = read_rna_counts(tmp_path / "counts.parquet", {"ENSG2"})
    assert genes.index.tolist() == ["S1", "S2"] and genes.index.name == "sample_id"
    assert genes.columns.tolist() == ["ENSG2"] and genes["ENSG2"].tolist() == [2, 5]
    assert genes.dtypes.tolist() == [np.dtype("int64")]


def test_nhanes_inputs_keep_identity_and_time_origin_out_of_the_features() -> None:
    """Only clinical columns become features; time_origin and the outcome never do."""
    from hrgaming.nhanes import IDENTITY_COLUMNS
    from hrgaming.scoring.pyaging import nhanes_inputs

    inputs = pd.DataFrame(
        {
            "sampleID": ["1991_1", "1991_2"],
            "wave_year": [1991, 1991],
            "age": [45.0, 80.0],
            "female": [1.0, 0.0],
            "time": [120, 60],
            "event": [0, 1],
            "time_origin": ["examination", "interview"],
            "albumin": [40.0, 41.0],
            "creatinine": [80.0, 81.0],
        }
    )
    assert "time_origin" in IDENTITY_COLUMNS
    cohort = nhanes_inputs(inputs)
    assert cohort.features.columns.tolist() == ["albumin", "creatinine"]
    assert cohort.features.index.tolist() == ["1991_1", "1991_2"]
    assert cohort.age.tolist() == [45.0, 80.0]
    assert cohort.female is not None
    assert cohort.female.tolist() == [1.0, 0.0]


def test_nhanes_time_origins_are_published_beside_the_scores(scorer, tmp_path: Path) -> None:
    """NHANES scores carry each respondent's follow-up origin in a companion table."""
    from hrgaming.processed_checkpoint import time_origin_name

    inputs = pd.DataFrame(
        {
            "sampleID": ["s1", "s2", "s3"],
            "time_origin": ["examination", "interview", "examination"],
        }
    )
    origins = scorer.nhanes_time_origins(inputs)
    assert origins.columns.tolist() == ["sampleID", "time_origin"]
    assert origins["time_origin"].tolist() == ["examination", "interview", "examination"]
    with pytest.raises(ValueError, match="time_origin"):
        scorer.nhanes_time_origins(inputs.assign(time_origin=["examination", "", "interview"]))

    output = tmp_path / "bloodchem" / "NHANES_III.csv"
    result = scorer.score_cohort(
        lambda _needed: scorer.CohortInputs(
            _blood({"albumin": [40.0, 41.0, 42.0], "creatinine": [80.0, 81.0, 82.0]}),
            _age(),
            _female(),
        ),
        modality="bloodchem",
        clock_ids=("kdm",),
        config=CONFIG,
        models=scorer.test_models,
    )
    table = pd.DataFrame({"sampleID": ["s1", "s2", "s3"], "kdm": result.scores["kdm"].to_numpy()})
    written = scorer.publish_scores(table, result, output, time_origins=origins)
    companion = output.with_name("NHANES_III_time_origin.csv")
    assert companion.as_posix().endswith(time_origin_name("bloodchem/NHANES_III.csv"))
    assert written[-1] == companion
    assert pd.read_csv(companion).equals(origins)
    with pytest.raises(ValueError, match="follow the scores rows"):
        scorer.publish_scores(table, result, output, time_origins=origins.iloc[::-1])


def test_geo_inputs_code_sex_and_follow_the_phenotype(tmp_path: Path) -> None:
    """Deposited sex codes female as 1/0/NaN; no deposited sex means pyaging's reference."""
    from hrgaming.geo_cohorts import write_beta_matrix
    from hrgaming.scoring.pyaging import geo_inputs

    betas = pd.DataFrame(
        {"cg1": [0.1, 0.2, 0.3]}, index=pd.Index(["GSM3", "GSM1", "GSM2"], name="gsm")
    )
    write_beta_matrix(betas, tmp_path / "betas.parquet")
    phenotype = pd.DataFrame(
        {
            "gsm": ["GSM1", "GSM2", "GSM3"],
            "age": [50.0, np.nan, 70.0],
            "sex": ["female", "male", None],
        }
    )
    phenotype.to_csv(tmp_path / "pheno.csv", index=False)
    features, age, female = astuple(
        geo_inputs("GSE1", tmp_path / "betas.parquet", tmp_path / "pheno.csv")
    )
    assert features.index.tolist() == ["GSM1", "GSM2", "GSM3"]
    assert features["cg1"].tolist() == [0.2, 0.3, 0.1]
    assert age.index.equals(features.index) and np.isnan(age["GSM2"])
    assert female is not None
    assert female.tolist()[:2] == [1.0, 0.0] and np.isnan(female["GSM3"])
    phenotype.assign(sex=None).to_csv(tmp_path / "pheno.csv", index=False)
    assert geo_inputs("GSE1", tmp_path / "betas.parquet", tmp_path / "pheno.csv").female is None
    phenotype.iloc[:2].to_csv(tmp_path / "pheno.csv", index=False)
    with pytest.raises(ValueError, match="samples differ"):
        geo_inputs("GSE1", tmp_path / "betas.parquet", tmp_path / "pheno.csv")


class _FakeHub:
    """Fake pyaging Hub boundary over a fake cache, with one per-clock repo and one fallback."""

    CLOCKS_OWNER = "pyaging"

    class PyAgingHubError(RuntimeError):
        pass

    def __init__(self, root: Path) -> None:
        self.root = root
        self.revisions: list[str] = []
        self.weights = {
            "phenoage": pin_snapshot(root, "pyaging/phenoage", "a" * 40, "phenoage.pt", b"pheno"),
            "grimage2": pin_snapshot(
                root, "lucascamillomd/pyaging-data", "b" * 40, "grimage2.pt", b"grim"
            ),
            "tage": pin_snapshot(root, "pyaging/tage", "c" * 40, "tage.pt", b"tage"),
        }
        self.extra = {
            ("pyaging/phenoage", "config.json"): pin_snapshot(
                root, "pyaging/phenoage", "a" * 40, "config.json", b"{}"
            ),
            ("pyaging/tage", "config.json"): pin_snapshot(
                root, "pyaging/tage", "c" * 40, "config.json", b"{}"
            ),
            ("pyaging/tage", "tage_gene_mapping.csv.gz"): pin_snapshot(
                root, "pyaging/tage", "c" * 40, "tage_gene_mapping.csv.gz", b"map"
            ),
        }

    def download_clock_weights(self, clock_name: str, _dir: str) -> str:
        self.revisions.append(os.environ["PYAGING_DATA_REVISION"])
        return str(self.weights[clock_name])

    def download_hf_file(self, filename: str, *_args, repo_id: str) -> str:
        self.revisions.append(os.environ["PYAGING_DATA_REVISION"])
        if (repo_id, filename) not in self.extra:
            raise self.PyAgingHubError(f"{repo_id}/{filename} not found")
        return str(self.extra[(repo_id, filename)])


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _FakeHub:
    """Route the pin recorder through a fake Hub cache."""
    fake = _FakeHub(tmp_path / "hub")
    monkeypatch.setattr(models, "_hub", lambda: fake)

    monkeypatch.setattr(
        models,
        "_download_pinned",
        lambda repo_id, filename, commit: hub_snapshot(fake.root, repo_id, commit, filename),
    )
    return fake


def test_tage_gene_map_is_rechecked_and_prediction_runs_offline(scorer) -> None:
    """The gene map pyaging reads is re-checked first; every prediction runs offline."""
    adata = _adata(scorer, _counts(["ENSG00000141510"]), human=True)
    scorer.score_clocks(adata, ("pasta",), CONFIG, models=scorer.test_models)
    assert scorer.offline == [True]
    assert os.environ.get("HF_HUB_OFFLINE") != "1"
    mapping = scorer.test_models["tage"][1]
    mapping.path.write_bytes(mapping.path.read_bytes() + b"x")
    with pytest.raises(models.ModelPinError, match=r"tage_gene_mapping\.csv\.gz"):
        scorer.score_clocks(adata, ("tage_chronoage",), CONFIG, models=scorer.test_models)
    assert scorer.calls == ["pasta"]
    with pytest.raises(models.ModelPinError, match="verified"):
        scorer.score_clocks(adata, ("pasta",), CONFIG)


@pytest.mark.skipif(
    os.environ.get("HRGAMING_RUN_MODEL_SMOKE") != "1",
    reason="downloads pyaging models; set HRGAMING_RUN_MODEL_SMOKE=1",
)
def test_pyaging_real_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """PhenoAge on pyaging's two published example rows equals pyaging's own output."""
    pyaging = pytest.importorskip("pyaging")
    from hrgaming.scoring import pyaging as subject

    monkeypatch.setenv("PYAGING_DATA_REVISION", CONFIG.revision)
    # pyaging publishes this example only as a pickle; it comes from the pinned
    # revision of pyaging's own data repository and is read only in this opt-in smoke.
    # The example is copied into ``dir``, so keep it out of the working tree.
    example = pd.read_pickle(
        pyaging.data.download_example_data(
            "blood_chemistry_example", dir=str(tmp_path), verbose=False
        )
    ).iloc[:2]
    reference = pyaging.pp.df_to_adata(example, imputer_strategy="median", verbose=False)
    pyaging.pred.predict_age(reference, "phenoage", dir=str(tmp_path), verbose=False)
    features = example.drop(columns=[name for name in ("age", "female") if name in example])
    female = example["female"].astype(float) if "female" in example else None
    adata = subject.build_adata(
        features,
        age=example["age"].astype(float),
        female=female,
        species_human=False,
        imputer_strategy=CONFIG.imputer_strategy,
    )
    verified = models.verify_model_pins(
        Path(__file__).parents[1] / "config/pyaging_models.json",
        CONFIG.revision,
        clocks=("phenoage",),
    )
    scores, _ = subject.score_clocks(adata, ("phenoage",), CONFIG, models=verified)
    np.testing.assert_allclose(
        scores["phenoage"].to_numpy(), reference.obs["phenoage"].to_numpy(), rtol=0, atol=1e-9
    )


MGH_SCHEMA = Path(__file__).parents[1] / "config/schemas/MGH_COVID19.schema.yaml"
MGH_INPUT_MAP = Path(__file__).parents[1] / "config/schemas/mgh_covid19_inputs.yaml"
MGH_CLOCKS = (
    "organage_conventional",
    "organage_conventional_mortality",
    "organage_organismal",
    "organage_organismal_mortality",
)


def _mgh_inputs() -> pd.DataFrame:
    """Return three day-0 patients with identity columns followed by two measured proteins."""
    return pd.DataFrame(
        {
            "sampleID": ["001", "002", "003"],
            "age": [27.0, 57.0, 85.0],
            "age_band": ["20-34", "50-64", "80+"],
            "time": [28, 3, 28],
            "event": [0, 1, 0],
            "covid": [1, 0, 1],
            "IL6": [1.0, 2.0, np.nan],
            "CXCL8": [0.5, 0.25, 0.125],
        }
    )


def test_mgh_inputs_excludes_identity_columns() -> None:
    """Only protein columns become features; age is the covariate and no sex is deposited."""
    from hrgaming.mgh_covid import IDENTITY_COLUMNS
    from hrgaming.scoring.pyaging import mgh_inputs

    cohort = mgh_inputs(_mgh_inputs())
    assert set(cohort.features.columns).isdisjoint(IDENTITY_COLUMNS)
    assert cohort.features.columns.tolist() == ["IL6", "CXCL8"]
    assert cohort.features.index.tolist() == ["001", "002", "003"]
    assert cohort.age.tolist() == [27.0, 57.0, 85.0]
    assert cohort.female is None


def _mgh_args(tmp_path: Path, output: Path, input_map: Path | None):
    import argparse

    matrix = tmp_path / "clock_inputs.parquet"
    _mgh_inputs().to_parquet(matrix, engine="pyarrow")
    return argparse.Namespace(
        cohort="olink",
        dataset="MGH_COVID19",
        matrix=matrix,
        schema=MGH_SCHEMA,
        proxies=None,
        input_map=input_map,
        output=output,
    )


def _expected_digests(scorer) -> dict[str, str]:
    absent = {
        "organage_conventional": ["ABSENT1"],
        "organage_conventional_mortality": ["ABSENT1"],
        "organage_organismal": ["ABSENT2"],
        "organage_organismal_mortality": ["ABSENT2"],
    }
    return {clock: scorer.absent_feature_digest(names, []) for clock, names in absent.items()}


def _input_map(tmp_path: Path, expected: dict[str, str]) -> Path:
    """Write a copy of the MGH input map that declares ``expected`` absent-feature digests."""
    import yaml

    document = yaml.safe_load(MGH_INPUT_MAP.read_text(encoding="utf-8"))
    document["expected_absent_sha256"] = expected
    path = tmp_path / "mgh_inputs.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_olink_scores_publish_when_the_absent_features_match(scorer, tmp_path: Path) -> None:
    """With the expected digests, the olink branch scores and publishes the schema table."""
    output = tmp_path / "proteomic" / "MGH_COVID19.csv"
    input_map = _input_map(tmp_path, _expected_digests(scorer))
    table = scorer._score_command(
        _mgh_args(tmp_path, output, input_map),
        None,
        CONFIG,
        "proteomic",
        MGH_CLOCKS,
        scorer.test_models,
    )
    assert table.columns.tolist()[-4:] == list(MGH_CLOCKS)
    assert pd.read_csv(output, dtype={"sampleID": str})["sampleID"].tolist() == [
        "001",
        "002",
        "003",
    ]
    assert output.with_name("MGH_COVID19_fill_report.csv").exists()


def test_all_missing_clock_feature_column_fails(
    scorer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An all-NaN clock feature column would be dropped as absent, so it raises before scoring."""
    output = tmp_path / "proteomic" / "MGH_COVID19.csv"
    input_map = _input_map(tmp_path, _expected_digests(scorer))
    args = _mgh_args(tmp_path, output, input_map)
    inputs = _mgh_inputs()
    inputs["IL6"] = np.nan
    inputs.to_parquet(args.matrix, engine="pyarrow")
    with pytest.raises(ValueError, match=r"entirely missing: IL6"):
        scorer._score_command(args, None, CONFIG, "proteomic", MGH_CLOCKS, scorer.test_models)
    assert not output.parent.exists()
    assert scorer.calls == []


def test_mgh_scores_must_be_finite(scorer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A NaN score raises before anything is published."""
    output = tmp_path / "proteomic" / "MGH_COVID19.csv"
    input_map = _input_map(tmp_path, _expected_digests(scorer))
    real = scorer.score_cohort

    def nan_scores(*args, **kwargs):
        result = real(*args, **kwargs)
        scores = result.scores.copy()
        scores.iloc[1, 0] = np.nan
        return replace(result, scores=scores)

    monkeypatch.setattr(scorer, "score_cohort", nan_scores)
    with pytest.raises(ValueError, match=r"organage_conventional.*finite"):
        scorer._score_command(
            _mgh_args(tmp_path, output, input_map),
            None,
            CONFIG,
            "proteomic",
            MGH_CLOCKS,
            scorer.test_models,
        )
    assert not output.parent.exists()


def test_proteomic_needed_features_and_range_type(scorer) -> None:
    """Proteomic needed-features are the model features; ranges use pyaging's proteomics type.

    The olink loader ignores them and reads every column of the parquet.
    """
    assert scorer._REGISTRY_DATA_TYPES["proteomic"] == "proteomics"
    needed = scorer.needed_features("proteomic", MGH_CLOCKS, CONFIG, scorer.test_models)
    assert needed == {"IL6", "CXCL8", "ABSENT1", "ABSENT2"}


def test_olink_requires_the_input_map(scorer, tmp_path: Path) -> None:
    """Without ``--input-map`` the olink branch fails before scoring or publishing."""
    output = tmp_path / "proteomic" / "MGH_COVID19.csv"
    with pytest.raises(ValueError, match="--input-map"):
        scorer._score_command(
            _mgh_args(tmp_path, output, None),
            None,
            CONFIG,
            "proteomic",
            MGH_CLOCKS,
            scorer.test_models,
        )
    assert not output.parent.exists()
    assert scorer.calls == []
