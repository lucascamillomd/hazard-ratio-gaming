"""CpGPT 0.0.13 protein proxies for cpgptgrimage3: inputs, pins, seeds, and reports."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from _data_scoring_support import hub_snapshot, log_arguments, pin_snapshot

from hrgaming.configuration import load_analysis
from hrgaming.scoring import models

ANALYSIS = load_analysis()
CONFIG = ANALYSIS.cpgpt
PROTEINS = ANALYSIS.pyaging.cpgpt_proxy_features.proteins
DNA_LLM = "nucleotide-transformer-v2-500m-multi-species"
EMBEDDING_SIZE = 1024
EMBEDDINGS = f"dna_embeddings/homo_sapiens/{DNA_LLM}/2001bp_dna_embeddings.mmap"
# Model-vocabulary CpGs and their loci; cg9 is on the array but not in the vocabulary.
LOCI = {"cg1": "1:100", "cg2": "1:200", "cg3": "2:300", "cg4": "2:400", "cg9": "2:500"}
VOCABULARY = ["cg1", "cg2", "cg3", "cg4"]
# The model's output vocabulary puts two unused outputs around the 16 proxies, which are
# reversed, so the scorer must select the proxies by name rather than position.
OUTPUTS = ["cpgpt_unused_a", *reversed(PROTEINS), "cpgpt_unused_b"]


def _sqlitedict(path: Path, values: dict) -> bytes:
    sqlitedict = pytest.importorskip("sqlitedict")
    with sqlitedict.SqliteDict(path, autocommit=True) as db:
        db.update(values)
    return path.read_bytes()


def _cpgpt_files(root: Path) -> dict[str, tuple[str, str, bytes]]:
    """Return small stand-in CpGPT files, mapping each role to (repo_id, filename, bytes)."""
    build = root / "build"
    build.mkdir(parents=True)
    index = {LOCI[cpg]: row for row, cpg in enumerate(LOCI)}
    # Three spare rows follow the indexed ones, as in the preallocated real file.
    table = np.arange((len(index) + 3) * EMBEDDING_SIZE, dtype="float32").reshape(-1, 1024)
    ensembl = _sqlitedict(
        build / "ensembl_metadata.db",
        {
            "homo_sapiens": {
                "vocab": {"1": 0, "2": 1, "X": 2},
                "reverse_vocab": {0: "1", 1: "2", 2: "X"},
                DNA_LLM: {2001: index},
            },
            "mus_musculus": {"vocab": {"1": 0}, "reverse_vocab": {0: "1"}},
        },
    )
    illumina = _sqlitedict(
        build / "illumina_metadata.db",
        {"homo_sapiens": dict(LOCI), "processed_files": []},
    )
    config = (
        "data:\n"
        f"  dna_llm: {DNA_LLM}\n"
        "  dna_context_len: 2001\n"
        "  sorting_strategy: sorted_chromosome\n"
        "model:\n"
        "  net:\n"
        f"    d_dna_embedding: {EMBEDDING_SIZE}\n"
    ).encode()
    models_repo = "lucascamillomd/cpgpt-models"
    dependencies = "lucascamillomd/cpgpt-human-dependencies"
    return {
        "config": (models_repo, "config/proteins.yaml", config),
        "vocab": (
            models_repo,
            "vocab/proteins.json",
            json.dumps({"input": VOCABULARY, "output": OUTPUTS}).encode(),
        ),
        "checkpoint": (models_repo, "weights/proteins.ckpt", b"pickled lightning checkpoint"),
        "embeddings": (dependencies, EMBEDDINGS, table.tobytes()),
        "ensembl": (dependencies, "ensembl_metadata.db", ensembl),
        "illumina": (dependencies, "illumina_metadata.db", illumina),
    }


def _pins(files: dict[str, tuple[str, str, bytes]]) -> dict:
    repositories: dict[str, dict] = {}
    for repo_id, filename, payload in files.values():
        kind = "model" if repo_id.endswith("models") else "species"
        entry = repositories.setdefault(
            repo_id,
            {
                "repo_id": repo_id,
                "revision": ("a" if kind == "model" else "b") * 40,
                "resource": {"model": "proteins"} if kind == "model" else {"species": "human"},
                "artifacts": [],
            },
        )
        entry["artifacts"].append(
            {
                "filename": filename,
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {"repositories": list(repositories.values())}


@pytest.fixture
def cpgpt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Provide the CpGPT module with a fake Hub cache, verified stand-in files, and a fake model."""
    pytest.importorskip("cpgpt")
    from hrgaming.scoring import cpgpt as subject

    files = _cpgpt_files(tmp_path)
    pins = _pins(files)
    hub = tmp_path / "hub"
    for entry in pins["repositories"]:
        for artifact in entry["artifacts"]:
            payload = next(p for r, f, p in files.values() if f == artifact["filename"])
            pin_snapshot(hub, entry["repo_id"], entry["revision"], artifact["filename"], payload)

    monkeypatch.setattr(
        models,
        "_download_pinned",
        lambda repo_id, filename, commit: hub_snapshot(hub, repo_id, commit, filename),
    )
    pins_path = tmp_path / "cpgpt_artifacts.json"
    pins_path.write_text(json.dumps(pins))
    monkeypatch.setattr(subject, "test_pins", pins_path, raising=False)
    monkeypatch.setattr(subject, "test_files", subject.verify_cpgpt_pins(pins_path), raising=False)
    monkeypatch.setattr(subject, "real_load_model", subject._load_model, raising=False)
    loads: list[bool] = []

    def fake_load_model(_files, _config):
        loads.append(os.environ.get("HF_HUB_OFFLINE") == "1")
        return "model"

    monkeypatch.setattr(subject, "_load_model", fake_load_model)
    monkeypatch.setattr(subject, "test_model_loads", loads, raising=False)
    return subject


class FakeTrainer:
    """Fake trainer that records each CpGPT run and predicts output i as mean(meth) + i."""

    runs: ClassVar[list[dict]] = []

    def __init__(self, **kwargs) -> None:
        """Keep the trainer arguments."""
        self.kwargs = kwargs

    def predict(self, model, dataloaders, **kwargs):
        """Iterate CpGPT's real dataloader and record what the model would receive."""
        torch = pytest.importorskip("torch")
        run = {
            "trainer": self.kwargs,
            "predict": kwargs,
            "model": model,
            "dataset_seed": dataloaders.dataset.seed,
            "torch_seed": torch.initial_seed(),
            "offline": os.environ.get("HF_HUB_OFFLINE") == "1",
            "features": [],
            "embeddings": [],
        }
        outputs = []
        for batch in dataloaders:
            run["features"].append(batch["meth"].shape[1])
            run["embeddings"].append(batch["dna_embeddings"].numpy().copy())
            mean = torch.nanmean(batch["meth"], dim=1, keepdim=True)
            outputs.append(mean + torch.arange(len(OUTPUTS), dtype=torch.float32))
        self.runs.append(run)
        return {"pred_conditions": torch.cat(outputs)}


@pytest.fixture
def trainer(cpgpt, monkeypatch: pytest.MonkeyPatch) -> type[FakeTrainer]:
    """Replace CpGPT's trainer with :class:`FakeTrainer`, recording each run."""
    FakeTrainer.runs = []
    monkeypatch.setattr(cpgpt, "_trainer", FakeTrainer)
    return FakeTrainer


def _betas() -> pd.DataFrame:
    """Return three samples with vocabulary CpGs cg1, cg2, cg4 (no cg3) and off-vocabulary cg9."""
    return pd.DataFrame(
        {
            "cg9": [0.9, 0.9, 0.9],
            "cg4": [0.4, 0.5, 0.6],
            "cg1": [0.1, np.nan, 0.3],
            "cg2": [0.2, 0.3, 0.4],
        },
        index=pd.Index(["s1", "s2", "s3"], name="sample"),
    )


def _predict(cpgpt, work_root: Path, betas: pd.DataFrame | None = None, **kwargs):
    """Predict the head's proxies for ``betas`` (default :func:`_betas`) with the test files."""
    return cpgpt.predict_protein_proxies(
        _betas() if betas is None else betas,
        config=CONFIG,
        files=cpgpt.test_files,
        proteins=PROTEINS,
        work_root=work_root,
        **kwargs,
    )


def test_proxies_use_only_vocabulary_cpgs_on_cpu_and_return_the_head_proteins(
    cpgpt, trainer, tmp_path: Path
) -> None:
    """Inputs are the model's vocabulary CpGs; output is the head's 16 proxies by name."""
    result = _predict(cpgpt, tmp_path)
    (run,) = trainer.runs
    assert run["trainer"]["accelerator"] == "cpu"
    assert run["trainer"]["precision"] == CONFIG.precision == "32"
    assert run["trainer"]["devices"] == 1
    assert run["predict"] == {"predict_mode": "forward", "return_keys": ["pred_conditions"]}
    assert run["model"] == "model"
    assert set(run["features"]) == {3}
    assert result.proxies.columns.tolist() == list(PROTEINS)
    assert result.proxies.index.tolist() == ["s1", "s2", "s3"]
    # Each proxy is the fake's sample mean over cg1, cg2, cg4 plus its output index.
    means = np.array([np.mean([0.1, 0.2, 0.4]), np.mean([0.3, 0.5]), np.mean([0.3, 0.4, 0.6])])
    for name in PROTEINS:
        expected = means + OUTPUTS.index(name)
        np.testing.assert_allclose(result.proxies[name].to_numpy(), expected, rtol=1e-6)
    assert not list(tmp_path.glob("cpgpt-*"))


def test_only_the_cohorts_vocabulary_rows_of_the_embeddings_are_staged(cpgpt, trainer, tmp_path):
    """The model receives exactly the embedding rows of the CpGs it is given."""
    _predict(cpgpt, tmp_path)
    (run,) = trainer.runs
    source = np.frombuffer(cpgpt.test_files.embeddings.path.read_bytes(), dtype="float32")
    rows = source.reshape(-1, EMBEDDING_SIZE)
    # cg1, cg2, cg4 sit on index rows 0, 1, 3; sorted_chromosome keeps loci in order
    # within each chromosome, so each sample's rows are a permutation of these.
    delivered = np.concatenate(run["embeddings"])
    for sample in delivered:
        assert sorted(sample[:, 0].tolist()) == sorted(rows[[0, 1, 3], 0].tolist())


def test_seed_reaches_the_dataset_and_torch(cpgpt, trainer, tmp_path) -> None:
    """The configured seed seeds CpGPT's locus ordering and torch; an override replaces it."""
    for seed in (CONFIG.seed, CONFIG.repeatability_seed):
        _predict(cpgpt, tmp_path, seed=seed)
    assert [run["dataset_seed"] for run in trainer.runs] == [42, 7]
    assert [run["torch_seed"] for run in trainer.runs] == [42, 7]


def test_report_records_missing_inputs_and_seed(cpgpt, trainer, tmp_path) -> None:
    """The companion report gives the absent-vocabulary fraction and the seed per sample."""
    result = _predict(cpgpt, tmp_path)
    report = result.report.set_index("sample")
    assert result.report.columns.tolist() == list(cpgpt.REPORT_COLUMNS)
    assert report["vocabulary_cpgs"].tolist() == [4, 4, 4]
    assert report["absent_cpgs"].tolist() == [1, 1, 1]
    assert report["missing_values"].tolist() == [0, 1, 0]
    assert report["missing_input_fraction"].tolist() == [0.25, 0.25, 0.25]
    assert report["unobserved_fraction"].tolist() == [0.25, 0.5, 0.25]
    assert report["seed"].tolist() == [42, 42, 42]
    assert report["precision"].tolist() == ["32", "32", "32"]


def test_prediction_runs_offline_and_refuses_unmapped_vocabulary(
    cpgpt, trainer, tmp_path, monkeypatch
):
    """Staging, model loading, and inference never reach the Hub; a CpG without a locus fails."""
    staged: list[bool] = []
    stage = cpgpt._stage_dependencies

    def recording_stage(*args, **kwargs):
        staged.append(os.environ.get("HF_HUB_OFFLINE") == "1")
        return stage(*args, **kwargs)

    monkeypatch.setattr(cpgpt, "_stage_dependencies", recording_stage)
    _predict(cpgpt, tmp_path)
    assert staged == [True]
    assert cpgpt.test_model_loads == [True]
    assert trainer.runs[0]["offline"]
    assert os.environ.get("HF_HUB_OFFLINE") != "1"
    with pytest.raises(ValueError, match="no CpGPT locus"):
        cpgpt.select_inputs(_betas(), ("cg1", "cg7"), {"cg1": "1:100"})


def test_inference_refuses_to_run_without_the_staged_metadata(cpgpt, trainer, tmp_path):
    """CpGPT would download metadata it cannot find; the run stops instead."""
    with pytest.raises(FileNotFoundError, match=r"ensembl_metadata\.db"):
        cpgpt._infer("model", None, _betas(), tmp_path, config=CONFIG, seed=CONFIG.seed)
    assert trainer.runs == []


def test_a_cohort_without_vocabulary_cpgs_fails(cpgpt, trainer, tmp_path) -> None:
    """No vocabulary CpG in the cohort means no proxies, never a silent default."""
    with pytest.raises(ValueError, match="vocabulary"):
        _predict(cpgpt, tmp_path, _betas()[["cg9"]])


def test_repeatability_correlates_each_proxy_and_the_head_score(cpgpt, monkeypatch) -> None:
    """Two seeds give one Pearson r per proxy and one for cpgptgrimage3."""
    seeds: list[int] = []
    index = pd.Index(["s1", "s2", "s3", "s4"])
    base = np.array([1.0, 2.0, 3.0, 5.0])

    def fake_predict(betas, *, config, files, proteins, work_root, seed):
        seeds.append(seed)
        shift = np.array([0.0, 0.1, -0.1, 0.0]) if seed == config.repeatability_seed else 0.0
        proxies = pd.DataFrame({name: base + shift for name in proteins}, index=index)
        return cpgpt.ProxyRun(proxies, pd.DataFrame())

    monkeypatch.setattr(cpgpt, "predict_protein_proxies", fake_predict)
    table = cpgpt.repeatability(
        pd.DataFrame(index=index),
        CONFIG,
        files=cpgpt.test_files,
        proteins=PROTEINS,
        work_root=Path("unused"),
        score=lambda proxies: proxies[PROTEINS[0]] * 2,
    )
    assert seeds == [42, 7]
    assert table.columns.tolist() == list(cpgpt.REPEATABILITY_COLUMNS)
    assert table["output"].tolist() == [*PROTEINS, "cpgptgrimage3"]
    assert set(table["seed"]) == {42} and set(table["repeatability_seed"]) == {7}
    assert set(table["n_samples"]) == {4}
    expected = np.corrcoef(base, base + np.array([0.0, 0.1, -0.1, 0.0]))[0, 1]
    np.testing.assert_allclose(table["pearson_r"], expected)
    np.testing.assert_allclose(table["max_abs_difference"].iloc[:-1], 0.1)
    np.testing.assert_allclose(table["max_abs_difference"].iloc[-1], 0.2)


def test_publish_writes_the_proxies_and_report_together(cpgpt, trainer, tmp_path) -> None:
    """The proxies table keys on the cohort identifier; its report sits beside it."""
    result = _predict(cpgpt, tmp_path)
    output = tmp_path / "out" / "GSE1_cpgpt_proxies.csv"
    paths = cpgpt.publish_proxies(result, output, identifier="gsm")
    assert paths == (output, tmp_path / "out" / "GSE1_cpgpt_proxies_report.csv")
    table = pd.read_csv(output)
    assert table.columns.tolist() == ["gsm", *PROTEINS]
    assert table["gsm"].tolist() == ["s1", "s2", "s3"]
    assert pd.read_csv(paths[1]).columns.tolist() == list(cpgpt.REPORT_COLUMNS)


@pytest.mark.skipif(
    os.environ.get("HRGAMING_RUN_MODEL_SMOKE") != "1",
    reason="needs the pinned CpGPT files (5.2 GB); set HRGAMING_RUN_MODEL_SMOKE=1",
)
def test_cpgpt_real_smoke(tmp_path: Path) -> None:
    """The pinned proteins model gives 16 finite proxies for two synthetic samples."""
    pytest.importorskip("cpgpt")
    from hrgaming.scoring import cpgpt

    files = cpgpt.verify_cpgpt_pins(cpgpt.CPGPT_PINS)
    vocabulary = cpgpt.model_vocabulary(files)
    rng = np.random.default_rng(0)
    betas = pd.DataFrame(
        rng.uniform(0.05, 0.95, size=(2, len(vocabulary))),
        index=pd.Index(["a", "b"], name="sample"),
        columns=pd.Index(vocabulary),
    )
    result = cpgpt.predict_protein_proxies(
        betas, config=CONFIG, files=files, proteins=PROTEINS, work_root=tmp_path
    )
    assert result.proxies.columns.tolist() == list(PROTEINS)
    assert np.isfinite(result.proxies.to_numpy()).all()
    assert set(result.report["missing_input_fraction"]) == {0.0}


def test_illumina_metadata_is_read_only_from_a_checked_private_copy(cpgpt, trainer, tmp_path):
    """The Illumina database is copied into the run directory; only the hashed copy is read."""
    paths: list[Path | None] = []
    read = cpgpt.read_sqlitedict_entry

    def recording_read(file, key, *, path=None):
        paths.append(path)
        return read(file, key, path=path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cpgpt, "read_sqlitedict_entry", recording_read)
        _predict(cpgpt, tmp_path)
    illumina = [path for path in paths if path is not None]
    assert len(illumina) == 1
    assert illumina[0].name == "illumina_metadata.db"
    assert illumina[0].is_relative_to(tmp_path)
    assert illumina[0] != cpgpt.test_files.illumina.path
    cached = cpgpt.test_files.illumina.path
    cached.write_bytes(cached.read_bytes() + b"x")
    with pytest.raises(models.ModelPinError, match=r"illumina_metadata\.db"):
        _predict(cpgpt, tmp_path)
    assert not list(tmp_path.glob("cpgpt-*"))


def _cli(cpgpt, tmp_path: Path, command: str, dataset: str, *extra: str) -> list[str]:
    return [
        command,
        "--dataset",
        dataset,
        "--matrix",
        str(tmp_path / "betas.parquet"),
        "--phenotype",
        str(tmp_path / "pheno.csv"),
        "--pins",
        str(cpgpt.test_pins),
        "--analysis",
        str(Path(__file__).resolve().parents[1] / "config/analysis"),
        "--output",
        str(tmp_path / "out" / f"{dataset}.csv"),
        *log_arguments(tmp_path / "logs" / "run.log", "INFO"),
        *extra,
    ]


@pytest.fixture
def cli(cpgpt, trainer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Provide the CLI with pyaging's loaders and scorer faked, recording published payloads."""
    from hrgaming.scoring.pyaging import CohortInputs

    index = pd.Index(["s1", "s2", "s3"], name="sample")
    betas = _betas().assign(cg7=[0.7, 0.8, 0.9])  # cg7 is a pyaging-only CpG
    calls: dict[str, list] = {"geo_cpgs": [], "adata_columns": [], "scored": [], "published": []}

    def geo_inputs(dataset, matrix, phenotype, cpgs):
        calls["geo_cpgs"].append(frozenset(cpgs))
        kept = [cpg for cpg in betas.columns if cpg in cpgs]
        return CohortInputs(betas.loc[:, kept], pd.Series([50.0, 60.0, 70.0], index=index), None)

    def build_adata(features, **_kwargs):
        calls["adata_columns"].append(list(features.columns))
        return "adata"

    def score_clocks(adata, clocks, config, *, models, proxies):
        calls["scored"].append((adata, clocks, models))
        return pd.DataFrame({"cpgptgrimage3": proxies.iloc[:, 0] * 10}), None

    publish = cpgpt.publish_bytes

    def recording_publish(payloads):
        calls["published"].append(sorted(path.name for path in payloads))
        return publish(payloads)

    monkeypatch.setattr(cpgpt.scorer, "geo_inputs", geo_inputs)
    monkeypatch.setattr(cpgpt.scorer, "build_adata", build_adata)
    monkeypatch.setattr(cpgpt.scorer, "score_clocks", score_clocks)
    monkeypatch.setattr(cpgpt.scorer, "required_model_names", lambda clocks, config: clocks)
    monkeypatch.setattr(cpgpt.scorer, "needed_features", lambda *_args: frozenset({"cg2", "cg7"}))
    monkeypatch.setattr(cpgpt, "verify_model_pins", lambda *args, **kwargs: "verified")
    monkeypatch.setattr(cpgpt, "publish_bytes", recording_publish)
    monkeypatch.setattr(cpgpt, "CPGPT_DIR", tmp_path / "work")
    return calls


def test_repeatability_cli_scores_the_needed_subset_and_publishes(cpgpt, cli, tmp_path) -> None:
    """Betas hold vocabulary plus cpgptgrimage3 CpGs; the AnnData gets only the latter."""
    cpgpt.main(_cli(cpgpt, tmp_path, "repeatability", "GSE224218", "--pyaging-pins", "p"))
    assert cli["geo_cpgs"] == [frozenset(VOCABULARY) | {"cg2", "cg7"}]
    assert cli["adata_columns"] == [["cg2", "cg7"]]
    assert [scored[0] for scored in cli["scored"]] == ["adata", "adata"]
    assert {scored[2] for scored in cli["scored"]} == {"verified"}
    assert cli["published"] == [["GSE224218.csv"]]
    table = pd.read_csv(tmp_path / "out" / "GSE224218.csv")
    assert table["output"].tolist() == [*PROTEINS, "cpgptgrimage3"]
    assert table.columns.tolist() == list(cpgpt.REPEATABILITY_COLUMNS)


def test_geo_cli_reads_the_vocabulary_and_publishes_proxies_with_report(cpgpt, cli, tmp_path):
    """The GEO command reads only vocabulary CpGs and publishes both tables together."""
    cpgpt.main(_cli(cpgpt, tmp_path, "geo", "GSE279950"))
    assert cli["geo_cpgs"] == [frozenset(VOCABULARY)]
    assert cli["published"] == [["GSE279950.csv", "GSE279950_report.csv"]]
    table = pd.read_csv(tmp_path / "out" / "GSE279950.csv")
    assert table.columns.tolist() == ["gsm", *PROTEINS]
    assert (tmp_path / "work").is_dir()
    assert not list((tmp_path / "work").iterdir())
