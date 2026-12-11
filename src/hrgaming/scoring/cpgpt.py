"""CpGPT 0.0.13 plasma-protein proxies for pyaging's ``cpgptgrimage3``.

CpGPT's ``proteins`` model predicts DNAm-based plasma-protein z-scores. The 16 proxies that the
``cpgptgrimage3`` head consumes (``pyaging.cpgpt_proxy_features``) are published per cohort beside
the clock scores. Everything else is pyaging's.

The model reads its input vocabulary (``vocab/proteins.json`` ``input``, 4,689 CpGs) from the beta
matrix through the shared subset reader. A vocabulary CpG that the cohort lacks is absent for every
sample (``missing_input_fraction`` in the companion report). CpGPT itself masks a missing beta.

Inference runs on the CPU (``accelerator="cpu"``) at ``cpgpt.precision`` (``"32"``). CpGPT validates
its checkpoints under CUDA 16-mixed and reports other settings as not reproducible against its
published results, and that caveat applies here. ``cpgpt.seed`` seeds torch and CpGPT's dataset
generator. CpGPT's data module would leave the generator at its default, so this module builds the
dataset itself. The 4,689 vocabulary CpGs are at most ``max_input_length``, so the seed only
reorders tokens. CpGPT 0.0.13's encoder is invariant to token order (``model/components/model.py``
applies rotary embeddings over the head axis, not the token axis). The two-seed check therefore
measures floating-point nondeterminism, not robustness to input sampling.

``config/cpgpt_artifacts.json`` pins the model's config, vocab and checkpoint and the human
dependencies by commit, size and SHA-256. :func:`verify_cpgpt_pins` fetches each file by its pinned
commit and checks it. The config (instantiated by Hydra), the vocab and the checkpoint (a pickled
Lightning checkpoint) are re-hashed on the exact bytes that are then parsed or loaded. The Illumina
database (pickled sqlitedict values) is copied into the run's private directory, and only the hashed
copy is read. The 0.9 GB Ensembl database and the 5.2 GB embedding table are re-hashed by path
immediately before they are read. Everything after verification (staging, Hydra instantiation,
``torch.load`` and inference) runs with the Hub offline.

CpGPT's own loaders would unpickle every species in the 0.9 GB Ensembl database and keep the 5.2 GB
embedding table mapped. To limit memory, this module decodes only the ``homo_sapiens`` entries and
copies only the embedding rows of the cohort's vocabulary CpGs (memory-mapped) into a per-run
dependency directory. CpGPT's prober, data saver and dataset then read that directory unchanged.

Run as ``python -m hrgaming.scoring.cpgpt {geo,tcga,repeatability}``. The ``score_cpgpt_proxies*``
and ``cpgpt_repeatability`` Snakemake rules call it.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import io
import json
import pickle
import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from hrgaming.configuration import CpGPTConfig, load_analysis
from hrgaming.geo_cohorts import read_beta_matrix
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.paths import EXTERNAL, ROOT, require_not_merge_owned
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.scoring import pyaging as scorer
from hrgaming.scoring.models import (
    ModelPinError,
    VerifiedFile,
    fetch_pinned,
    hub_offline,
    require_verified,
    verify_model_pins,
)

CPGPT_PINS = ROOT / "config" / "cpgpt_artifacts.json"
# Per-run working files (CpGPT's processed inputs and the staged dependency subset) go here, outside
# the tracked tree. Each run removes its own files.
CPGPT_DIR = EXTERNAL / "cpgpt"
SPECIES = "homo_sapiens"
ACCELERATOR = "cpu"
# Samples per CpGPT inference batch. Each sample's prediction is independent of
# the others in its batch (padding is masked; the dataset's generator advances in
# sample order), so this bounds memory without changing results.
_INFERENCE_BATCH = 8
_PIN_OWNER = "cpgpt"
# CpGPT modules whose classes log through ``cpgpt.log.utils.get_class_logger``.
_LOGGING_MODULES = (
    "cpgpt.data.components.dna_llm_embedder",
    "cpgpt.data.components.illumina_methylation_prober",
    "cpgpt.data.components.cpgpt_datasaver",
    "cpgpt.data.components.cpgpt_dataset",
)
_ROLES = ("config", "vocab", "checkpoint", "embeddings", "ensembl", "illumina")

REPORT_COLUMNS = (
    "sample",
    "vocabulary_cpgs",
    "absent_cpgs",
    "missing_values",
    "missing_input_fraction",
    "unobserved_fraction",
    "seed",
    "precision",
)
REPEATABILITY_COLUMNS = (
    "output",
    "seed",
    "repeatability_seed",
    "n_samples",
    "pearson_r",
    "max_abs_difference",
)


@dataclass(frozen=True)
class CpGPTFiles:
    """The verified CpGPT files by role. Callers load only these paths."""

    config: VerifiedFile
    vocab: VerifiedFile
    checkpoint: VerifiedFile
    embeddings: VerifiedFile
    ensembl: VerifiedFile
    illumina: VerifiedFile


@dataclass(frozen=True)
class ProxyRun:
    """Result of one CpGPT run (protein proxies by sample and the companion report)."""

    proxies: pd.DataFrame
    report: pd.DataFrame


def load_cpgpt_pins(path: Path) -> dict[str, tuple[str, str, str, int, str]]:
    """Return each pinned file by role as ``(repo_id, commit, filename, size, sha256)``.

    Raises:
        ValueError: If the pins do not name exactly one model config, vocab, and
            checkpoint and one embedding table and the two metadata databases.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    pins: dict[str, tuple[str, str, str, int, str]] = {}
    for repository in document["repositories"]:
        for artifact in repository["artifacts"]:
            role = _role(artifact["filename"])
            if role in pins:
                raise ValueError(f"{path} pins more than one CpGPT {role} file")
            pins[role] = (
                repository["repo_id"],
                repository["revision"],
                artifact["filename"],
                artifact["size"],
                artifact["sha256"],
            )
    if set(pins) != set(_ROLES):
        raise ValueError(f"{path} must pin {_ROLES}; it pins {sorted(pins)}")
    return pins


def _role(filename: str) -> str:
    parts = filename.split("/")
    if parts[0] in {"config", "vocab"} and len(parts) == 2:
        return parts[0]
    if parts[0] == "weights" and len(parts) == 2:
        return "checkpoint"
    if parts[0] == "dna_embeddings" and filename.endswith("_dna_embeddings.mmap"):
        return "embeddings"
    if filename == "ensembl_metadata.db":
        return "ensembl"
    if filename == "illumina_metadata.db":
        return "illumina"
    raise ValueError(f"unexpected pinned CpGPT file {filename}")


def verify_cpgpt_pins(path: Path = CPGPT_PINS) -> CpGPTFiles:
    """Fetch every pinned CpGPT file by its pinned commit and require identical bytes.

    Raises:
        ModelPinError: If a file's cache location, size, or SHA-256 differs. The message names the
            file.
    """
    files = {
        role: fetch_pinned(_PIN_OWNER, *pinned) for role, pinned in load_cpgpt_pins(path).items()
    }
    return CpGPTFiles(**files)


def _verified_bytes(file: VerifiedFile) -> bytes:
    """Read a verified file once and check those exact bytes against its pin."""
    payload = file.path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload) != file.size or digest != file.sha256:
        raise ModelPinError(
            f"{file.repo_id}/{file.filename}: size {len(payload)} sha256 {digest}, "
            f"pinned size {file.size} sha256 {file.sha256}"
        )
    return payload


def model_vocabulary(files: CpGPTFiles) -> tuple[str, ...]:
    """Return the model's input CpGs (``vocab`` ``input``) in vocabulary order."""
    return tuple(json.loads(_verified_bytes(files.vocab))["input"])


def _model_outputs(files: CpGPTFiles) -> tuple[str, ...]:
    return tuple(json.loads(_verified_bytes(files.vocab))["output"])


def _model_config(files: CpGPTFiles) -> Any:
    """Parse the verified model config (OmegaConf, as CpGPT loads it)."""
    omegaconf = importlib.import_module("omegaconf")
    return omegaconf.OmegaConf.create(_verified_bytes(files.config).decode("utf-8"))


def read_sqlitedict_entry(file: VerifiedFile, key: str, *, path: Path | None = None) -> Any:
    """Decode one key of a verified CpGPT sqlitedict database, read-only.

    The value is a pickle (sqlitedict's encoding), so the SHA-256 pin is the trust boundary.
    ``path`` is a private copy already checked against the pin (:func:`_private_copy`). Without that
    copy, the function re-hashes the pinned file by path immediately before reading it.
    """
    path = require_verified(file) if path is None else path
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        row = connection.execute("SELECT value FROM unnamed WHERE key = ?", (key,)).fetchone()
    finally:
        connection.close()
    if row is None:
        raise ValueError(f"{file.filename} has no {key!r} entry")
    return pickle.loads(row[0])


def _private_copy(file: VerifiedFile, directory: Path) -> Path:
    """Copy a verified file into ``directory`` and check the copy against its pin.

    Only the copy is read afterwards, so a change to the cached file after this
    check cannot reach the reader.
    """
    target = directory / Path(file.filename).name
    directory.mkdir(parents=True, exist_ok=True)
    require_not_merge_owned(target)
    shutil.copyfile(file.path, target)
    copied = VerifiedFile(
        file.clock, file.repo_id, file.commit, file.filename, file.size, file.sha256, target
    )
    return require_verified(copied)


def probe_loci(files: CpGPTFiles, cpgs: Sequence[str], directory: Path) -> dict[str, str]:
    """Return CpGPT's genomic locus (``chrom:position``) of each probe it maps.

    The function reads the 31 MB Illumina database from a checked private copy in ``directory``.
    """
    copy = _private_copy(files.illumina, directory)
    probes = read_sqlitedict_entry(files.illumina, SPECIES, path=copy)
    loci = {cpg: probes[cpg] for cpg in cpgs if cpg in probes}
    del probes
    gc.collect()
    return loci


def select_inputs(
    betas: pd.DataFrame, vocabulary: Sequence[str], loci: Mapping[str, str]
) -> pd.DataFrame:
    """Keep the cohort's vocabulary CpGs, in vocabulary order.

    Raises:
        ValueError: If a vocabulary CpG has no CpGPT locus (inconsistent pinned
            dependencies) or the cohort holds no vocabulary CpG.
    """
    unmapped = [cpg for cpg in vocabulary if cpg not in loci]
    if unmapped:
        raise ValueError(f"model-vocabulary CpGs with no CpGPT locus: {unmapped[:10]}")
    kept = [cpg for cpg in vocabulary if cpg in betas.columns]
    if not kept:
        raise ValueError("the cohort holds none of the model's vocabulary CpGs")
    return betas.loc[:, kept].astype(float)


def _stage_dependencies(
    files: CpGPTFiles, model_config: Any, loci: Mapping[str, str], directory: Path
) -> None:
    """Write the dependency subset CpGPT reads for ``loci`` into ``directory``.

    ``ensembl_metadata.db`` keeps the full ``homo_sapiens`` chromosome
    vocabulary (CpGPT orders tokens by chromosome index) and an embedding index
    of these loci only; the embedding table holds just their rows, copied from
    the memory-mapped pinned table. ``illumina_metadata.db`` maps these probes.
    """
    sqlitedict = importlib.import_module("sqlitedict")
    dna_llm = str(model_config.data.dna_llm)
    context = int(model_config.data.dna_context_len)
    size = int(model_config.model.net.d_dna_embedding)
    expected = f"dna_embeddings/{SPECIES}/{dna_llm}/{context}bp_dna_embeddings.mmap"
    if files.embeddings.filename != expected:
        raise ValueError(f"pinned embeddings {files.embeddings.filename} are not {expected}")
    # The 0.9 GB Ensembl database is not copied: it is re-hashed by path just before
    # this read (a short window, as for pyaging's tAge gene map).
    ensembl = read_sqlitedict_entry(files.ensembl, SPECIES)
    index = ensembl[dna_llm][context]
    rows = [index[locus] for locus in loci.values()]
    capacity = files.embeddings.size // (4 * size)
    if files.embeddings.size % (4 * size) or len(index) > capacity:
        raise ValueError(f"{files.embeddings.filename} does not hold {len(index)} rows of {size}")
    staged = {
        "vocab": ensembl["vocab"],
        "reverse_vocab": ensembl["reverse_vocab"],
        dna_llm: {context: {locus: row for row, locus in enumerate(loci.values())}},
    }
    del ensembl, index
    gc.collect()
    target = directory / expected
    target.parent.mkdir(parents=True)  # This also creates ``directory``, which must not exist yet.
    source = np.memmap(
        require_verified(files.embeddings), dtype="float32", mode="r", shape=(capacity, size)
    )
    table = np.memmap(target, dtype="float32", mode="w+", shape=(len(rows), size))
    table[:] = source[rows]
    table.flush()
    del source, table
    with sqlitedict.SqliteDict(directory / "ensembl_metadata.db", autocommit=True) as db:
        db[SPECIES] = staged
    with sqlitedict.SqliteDict(directory / "illumina_metadata.db", autocommit=True) as db:
        db[SPECIES] = dict(loci)
        db["processed_files"] = []


def _load_model(files: CpGPTFiles, model_config: Any) -> Any:
    """Instantiate the proteins model and load its verified checkpoint for inference.

    The checkpoint is a pickled Lightning checkpoint (its hyper-parameters hold
    ``functools.partial`` objects, which ``weights_only=True`` refuses), so it is
    loaded from the exact bytes whose SHA-256 was just checked against the pin.
    """
    payload = _verified_bytes(files.checkpoint)
    hydra = importlib.import_module("hydra.utils")
    torch = importlib.import_module("torch")
    model = hydra.instantiate(model_config.model)
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    state = {
        key.replace("net._orig_mod.", "net."): value
        for key, value in checkpoint["state_dict"].items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@contextmanager
def _cpgpt_logging() -> Generator[None]:
    """Route CpGPT's class loggers to the caller's Loguru sinks for the block.

    CpGPT's ``get_class_logger`` removes every Loguru sink (the rule's log file among them) and
    writes ``logs/<class>.log`` in the working directory. This function gives each class a bound
    logger instead and changes nothing else.
    """

    def bound(cls: type, log_dir: str = "logs") -> Any:
        return logger.bind(class_name=cls.__name__)

    with ExitStack() as stack:
        for name in _LOGGING_MODULES:
            module = importlib.import_module(name)
            stack.callback(setattr, module, "get_class_logger", module.get_class_logger)
            setattr(module, "get_class_logger", bound)  # noqa: B010
        yield


def _trainer(**kwargs: Any) -> Any:
    """Return CpGPT's Lightning trainer, which installs CpGPT's legacy RMSNorm numerics."""
    return importlib.import_module("cpgpt.trainer.cpgpt_trainer").CpGPTTrainer(**kwargs)


def _infer(
    model: Any,
    model_config: Any,
    inputs: pd.DataFrame,
    directory: Path,
    *,
    config: CpGPTConfig,
    seed: int,
) -> np.ndarray:
    """Run CpGPT's own preprocessing and a forward pass; return its condition outputs."""
    components = importlib.import_module("cpgpt.data.components.cpgpt_dataset")
    embedder_module = importlib.import_module("cpgpt.data.components.dna_llm_embedder")
    prober_module = importlib.import_module("cpgpt.data.components.illumina_methylation_prober")
    saver_module = importlib.import_module("cpgpt.data.components.cpgpt_datasaver")
    loader_module = importlib.import_module("torch.utils.data")
    dependencies, processed = directory / "dependencies", directory / "processed"
    feather = directory / "inputs.feather"
    frame = inputs.astype("float32").rename_axis("sample").reset_index()
    frame["species"] = SPECIES
    frame.to_feather(feather)
    # CpGPT downloads Ensembl and Illumina metadata when its databases are absent;
    # the staged subset must exist so nothing is fetched or rebuilt.
    for name in ("ensembl_metadata.db", "illumina_metadata.db"):
        if not (dependencies / name).is_file():
            raise FileNotFoundError(f"staged CpGPT dependency {name} is missing")
    embedder = embedder_module.DNALLMEmbedder(dependencies_dir=str(dependencies))
    prober = prober_module.IlluminaMethylationProber(str(dependencies), embedder)
    saver = saver_module.CpGPTDataSaver(data_paths=str(feather), processed_dir=str(processed))
    saver.process_files(prober, embedder)
    delivered = saver.dataset_metrics[str(feather)]["filtered_number_of_features"]
    if delivered != inputs.shape[1]:
        raise ValueError(f"CpGPT kept {delivered} of {inputs.shape[1]} vocabulary CpGs")
    dataset = components.CpGPTDataset(
        embedder,
        processed_dir=str(processed),
        max_length=config.max_input_length,
        sorting_strategy=str(model_config.data.sorting_strategy),
        dna_context_len=int(model_config.data.dna_context_len),
        dna_llm=str(model_config.data.dna_llm),
        seed=seed,
    )
    loader = loader_module.DataLoader(
        dataset,
        batch_size=_INFERENCE_BATCH,
        shuffle=False,
        num_workers=0,
        collate_fn=components.cpgpt_data_collate,
    )
    logger.warning(
        "CpGPT runs on {} at precision {!r}; CpGPT validates its checkpoints under CUDA "
        "16-mixed and reports other settings as not reproducible against its published results",
        ACCELERATOR,
        config.precision,
    )
    trainer = _trainer(
        accelerator=ACCELERATOR,
        devices=1,
        precision=config.precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(directory),
    )
    predictions = trainer.predict(
        model, dataloaders=loader, predict_mode="forward", return_keys=["pred_conditions"]
    )
    return predictions["pred_conditions"].detach().cpu().numpy().astype(float)


def predict_protein_proxies(
    betas: pd.DataFrame,
    *,
    config: CpGPTConfig,
    files: CpGPTFiles,
    proteins: Sequence[str],
    work_root: Path | None = None,
    seed: int | None = None,
) -> ProxyRun:
    """Predict CpGPT's plasma-protein proxies for a cohort.

    Args:
        betas: Samples by CpGs (beta values). Only the model's vocabulary CpGs are used.
        config: The CpGPT concern (precision, input length, seed).
        files: The files from :func:`verify_cpgpt_pins`, which are the only files read.
        proteins: Proxies to return, in order (``pyaging.cpgpt_proxy_features.proteins``).
        work_root: Parent of the per-run working directory, which is removed afterwards (default
            :data:`CPGPT_DIR`).
        seed: Overrides ``config.seed`` (the repeatability run).

    Returns:
        ProxyRun: Proxies (z-scores as CpGPT emits them) indexed like ``betas`` with ``proteins`` as
            columns, and the per-sample report (:data:`REPORT_COLUMNS`).

    Raises:
        ValueError: If a requested proxy is not a model output, the cohort holds no vocabulary CpG,
            or CpGPT drops an input CpG or returns non-finite values.
        ModelPinError: If a CpGPT file changed since verification.
    """
    with hub_offline():
        return _predict_offline(
            betas,
            config=config,
            files=files,
            proteins=proteins,
            work_root=CPGPT_DIR if work_root is None else work_root,
            seed=seed,
        )


def _predict_offline(
    betas: pd.DataFrame,
    *,
    config: CpGPTConfig,
    files: CpGPTFiles,
    proteins: Sequence[str],
    work_root: Path,
    seed: int | None,
) -> ProxyRun:
    """Run the body of :func:`predict_protein_proxies` while the caller keeps the Hub offline."""
    seed = config.seed if seed is None else seed
    outputs = _model_outputs(files)
    unknown = [name for name in proteins if name not in outputs]
    if unknown:
        raise ValueError(f"CpGPT proteins model has no outputs {unknown}")
    vocabulary = model_vocabulary(files)
    model_config = _model_config(files)
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cpgpt-", dir=work_root) as scratch:
        directory = Path(scratch)
        loci = probe_loci(files, vocabulary, directory / "pinned")
        inputs = select_inputs(betas, vocabulary, loci)
        _stage_dependencies(
            files, model_config, {cpg: loci[cpg] for cpg in inputs}, directory / "dependencies"
        )
        lightning = importlib.import_module("lightning.pytorch")
        lightning.seed_everything(seed, workers=True, verbose=False)
        model = _load_model(files, model_config)
        with _cpgpt_logging():
            predicted = _infer(model, model_config, inputs, directory, config=config, seed=seed)
        del model
        gc.collect()
    if predicted.shape != (len(inputs), len(outputs)):
        raise ValueError(f"CpGPT returned {predicted.shape} for {len(inputs)} samples")
    columns = [outputs.index(name) for name in proteins]
    proxies = pd.DataFrame(predicted[:, columns], index=betas.index, columns=pd.Index(proteins))
    if not np.isfinite(proxies.to_numpy()).all():
        raise ValueError("CpGPT returned non-finite protein proxies")
    absent = len(vocabulary) - inputs.shape[1]
    missing = inputs.isna().sum(axis=1).astype(int)
    report = pd.DataFrame(
        {
            "sample": betas.index.astype(str),
            "vocabulary_cpgs": len(vocabulary),
            "absent_cpgs": absent,
            "missing_values": missing.to_numpy(),
            "missing_input_fraction": absent / len(vocabulary),
            "unobserved_fraction": ((absent + missing) / len(vocabulary)).to_numpy(),
            "seed": seed,
            "precision": config.precision,
        }
    ).loc[:, list(REPORT_COLUMNS)]
    logger.info(
        "CpGPT proxies: {} samples, {} of {} vocabulary CpGs absent, seed {}",
        len(proxies),
        absent,
        len(vocabulary),
        seed,
    )
    return ProxyRun(proxies, report)


def repeatability(
    betas: pd.DataFrame,
    config: CpGPTConfig,
    *,
    files: CpGPTFiles,
    proteins: Sequence[str],
    work_root: Path | None = None,
    score: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> pd.DataFrame:
    """Rerun CpGPT with ``config.repeatability_seed`` and compare with ``config.seed``.

    Args:
        betas: The repeatability cohort's betas.
        config: The CpGPT concern.
        files: Verified CpGPT files.
        proteins: The head's protein proxies.
        work_root: Parent of each run's working directory.
        score: Maps a proxy table to ``cpgptgrimage3`` scores. When given, the result gains a
            ``cpgptgrimage3`` row.

    Returns:
        pd.DataFrame: One row per proxy (and ``cpgptgrimage3``) with the Pearson r and the largest
            absolute difference between the two runs (:data:`REPEATABILITY_COLUMNS`).
    """
    runs = [
        predict_protein_proxies(
            betas, config=config, files=files, proteins=proteins, work_root=work_root, seed=seed
        ).proxies
        for seed in (config.seed, config.repeatability_seed)
    ]
    pairs = {name: (runs[0][name], runs[1][name]) for name in proteins}
    if score is not None:
        pairs["cpgptgrimage3"] = (score(runs[0]), score(runs[1]))
    rows = []
    for output, (first, second) in pairs.items():
        first, second = first.to_numpy(dtype=float), second.loc[first.index].to_numpy(dtype=float)
        rows.append(
            {
                "output": output,
                "seed": config.seed,
                "repeatability_seed": config.repeatability_seed,
                "n_samples": len(first),
                "pearson_r": float(np.corrcoef(first, second)[0, 1]),
                "max_abs_difference": float(np.max(np.abs(first - second))),
            }
        )
    table = pd.DataFrame(rows, columns=pd.Index(REPEATABILITY_COLUMNS))
    logger.info(
        "CpGPT repeatability (seeds {} vs {}): min proxy r {:.6f}",
        config.seed,
        config.repeatability_seed,
        float(table["pearson_r"].min()),
    )
    return table


def report_path(output: Path) -> Path:
    """Return the companion report path of a proxies table."""
    output = Path(output)
    return output.with_name(f"{output.stem}_report.csv")


def publish_proxies(result: ProxyRun, output: Path, *, identifier: str) -> tuple[Path, Path]:
    """Publish the proxies table and its report as one transaction."""
    table = result.proxies.rename_axis(identifier).reset_index()
    table[identifier] = table[identifier].astype(str)
    payloads = {
        Path(output): dataframe_csv_bytes(
            table, index=False, expected_columns=tuple(table.columns), unique_keys=(identifier,)
        ),
        report_path(output): dataframe_csv_bytes(
            result.report, index=False, expected_columns=REPORT_COLUMNS, unique_keys=("sample",)
        ),
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    publish_bytes({resolved_destination(path): payload for path, payload in payloads.items()})
    return Path(output), report_path(output)


def main(argv: Sequence[str] | None = None) -> None:
    """Publish one cohort's CpGPT proxies, or the repeatability table, for the Snakemake rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("geo", "tcga", "repeatability"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--matrix", type=Path, required=True, help="beta Parquet")
    parser.add_argument("--phenotype", type=Path, required=True)
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--pyaging-pins", type=Path)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        analysis = load_analysis(args.analysis)
        files = verify_cpgpt_pins(args.pins)
        proteins = analysis.pyaging.cpgpt_proxy_features.proteins
        if args.cohort == "repeatability":
            _repeatability_command(args, analysis, files, proteins)
            return
        vocabulary = model_vocabulary(files)
        if args.cohort == "geo":
            inputs = scorer.geo_inputs(args.dataset, args.matrix, args.phenotype, vocabulary)
            identifier = "gsm"
        else:
            inputs = scorer.tcga_inputs(
                read_beta_matrix(args.matrix, vocabulary),
                pd.read_csv(args.selected, dtype={"case_id": str, "sample_id": str}),
                pd.read_csv(args.phenotype, dtype={"case_id": str, "sample_id": str}),
                analysis.tcga_skcm,
            )
            identifier = "sample_id"
        result = predict_protein_proxies(
            inputs.features, config=analysis.cpgpt, files=files, proteins=proteins
        )
        publish_proxies(result, args.output, identifier=identifier)


def _repeatability_command(
    args: argparse.Namespace, analysis: Any, files: CpGPTFiles, proteins: Sequence[str]
) -> None:
    """Run CpGPT with both seeds on the configured cohort and score each run with cpgptgrimage3."""
    if args.dataset != analysis.cpgpt.repeatability_dataset:
        raise ValueError(
            f"repeatability runs on cpgpt.repeatability_dataset "
            f"{analysis.cpgpt.repeatability_dataset}, not {args.dataset}"
        )
    if args.pyaging_pins is None:
        raise ValueError("repeatability scores cpgptgrimage3 and needs --pyaging-pins")
    pyaging = analysis.pyaging
    (clock,) = (
        name for name, spec in pyaging.clocks.items() if spec.pyaging_name == "cpgptgrimage3"
    )
    verified = verify_model_pins(
        args.pyaging_pins, pyaging.revision, clocks=scorer.required_model_names((clock,), pyaging)
    )
    vocabulary = model_vocabulary(files)
    needed = scorer.needed_features("dnam", (clock,), pyaging, verified)
    if needed is None:
        raise ValueError(f"{clock} declares no DNAm input features")
    inputs = scorer.geo_inputs(
        args.dataset, args.matrix, args.phenotype, frozenset(vocabulary) | needed
    )
    adata = scorer.build_adata(
        inputs.features.loc[:, [cpg for cpg in inputs.features.columns if cpg in needed]],
        age=inputs.age,
        female=inputs.female,
        species_human=False,
        imputer_strategy=pyaging.imputer_strategy,
    )

    def score(proxies: pd.DataFrame) -> pd.Series:
        scores, _ = scorer.score_clocks(adata, (clock,), pyaging, models=verified, proxies=proxies)
        return scores[clock]

    table = repeatability(
        inputs.features, analysis.cpgpt, files=files, proteins=proteins, score=score
    )
    payload = dataframe_csv_bytes(
        table, index=False, expected_columns=REPEATABILITY_COLUMNS, unique_keys=("output",)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes({resolved_destination(args.output): payload})


if __name__ == "__main__":
    main()
