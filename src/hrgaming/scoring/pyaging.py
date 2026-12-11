"""Score every aging clock with pyaging 0.6.2 under the repository's unit contract.

The input AnnData (:func:`build_adata`) holds the cohort's features plus ``age`` and, when the
cohort deposits sex, ``female`` (1 = female) as columns of ``X``. pyaging aligns every clock's
features by name from ``X`` (``predict/_pred_utils.py``, ``_align_features_into_obsm``), so it would
not see covariates in ``obs`` and would replace them with reference values. RNA cohorts also carry
``human`` = 1, the species indicator that ``preprocess/_tage.py`` reads. Without it, tAge scores the
cohort as mouse. Ensembl version suffixes are stripped so that genes match Pasta, REG and the tAge
gene map.

Missing data are filled in two layers, and both are counted.
``pyaging.pp.df_to_adata(imputer_strategy=...)`` fills a value missing inside a supplied column.
pyaging fills a column that the cohort lacks (or that is entirely missing, which ``df_to_adata``
drops) with the clock's reference values. Clocks in ``no_reference_clocks`` (PhenoAge,
CpGPTGrimAge3) have no reference values and pyaging would substitute 0, so an absent input column
raises :class:`MissingNoReferenceInputError`. A cohort without deposited sex is scored with
pyaging's reference sex and flagged ``reference_sex`` in the fill report.

``tage`` is multiplied by ``tage_human_max_lifespan_years / tage_mouse_months_factor`` to give human
years. ``tagemortality`` (log10 hazard ratio) is never rescaled. tAge centres on the whole cohort,
so ``obs["tage_reference_group"]`` is refused. Input values are range-checked against pyaging's
feature-range registry (``data/feature_ranges.json``) and reported, never altered
(:func:`range_report`).

To limit memory, :func:`score_cohort` reads only the features the requested models use
(:func:`needed_features`). The tabular NHANES and olink loaders ignore that list and read every
column. The scorer keeps a boolean missing mask instead of pyaging's float copies of the input,
predicts in batches of :data:`_PREDICT_BATCH`, and loads weights memory-mapped. Every pyaging call
names :data:`PYAGING_DIR`.

Run as ``python -m hrgaming.scoring.pyaging`` with a cohort subcommand (``geo-dnam``, ``tcga-dnam``,
``tcga-normal``, ``nhanes``, or ``olink``). The ``score_pyaging_*`` Snakemake rules call it.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger

from hrgaming.analysis_frames import cohort_clocks
from hrgaming.configuration import (
    CpGPTProxyFeatures,
    PyagingConfig,
    TcgaNormalAnalysisConfig,
    load_analysis,
    load_dataset_schema,
    validate_frame,
)
from hrgaming.datasets import load_pheno_file
from hrgaming.geo_cohorts import read_beta_matrix
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.mgh_covid import IDENTITY_COLUMNS as MGH_IDENTITY_COLUMNS
from hrgaming.mgh_covid import load_input_map
from hrgaming.nhanes import IDENTITY_COLUMNS
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.score_contracts import FILL_REPORT_COLUMNS, TIME_ORIGIN_COLUMNS, TIME_ORIGINS
from hrgaming.scoring.models import (
    PYAGING_DIR,
    TAGE_CLOCKS,
    TAGE_GENE_MAPPING,
    VerifiedFile,
    VerifiedModels,
    data_revision,
    hub_offline,
    require_verified,
    verified_file,
    verify_model_pins,
)
from hrgaming.tcga_skcm.contracts import TcgaAnalysisConfig
from hrgaming.tcga_skcm.rna import read_rna_counts
from hrgaming.tcga_skcm.selection import resolve_scoring_cohort

if TYPE_CHECKING:
    from anndata import AnnData

_CPGPT_HEAD = "cpgptgrimage3"
_TAGE = "tage"
_REFERENCE_GROUP = "tage_reference_group"

FEATURE_FILL_COLUMNS = ("clock", "feature", "layer", "n_samples")
RANGE_REPORT_COLUMNS = (
    "feature",
    "unit",
    "registry_low",
    "registry_high",
    "n_checked",
    "n_below",
    "n_above",
    "min",
    "max",
)
# Covariate and tAge species-indicator columns that build_adata adds; features may not use them.
_RESERVED_COLUMNS = frozenset({"age", "female", "human", "mouse", "rat", "macaque"})
_ENSEMBL_VERSION = re.compile(r"^(ENS[A-Z]*G[0-9]+)\.[0-9]+$")
# pyaging feature-range registry modality whose default bounds apply to features
# without their own entry (``modality_defaults`` in feature_ranges.json).
_REGISTRY_DATA_TYPES = {
    "dnam": "DNA methylation",
    "transcriptomic": "transcriptomics",
    "bloodchem": "clinical biomarkers",
    "proteomic": "proteomics",
}
_RANGE_BLOCK_COLUMNS = 65_536
# Samples per pyaging inference batch. pyaging's predictions do not depend on it because cohort
# statistics are computed over the whole input first. The batch size bounds the per-batch tensors,
# and SystemsAge converts its 2 GB rotation once per batch.
_PREDICT_BATCH = 128
# Boolean layer marking the values ``df_to_adata`` imputed (missing in the input).
MISSING_LAYER = "missing"


class MissingNoReferenceInputError(ValueError):
    """Raised when an input column of a clock without pyaging reference values is absent."""


def _pyaging() -> ModuleType:
    """Return pyaging, imported lazily because it is in the ``scoring`` extra."""
    return importlib.import_module("pyaging")


def load_verified_model(file: VerifiedFile) -> Any:
    """Load a verified pyaging model file, memory-mapped, after re-checking its bytes.

    pyaging 0.6.2 ships every clock as a pickled ``torch.nn.Module``. Its own ``load_clock`` uses
    ``weights_only=False``, and ``weights_only=True`` rejects these files, so this load executes the
    pickle. The SHA-256 pin, re-checked here immediately before ``torch.load``, is the trust
    boundary.

    Raises:
        ModelPinError: If the file changed since verification.
    """
    path = require_verified(file)
    torch = importlib.import_module("torch")
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)


def _weights(models: VerifiedModels | None, pyaging_name: str) -> VerifiedFile:
    return verified_file(models, pyaging_name, f"{pyaging_name}.pt")


def clock_features(pyaging_name: str, models: VerifiedModels | None) -> tuple[str, ...]:
    """Return a pyaging clock's model features in model order, from its verified weights.

    The weights are memory-mapped, so the tensor data is never read. Otherwise SystemsAge's 2 GB of
    weights would stay resident.
    """
    return _model_features(_weights(models, pyaging_name))


@cache
def _model_features(file: VerifiedFile) -> tuple[str, ...]:
    model = load_verified_model(file)
    features = tuple(str(feature) for feature in model.features)
    del model
    gc.collect()
    return features


def tage_input_genes(pyaging_name: str, models: VerifiedModels | None) -> frozenset[str]:
    """Return the human gene identifiers tAge's verified gene map can translate.

    tAge filters each gene on its own counts and drops every unmapped gene before
    RLE normalization (``preprocess/_tage.py``), so reading only these genes
    leaves its scores unchanged.
    """
    return _mapped_genes(verified_file(models, pyaging_name, TAGE_GENE_MAPPING[1]))


@cache
def _mapped_genes(file: VerifiedFile) -> frozenset[str]:
    mapping = pd.read_csv(require_verified(file), dtype=str)
    return frozenset(mapping.loc[mapping["species"] == "human", "source_id"])


def required_model_names(clock_ids: Sequence[str], config: PyagingConfig) -> tuple[str, ...]:
    """Return the pyaging models scoring ``clock_ids`` loads, in first-use order.

    CpGPTGrimAge3 also loads the GrimAge2 proxy models whose predictions form
    part of its head input (``config.cpgpt_proxy_features``).
    """
    names: list[str] = []
    for clock_id in clock_ids:
        name = config.model_name(clock_id)
        names.append(name)
        if name == _CPGPT_HEAD:
            names.extend(config.cpgpt_proxy_features.grimage2)
    return tuple(dict.fromkeys(names))


def fill_report_clocks(clock_ids: Sequence[str], config: PyagingConfig) -> tuple[str, ...]:
    """Return the ``clock`` labels the fill reports of ``clock_ids`` carry, in written order.

    A CpGPTGrimAge3 clock first records each GrimAge2 proxy model's input fills
    (``config.cpgpt_proxy_features.grimage2``) as a ``<clock>.<proxy>`` sub-row,
    then its own head row; every other clock has its head row only.
    """
    labels: list[str] = []
    for clock_id in clock_ids:
        if config.clocks[clock_id].pyaging_name == _CPGPT_HEAD:
            labels.extend(
                _proxy_fill_label(clock_id, proxy) for proxy in config.cpgpt_proxy_features.grimage2
            )
        labels.append(clock_id)
    return tuple(labels)


def _proxy_fill_label(clock_id: str, proxy: str) -> str:
    return f"{clock_id}.{proxy}"


def _strip_ensembl_version(name: str) -> str:
    match = _ENSEMBL_VERSION.fullmatch(name)
    return match.group(1) if match else name


def build_adata(
    features: pd.DataFrame,
    *,
    age: pd.Series,
    female: pd.Series | None,
    species_human: bool,
    imputer_strategy: str,
) -> AnnData:
    """Build pyaging's input AnnData from the features, ``age``, ``female`` and ``human``.

    Args:
        features: Samples by features (CpGs, genes, or clinical biomarkers in pyaging registry
            units). Ensembl version suffixes are stripped.
        age: Chronological age in years, indexed like ``features``.
        female: 1 = female, 0 = male, NaN = not recorded. ``None`` when the cohort deposits no sex,
            so pyaging's reference sex applies.
        species_human: Append ``human`` = 1, tAge's species indicator.
        imputer_strategy: ``df_to_adata`` strategy for values missing inside a supplied column
            (``config.imputer_strategy``).

    Returns:
        AnnData: Imputed ``X`` with ``layers["missing"]`` marking the imputed cells, and columns in
            feature order followed by ``age``, ``female`` and ``human``. pyaging drops a column with
            no observed value, so that column counts as absent.

    Raises:
        ValueError: If sample identifiers are duplicated, covariates are not indexed like the
            features, a feature uses a reserved covariate name, ``female`` holds a value other than
            0 or 1, two feature names coincide after version stripping, or a count is missing in an
            RNA cohort.
    """
    if features.index.has_duplicates:
        raise ValueError("feature sample identifiers must be unique")
    columns = pd.Index([_strip_ensembl_version(str(name)) for name in features.columns])
    if columns.has_duplicates:
        duplicated = sorted(set(columns[columns.duplicated()]))
        raise ValueError(f"duplicate feature names after Ensembl version stripping: {duplicated}")
    reserved = sorted(set(columns) & _RESERVED_COLUMNS)
    if reserved:
        raise ValueError(f"feature columns use reserved covariate names: {reserved}")
    covariates = {"age": age} if female is None else {"age": age, "female": female}
    for name, values in covariates.items():
        if not values.index.equals(features.index):
            raise ValueError(f"{name} must share the feature sample index")
    if species_human and features.isna().to_numpy().any():
        # tAge's model features are mouse Entrez IDs, not these human gene columns,
        # so a median-filled count could not be seen by the fill accounting.
        raise ValueError("transcriptomic counts must not be missing")
    if female is not None:
        observed = female.dropna().astype(float)
        if not observed.isin([0.0, 1.0]).all():
            raise ValueError("female must be coded 1 (female), 0 (male), or missing")
    extra = pd.DataFrame(
        {name: values.astype(float) for name, values in covariates.items()}, index=features.index
    )
    if species_human:
        extra["human"] = 1.0
    frame = pd.concat([features.set_axis(columns, axis=1), extra], axis=1)
    return _to_adata(frame, imputer_strategy)


def _to_adata(frame: pd.DataFrame, imputer_strategy: str) -> AnnData:
    """Run ``df_to_adata`` and keep a boolean missing mask instead of its float copies.

    ``df_to_adata`` stores the input as ``layers["X_original"]`` and the imputed
    matrix again as ``layers["X_imputed"]``. The imputer changes only missing
    cells, so ``X`` with :data:`MISSING_LAYER` carries the same information.
    """
    adata = _pyaging().pp.df_to_adata(frame, imputer_strategy=imputer_strategy, verbose=False)
    adata.layers[MISSING_LAYER] = np.isnan(np.asarray(adata.layers["X_original"], dtype=float))
    del adata.layers["X_original"]
    adata.layers.pop("X_imputed", None)
    return adata


def cpgptgrimage3_head_input(
    age: pd.Series,
    grimage2_proxies: pd.DataFrame,
    cpgpt_proxies: pd.DataFrame,
    features: CpGPTProxyFeatures,
) -> pd.DataFrame:
    """Assemble CpGPTGrimAge3's inputs in the contract's head order.

    Args:
        age: Chronological age in years. Its index orders the result.
        grimage2_proxies: pyaging's GrimAge2 proxy predictions (``features.grimage2``).
        cpgpt_proxies: CpGPT's plasma-protein z-scores (``features.proteins``). Other columns are
            ignored, and missing values stay missing for the layer-1 imputer.
        features: The CpGPT proxy feature contract (``pyaging.cpgpt_proxy_features``).

    Raises:
        ValueError: If a proxy table does not hold exactly the cohort's samples.
        MissingNoReferenceInputError: If a head input column is absent, because the head has no
            pyaging reference values.
    """
    for label, table in (("GrimAge2 proxies", grimage2_proxies), ("CpGPT proxies", cpgpt_proxies)):
        if table.index.has_duplicates or set(table.index) != set(age.index):
            raise ValueError(f"{label} must hold exactly the cohort's samples")
    absent = [name for name in features.grimage2 if name not in grimage2_proxies] + [
        name for name in features.proteins if name not in cpgpt_proxies
    ]
    if absent:
        raise MissingNoReferenceInputError(
            f"{_CPGPT_HEAD} has no pyaging reference values; absent head inputs {absent}"
        )
    combined = pd.concat(
        [
            age.astype(float).rename("age"),
            grimage2_proxies.loc[age.index, list(features.grimage2)],
            cpgpt_proxies.loc[age.index, list(features.proteins)],
        ],
        axis=1,
    )
    return combined.loc[:, list(features.head)].astype(float)


class _MappedClockLoader:
    """Load each clock from its verified file for ``predict_age(clock_cache=...)``.

    The hook mirrors pyaging 0.6.2's ``load_clock`` (``torch.load`` on CPU, then ``to(float64)``,
    ``to(device)``, ``eval()``). It loads exactly the verified path (re-checked by
    :func:`load_verified_model`) and maps tensor data from the file instead of copying it.
    SystemsAge keeps a 2 GB float32 rotation that its ``forward`` converts to float64 on every call,
    so a copied load needs about 6 GB. pyaging's own loader, which resolves by tag, is never called,
    and nothing is cached between calls.
    """

    def __init__(self, models: VerifiedModels | None) -> None:
        self.models = models

    def _get_or_load(self, clock_name: str, device: object, _load: object) -> object:
        torch = importlib.import_module("torch")
        model = load_verified_model(_weights(self.models, clock_name))
        model.to(torch.float64)
        model.to(device)
        model.eval()
        return model


def _predict(adata: AnnData, pyaging_name: str, models: VerifiedModels | None) -> None:
    """Run ``predict_age`` for one clock offline, on verified files only.

    The tAge clocks' transform reads the gene map itself through pyaging's ``download_hf_file`` at
    ``PYAGING_DATA_REVISION``. With that revision set to the map's pinned commit and the Hub
    offline, the call resolves to exactly the verified snapshot file, whose bytes are re-checked
    just before.
    """
    weights = _weights(models, pyaging_name)
    revision = weights.commit
    if pyaging_name in TAGE_CLOCKS:
        mapping = verified_file(models, pyaging_name, TAGE_GENE_MAPPING[1])
        require_verified(mapping)
        revision = mapping.commit
    with hub_offline(), data_revision(revision):
        _pyaging().pred.predict_age(
            adata,
            clock_names=[pyaging_name],
            dir=str(PYAGING_DIR),
            batch_size=_PREDICT_BATCH,
            verbose=False,
            clock_cache=_MappedClockLoader(models),
        )
    gc.collect()


def _require_reference_inputs(
    clock_id: str, features: Sequence[str], available: pd.Index, config: PyagingConfig
) -> None:
    if clock_id not in config.no_reference_clocks:
        return
    absent = [feature for feature in features if feature not in available]
    if absent:
        raise MissingNoReferenceInputError(
            f"{clock_id} has no pyaging reference values (absent inputs would be filled "
            f"with 0); absent input columns: {absent}"
        )


def _fill(
    adata: AnnData, label: str, pyaging_name: str, features: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-sample and per-feature fill counts for one prediction on ``adata``."""
    absent = [str(name) for name in adata.uns[f"{pyaging_name}_missing_features"]]
    absent_set = set(absent)
    supplied = [name for name in features if name in adata.var_names and name not in absent_set]
    positions = adata.var_names.get_indexer(supplied)
    missing = np.asarray(adata.layers[MISSING_LAYER][:, positions], dtype=bool)
    per_sample = pd.DataFrame(
        {
            "sample": adata.obs_names.astype(str),
            "clock": label,
            "features_total": len(features),
            "features_filled_absent": len(absent),
            "features_filled_median": missing.sum(axis=1).astype(int),
            "reference_sex": "female" in absent_set,
        }
    )
    counts = missing.sum(axis=0)
    rows = [(label, name, "absent", adata.n_obs) for name in absent] + [
        (label, name, "median", int(count))
        for name, count in zip(supplied, counts, strict=True)
        if count
    ]
    per_feature = pd.DataFrame(rows, columns=pd.Index(FEATURE_FILL_COLUMNS))
    return per_sample, per_feature


def _finite_scores(adata: AnnData, pyaging_name: str, label: str) -> np.ndarray:
    scores = adata.obs[pyaging_name].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{label}: pyaging returned non-finite scores")
    return scores


def _score_clock(
    adata: AnnData,
    clock_id: str,
    pyaging_name: str,
    config: PyagingConfig,
    models: VerifiedModels | None,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    features = clock_features(pyaging_name, models)
    _require_reference_inputs(clock_id, features, adata.var_names, config)
    _predict(adata, pyaging_name, models)
    scores = _finite_scores(adata, pyaging_name, clock_id)
    if pyaging_name == _TAGE:
        scores = scores * (config.tage_human_max_lifespan_years / config.tage_mouse_months_factor)
    per_sample, per_feature = _fill(adata, clock_id, pyaging_name, features)
    return scores, per_sample, per_feature


def _score_cpgptgrimage3(
    adata: AnnData,
    clock_id: str,
    proxies: pd.DataFrame,
    config: PyagingConfig,
    models: VerifiedModels | None,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Predict the GrimAge2 proxies on ``adata``, then score the 24-input head."""
    if "age" not in adata.var_names:
        raise MissingNoReferenceInputError(f"{clock_id} needs chronological age")
    contract = config.cpgpt_proxy_features
    samples, features = [], []
    for proxy in contract.grimage2:
        proxy_features = clock_features(proxy, models)
        _predict(adata, proxy, models)
        _finite_scores(adata, proxy, proxy)
        per_sample, per_feature = _fill(
            adata, _proxy_fill_label(clock_id, proxy), proxy, proxy_features
        )
        samples.append(per_sample)
        features.append(per_feature)
    age = pd.Series(np.asarray(adata[:, "age"].X).ravel(), index=adata.obs_names)
    grimage2 = pd.DataFrame(
        {name: adata.obs[name].to_numpy(dtype=float) for name in contract.grimage2},
        index=adata.obs_names,
    )
    head_features = clock_features(_CPGPT_HEAD, models)
    if tuple(head_features) != contract.head:
        raise ValueError(
            f"{_CPGPT_HEAD} model features differ from pyaging.cpgpt_proxy_features.head"
        )
    head = cpgptgrimage3_head_input(
        age, grimage2, proxies.set_axis(proxies.index.astype(str)), contract
    )
    head_adata = _to_adata(head, config.imputer_strategy)
    _require_reference_inputs(clock_id, head_features, head_adata.var_names, config)
    _predict(head_adata, _CPGPT_HEAD, models)
    scores = _finite_scores(head_adata, _CPGPT_HEAD, clock_id)
    per_sample, per_feature = _fill(head_adata, clock_id, _CPGPT_HEAD, head_features)
    return scores, pd.concat([*samples, per_sample]), pd.concat([*features, per_feature])


def score_clocks_detailed(
    adata: AnnData,
    clock_ids: Sequence[str],
    config: PyagingConfig,
    *,
    models: VerifiedModels | None = None,
    proxies: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score ``clock_ids`` and return the scores, per-sample fill and per-feature fill.

    The per-feature table (:data:`FEATURE_FILL_COLUMNS`) lists, per clock, each absent feature
    (filled for every sample) and each supplied feature with median-filled samples. See
    :func:`score_clocks` for the rest.
    """
    if _REFERENCE_GROUP in adata.obs.columns:
        raise ValueError(f"obs[{_REFERENCE_GROUP!r}] is refused: tAge centres on the whole cohort")
    unknown = sorted(set(clock_ids) - set(config.clocks))
    if unknown:
        raise ValueError(f"clocks not declared in the pyaging contract: {unknown}")
    heads = [clock for clock in clock_ids if config.clocks[clock].pyaging_name == _CPGPT_HEAD]
    if heads and proxies is None:
        raise ValueError(f"{heads} need the CpGPT protein proxies (proxies=...)")
    scores: dict[str, np.ndarray] = {}
    samples, features = [], []
    for clock_id in clock_ids:
        name = config.model_name(clock_id)
        if name == _CPGPT_HEAD:
            assert proxies is not None
            result = _score_cpgptgrimage3(adata, clock_id, proxies, config, models)
        else:
            result = _score_clock(adata, clock_id, name, config, models)
        scores[clock_id], per_sample, per_feature = result
        samples.append(per_sample)
        features.append(per_feature)
        logger.info(
            "{}: median {:.4g}; median {} of {} features filled per sample",
            clock_id,
            float(np.median(scores[clock_id])),
            int(
                (
                    per_sample["features_filled_absent"] + per_sample["features_filled_median"]
                ).median()
            ),
            int(per_sample["features_total"].iloc[0]),
        )
    frame = pd.DataFrame(scores, index=adata.obs_names.astype(str))
    fill = pd.concat(samples, ignore_index=True).loc[:, list(FILL_REPORT_COLUMNS)]
    feature_fill = pd.concat(features, ignore_index=True).loc[:, list(FEATURE_FILL_COLUMNS)]
    return frame, fill, feature_fill


def score_clocks(
    adata: AnnData,
    clock_ids: Sequence[str],
    config: PyagingConfig,
    *,
    models: VerifiedModels | None = None,
    proxies: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score repository clocks on ``adata`` with ``pyaging.pred.predict_age``.

    Args:
        adata: From :func:`build_adata`.
        clock_ids: Repository clock ids (``tage_chronoage``, ``kdm``, ...).
        config: The pyaging clock contract.
        models: From :func:`~hrgaming.scoring.models.verify_model_pins`; the only
            files loaded. Without it any model load fails with ``ModelPinError``.
        proxies: CpGPT protein proxies indexed like ``adata``; required when
            ``cpgptgrimage3`` is requested.

    Returns:
        tuple: Scores indexed like ``adata.obs_names`` with one column per
        repository clock id in request order, and the long fill report
        (:data:`FILL_REPORT_COLUMNS`), one row per sample and clock.

    Raises:
        ValueError: If ``obs`` carries ``tage_reference_group``, a clock is not
            declared, proxies are missing for ``cpgptgrimage3``, or pyaging
            returns a non-finite score.
        MissingNoReferenceInputError: If a ``no_reference_clocks`` clock lacks
            an input column.
    """
    scores, fill, _ = score_clocks_detailed(
        adata, clock_ids, config, models=models, proxies=proxies
    )
    return scores, fill


def range_report(adata: AnnData, modality: str) -> pd.DataFrame:
    """Range-check the supplied input values against pyaging's feature registry.

    The function compares every supplied value (``X`` outside :data:`MISSING_LAYER`) with its
    feature's registry bounds, or with the modality default. The rows (:data:`RANGE_REPORT_COLUMNS`)
    list each feature that has its own registry entry plus every other feature with a value out of
    range. Values are never altered.
    """
    ranges = importlib.import_module("pyaging.utils._feature_ranges")
    names = [str(name) for name in adata.var_names]
    units, low, high = ranges.resolve_feature_bounds(names, _REGISTRY_DATA_TYPES[modality])
    entries = ranges.load_feature_range_registry()["features"]
    values, missing = adata.X, adata.layers[MISSING_LAYER]
    if values is None:
        raise ValueError("AnnData has no X matrix")
    n_checked, n_below, n_above = (np.zeros(len(names), dtype=int) for _ in range(3))
    minimum, maximum = np.full(len(names), np.nan), np.full(len(names), np.nan)
    for start in range(0, len(names), _RANGE_BLOCK_COLUMNS):
        block = slice(start, start + _RANGE_BLOCK_COLUMNS)
        chunk = np.where(missing[:, block], np.nan, np.asarray(values[:, block], dtype=float))
        observed = ~np.isnan(chunk)
        n_checked[block] = observed.sum(axis=0)
        n_below[block] = (chunk < low[block]).sum(axis=0)
        n_above[block] = (chunk > high[block]).sum(axis=0)
        filled = n_checked[block] > 0
        minimum[block][filled] = np.nanmin(chunk[:, filled], axis=0)
        maximum[block][filled] = np.nanmax(chunk[:, filled], axis=0)
    keep = np.array([name in entries for name in names]) | (n_below + n_above > 0)
    report = pd.DataFrame(
        {
            "feature": names,
            "unit": units,
            "registry_low": low,
            "registry_high": high,
            "n_checked": n_checked,
            "n_below": n_below,
            "n_above": n_above,
            "min": minimum,
            "max": maximum,
        }
    ).loc[keep]
    offending = report.loc[report["n_below"] + report["n_above"] > 0, "feature"].tolist()
    logger.info(
        "range check: {} of {} supplied features outside pyaging's registry range {}",
        len(offending),
        len(names),
        offending[:10],
    )
    return report.reset_index(drop=True)


@dataclass(frozen=True)
class CohortScores:
    """One cohort's scores and the reports published beside them."""

    scores: pd.DataFrame
    fill: pd.DataFrame
    feature_fill: pd.DataFrame
    ranges: pd.DataFrame


@dataclass(frozen=True)
class CohortInputs:
    """One cohort's features and covariates, as :func:`build_adata` takes them."""

    features: pd.DataFrame
    age: pd.Series
    female: pd.Series | None


def needed_features(
    modality: str,
    clock_ids: Sequence[str],
    config: PyagingConfig,
    models: VerifiedModels | None,
) -> frozenset[str] | None:
    """Return the input features that scoring ``clock_ids`` can use, or ``None`` to read all.

    The tabular loaders (NHANES blood chemistry, MGH olink) ignore the result and read every column.
    Reading every olink column does not change the results, because absent features are filled per
    clock.

    DNAm and RNA cohorts read only the union of the requested models' features. For tAge, whose
    model features are mouse Entrez IDs, they read the human genes its map translates. Neither
    restriction changes the results, because the imputer works per column and pyaging aligns, ranks
    and normalizes only these features.
    """
    if modality == "bloodchem":
        return None
    needed: set[str] = set()
    for name in required_model_names(clock_ids, config):
        if name in TAGE_CLOCKS:
            needed.update(tage_input_genes(name, models))
        else:
            needed.update(clock_features(name, models))
    return frozenset(needed)


def score_cohort(
    load: Callable[[frozenset[str] | None], CohortInputs],
    *,
    modality: str,
    clock_ids: Sequence[str],
    config: PyagingConfig,
    models: VerifiedModels | None = None,
    proxies: pd.DataFrame | None = None,
) -> CohortScores:
    """Load only the needed features, build the AnnData, range-check, and score.

    Args:
        load: Called once with :func:`needed_features`; returns the inputs.
            The loaded frame is released before prediction.
        modality: ``dnam``, ``transcriptomic`` (adds ``human`` = 1), ``bloodchem``, or
            ``proteomic``.
        clock_ids: Repository clock ids.
        config: The pyaging clock contract.
        models: Verified model files (:func:`~hrgaming.scoring.models.verify_model_pins`).
        proxies: CpGPT protein proxies, required for ``cpgptgrimage3``.
    """
    inputs = load(needed_features(modality, clock_ids, config, models))
    adata = build_adata(
        inputs.features,
        age=inputs.age,
        female=inputs.female,
        species_human=modality == "transcriptomic",
        imputer_strategy=config.imputer_strategy,
    )
    del inputs
    gc.collect()
    unobserved_age = int(np.asarray(adata[:, "age"].layers[MISSING_LAYER]).sum())
    if unobserved_age:
        logger.warning(
            "{} samples without age are median-filled and stay ineligible for analysis",
            unobserved_age,
        )
    ranges = range_report(adata, modality)
    scores, fill, feature_fill = score_clocks_detailed(
        adata, clock_ids, config, models=models, proxies=proxies
    )
    return CohortScores(scores, fill, feature_fill, ranges)


def report_paths(output: Path) -> tuple[Path, Path, Path, Path]:
    """Return the scores path and its fill, feature-fill, and range reports."""
    output = Path(output)
    return (
        output,
        output.with_name(f"{output.stem}_fill_report.csv"),
        output.with_name(f"{output.stem}_feature_fill_report.csv"),
        output.with_name(f"{output.stem}_range_report.csv"),
    )


def time_origin_path(output: Path) -> Path:
    """Return the NHANES follow-up-origin table published beside a scores table."""
    output = Path(output)
    return output.with_name(f"{output.stem}_time_origin.csv")


def publish_scores(
    table: pd.DataFrame,
    result: CohortScores,
    output: Path,
    *,
    time_origins: pd.DataFrame | None = None,
) -> tuple[Path, ...]:
    """Publish the scores table and its three reports as one transaction.

    NHANES scores add ``time_origins`` (:func:`nhanes_time_origins`) as a fourth
    report, ``<name>_time_origin.csv``.
    """
    paths = report_paths(output)
    payloads = (
        dataframe_csv_bytes(
            table,
            index=False,
            expected_columns=tuple(table.columns),
            unique_keys=(table.columns[0],),
        ),
        dataframe_csv_bytes(
            result.fill,
            index=False,
            expected_columns=FILL_REPORT_COLUMNS,
            unique_keys=("sample", "clock"),
        ),
        dataframe_csv_bytes(
            result.feature_fill, index=False, expected_columns=FEATURE_FILL_COLUMNS
        ),
        dataframe_csv_bytes(result.ranges, index=False, expected_columns=RANGE_REPORT_COLUMNS),
    )
    if time_origins is not None:
        if time_origins["sampleID"].astype(str).tolist() != table.iloc[:, 0].astype(str).tolist():
            raise ValueError("time origins must follow the scores rows")
        paths = (*paths, time_origin_path(output))
        payloads = (
            *payloads,
            dataframe_csv_bytes(
                time_origins,
                index=False,
                expected_columns=TIME_ORIGIN_COLUMNS,
                unique_keys=("sampleID",),
            ),
        )
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    publish_bytes(
        {resolved_destination(path): payload for path, payload in zip(paths, payloads, strict=True)}
    )
    return paths


def _female_from_sex(sex: pd.Series) -> pd.Series | None:
    """Code deposited sex as female = 1 and male = 0, or return ``None`` when none is recorded."""
    text = sex.astype("string").str.strip().str.lower()
    unknown = sorted(set(text.dropna()) - {"female", "male"})
    if unknown:
        raise ValueError(f"sex values must be female or male: {unknown}")
    if text.isna().all():
        return None
    return text.map({"female": 1.0, "male": 0.0}).astype(float)


def geo_inputs(
    dataset: str, betas_path: Path, phenotype_path: Path, cpgs: Collection[str] | None = None
) -> CohortInputs:
    """Return betas (only ``cpgs`` when given), age, and female in phenotype order."""
    phenotype = load_pheno_file(phenotype_path, dataset)
    betas = read_beta_matrix(betas_path, cpgs)
    if set(betas.index) != set(phenotype.index.astype(str)):
        raise ValueError(f"{dataset}: beta and phenotype samples differ")
    samples = phenotype.index.astype(str)
    female = _female_from_sex(phenotype["sex"]) if "sex" in phenotype else None
    return CohortInputs(
        betas.loc[samples],
        pd.Series(phenotype["age"].to_numpy(dtype=float), index=samples),
        None if female is None else pd.Series(female.to_numpy(), index=samples),
    )


def tcga_inputs(
    matrix: pd.DataFrame,
    selected: pd.DataFrame,
    phenotype: pd.DataFrame,
    tcga: TcgaAnalysisConfig,
) -> CohortInputs:
    """Return features, age, and female for the TCGA-SKCM scoring cohort in ledger order."""
    cohort = resolve_scoring_cohort(
        selected,
        phenotype,
        expected_selected_cases=tcga.expected_selected_cases,
        expected_scoring_cases=tcga.expected_scoring_cases,
        expected_events=tcga.expected_scoring_events,
    )
    samples = pd.Index(cohort.sample_ids, dtype=str)
    absent = samples.difference(matrix.index)
    if len(absent):
        raise ValueError(f"TCGA-SKCM assay matrix lacks {len(absent)} scoring samples")
    clinical = cohort.phenotype.set_index(cohort.phenotype["sample_id"].astype(str))
    female = _female_from_sex(clinical.loc[samples, "sex_at_birth"])
    return CohortInputs(
        matrix.loc[samples],
        pd.Series(clinical.loc[samples, "age_years"].to_numpy(dtype=float), index=samples),
        None if female is None else pd.Series(female.to_numpy(), index=samples),
    )


def tcga_normal_inputs(
    matrix: pd.DataFrame,
    phenotype: pd.DataFrame,
    cfg: TcgaNormalAnalysisConfig,
) -> CohortInputs:
    """Load the pinned eligible normal population in ascending sample UUID order.

    The phenotype defines the complete scoring set. Selected but clinically
    excluded samples in the count matrix never enter cohort-relative scoring.
    """
    required = {"sample_id", "case_id", "age_years", "female", "event"}
    if missing := sorted(required - set(phenotype.columns)):
        raise ValueError(f"TCGA-NORMAL phenotype lacks columns: {missing}")
    for key in ("sample_id", "case_id"):
        values = phenotype[key]
        if (
            values.isna().any()
            or not values.map(lambda value: isinstance(value, str) and bool(value)).all()
            or values.duplicated().any()
        ):
            raise ValueError(f"TCGA-NORMAL {key} must be nonmissing unique strings")
    if len(phenotype) != cfg.expected_scoring_cases:
        raise ValueError("TCGA-NORMAL expected_scoring_cases differs from phenotype")
    clinical = phenotype.sort_values("sample_id").set_index("sample_id")
    samples = clinical.index
    digest = hashlib.sha256(("\n".join(samples) + "\n").encode("utf-8")).hexdigest()
    if digest != cfg.screen_sample_ids_sha256:
        raise ValueError("TCGA-NORMAL screen_sample_ids_sha256 differs from phenotype")
    for name in ("age_years", "female", "event"):
        values = pd.to_numeric(clinical[name], errors="raise").astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"TCGA-NORMAL {name} must be finite")
        if name in {"female", "event"} and not values.isin([0, 1]).all():
            raise ValueError(f"TCGA-NORMAL {name} must be coded 0 or 1")
        clinical[name] = values
    if clinical.event.sum() != cfg.expected_scoring_events:
        raise ValueError("TCGA-NORMAL expected_scoring_events differs from phenotype")
    if not matrix.index.is_unique:
        raise ValueError("TCGA-NORMAL assay sample identifiers must be unique")
    if len(samples.difference(matrix.index)):
        raise ValueError("TCGA-NORMAL assay matrix lacks scoring samples")
    return CohortInputs(matrix.loc[samples], clinical.age_years, clinical.female)


def nhanes_inputs(inputs: pd.DataFrame) -> CohortInputs:
    """Split NHANES clock inputs into clinical features and the age and sex covariates.

    Identity, outcome, and ``time_origin`` columns (:data:`hrgaming.nhanes.IDENTITY_COLUMNS`)
    never become features.
    """
    indexed = inputs.set_index(inputs["sampleID"].astype(str))
    return CohortInputs(
        indexed.drop(columns=list(IDENTITY_COLUMNS)),
        indexed["age"].astype(float),
        indexed["female"].astype(float),
    )


def nhanes_time_origins(inputs: pd.DataFrame) -> pd.DataFrame:
    """Return each respondent's ``time_origin`` in clock-input row order.

    ``time`` counts from the examination or, when PERMTH_EXM is missing, from the
    household interview (:data:`hrgaming.nhanes.TIME_ORIGINS`). The Stage 04 table
    follows its dataset schema, so the origin is published beside it.
    """
    origins = inputs.loc[:, list(TIME_ORIGIN_COLUMNS)].astype(str).reset_index(drop=True)
    unknown = sorted(set(origins["time_origin"]) - set(TIME_ORIGINS))
    if unknown:
        raise ValueError(f"time_origin outside {list(TIME_ORIGINS)}: {unknown}")
    return origins


def nhanes_table(inputs: pd.DataFrame, scores: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """Return the Stage 04 blood-chemistry table in the dataset schema's field order."""
    return _schema_table(inputs, scores, schema_path)


def mgh_inputs(inputs: pd.DataFrame) -> CohortInputs:
    """Split MGH clock inputs into protein features and the age covariate (no sex).

    Identity, outcome, and covariate columns (:data:`hrgaming.mgh_covid.IDENTITY_COLUMNS`)
    never become features.
    """
    indexed = inputs.set_index(inputs["sampleID"].astype(str))
    return CohortInputs(
        indexed.drop(columns=list(MGH_IDENTITY_COLUMNS)), indexed["age"].astype(float), None
    )


def mgh_table(inputs: pd.DataFrame, scores: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """Return the Stage 04 proteomic table in the dataset schema's field order."""
    return _schema_table(inputs, scores, schema_path)


def absent_feature_digest(features: Sequence[str], available: Iterable[str]) -> str:
    """Return the SHA-256 of the sorted ``features`` not in ``available``, joined by newlines."""
    present = set(available)
    absent = sorted(feature for feature in features if feature not in present)
    return hashlib.sha256("\n".join(absent).encode("utf-8")).hexdigest()


def require_expected_absent_features(
    clocks: Sequence[str],
    config: PyagingConfig,
    models: VerifiedModels,
    available: Iterable[str],
    expected: Mapping[str, str],
) -> None:
    """Require each clock's absent proteins to hash to the declared digest.

    Raises:
        ValueError: If a clock has no declared digest or its absent set differs.
    """
    columns = tuple(available)
    for clock in clocks:
        features = clock_features(config.model_name(clock), models)
        observed = absent_feature_digest(features, columns)
        if clock not in expected:
            raise ValueError(f"{clock}: no expected absent-feature digest is declared")
        if observed != expected[clock]:
            raise ValueError(
                f"{clock}: absent features hash to {observed}, expected {expected[clock]}"
            )


def require_no_empty_feature_columns(
    clocks: Sequence[str],
    config: PyagingConfig,
    models: VerifiedModels,
    frame: pd.DataFrame,
) -> None:
    """Require every clock feature column present in ``frame`` to have a measured value.

    An entirely missing column would be dropped when the AnnData is built and filled as absent,
    while the absent-feature digest (computed from column names) would still pass.

    Raises:
        ValueError: If a clock feature column is entirely missing. The message names the column.
    """
    features = {
        feature for clock in clocks for feature in clock_features(config.model_name(clock), models)
    }
    empty = sorted(c for c in frame.columns if c in features and frame[c].isna().all())
    if empty:
        raise ValueError(f"clock feature columns are entirely missing: {', '.join(empty)}")


def require_finite_scores(scores: pd.DataFrame) -> None:
    """Require every score to be finite.

    Raises:
        ValueError: If a clock has a non-finite score. The message names the clock.
    """
    for clock in scores.columns:
        if not np.isfinite(scores[clock].to_numpy(dtype=float)).all():
            raise ValueError(f"{clock}: scores must be finite")


def _schema_table(inputs: pd.DataFrame, scores: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """Return the clock-input fields and scores in the dataset schema's field order."""
    schema = load_dataset_schema(schema_path)
    if scores.index.astype(str).tolist() != inputs["sampleID"].astype(str).tolist():
        raise ValueError(f"{schema.dataset_id}: scores must follow the clock-input rows")
    source = pd.concat([inputs.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    columns: dict[str, pd.Series] = {}
    for field in schema.fields:
        if field.name not in source:
            raise ValueError(f"{schema.dataset_id}: no value for schema field {field.name}")
        values = source[field.name]
        if field.primitive_type == "integer":
            numeric = values.astype(float)
            if not np.array_equal(numeric, np.round(numeric)):
                raise ValueError(f"{schema.dataset_id}: {field.name} must be whole numbers")
            values = numeric.astype("int64")
        columns[field.name] = values
    table = pd.DataFrame(columns)
    # The analysis-source boundary validates with the schema's own unit labels
    # (analysis_frames._validate_canonical_table); the scorer checks the same way.
    observed = table.copy(deep=False)
    observed.attrs["units"] = {
        field.name: field.unit for field in schema.fields if field.unit is not None
    }
    report = validate_frame(observed, schema)
    if report.violations:
        raise ValueError(f"{schema.dataset_id} scores violate their schema: {report.violations}")
    return table


def read_proxies(path: Path) -> pd.DataFrame:
    """Read a CpGPT proxies table, indexed by its first (sample identifier) column."""
    table = pd.read_csv(path, index_col=0, dtype=str)
    table.index = table.index.astype(str)
    return table.astype(float)


def main(argv: Sequence[str] | None = None) -> None:
    """Score one cohort and modality and publish its tables for the Snakemake rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cohort", choices=("geo-dnam", "tcga-dnam", "tcga-normal", "nhanes", "olink")
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--matrix", type=Path, help="betas, RNA counts, or NHANES clock inputs")
    parser.add_argument("--phenotype", type=Path)
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--input-map", type=Path, help="MGH input map (olink only)")
    parser.add_argument("--proxies", type=Path, help="CpGPT proxies for cpgptgrimage3")
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        analysis = load_analysis(args.analysis)
        config = analysis.pyaging
        modality = {
            "tcga-normal": "transcriptomic",
            "nhanes": "bloodchem",
            "olink": "proteomic",
        }.get(args.cohort, "dnam")
        clocks = (
            config.modalities[modality]
            if args.cohort.startswith("tcga") or args.cohort == "olink"
            else cohort_clocks(config)[args.dataset]
        )
        models = verify_model_pins(
            args.pins, config.revision, clocks=required_model_names(clocks, config)
        )
        tcga = analysis.tcga_normal if args.cohort == "tcga-normal" else analysis.tcga_skcm
        table = _score_command(args, tcga, config, modality, clocks, models)
        logger.info("{}: {} samples x {} clocks", args.dataset, len(table), len(clocks))


def _score_command(
    args: argparse.Namespace,
    tcga: TcgaAnalysisConfig | TcgaNormalAnalysisConfig,
    config: PyagingConfig,
    modality: str,
    clocks: Sequence[str],
    models: VerifiedModels,
) -> pd.DataFrame:
    tabular = args.cohort in ("nhanes", "olink")
    inputs = pd.read_parquet(args.matrix, engine="pyarrow") if tabular else None
    if args.cohort == "olink" and args.input_map is None:
        raise ValueError("the olink cohort requires --input-map")
    if args.cohort == "olink" and inputs is not None:
        require_no_empty_feature_columns(clocks, config, models, inputs)
        require_expected_absent_features(
            clocks,
            config,
            models,
            [column for column in inputs.columns if column not in MGH_IDENTITY_COLUMNS],
            load_input_map(args.input_map).expected_absent_sha256,
        )

    def load(needed: frozenset[str] | None) -> CohortInputs:
        if inputs is not None:
            return mgh_inputs(inputs) if args.cohort == "olink" else nhanes_inputs(inputs)
        if args.cohort == "geo-dnam":
            return geo_inputs(args.dataset, args.matrix, args.phenotype, needed)
        if args.cohort == "tcga-normal":
            if not isinstance(tcga, TcgaNormalAnalysisConfig):
                raise TypeError("tcga-normal scoring requires its normal cohort configuration")
            return tcga_normal_inputs(
                read_rna_counts(args.matrix, needed),
                pd.read_csv(args.phenotype, dtype={"case_id": str, "sample_id": str}),
                tcga,
            )
        if not isinstance(tcga, TcgaAnalysisConfig):
            raise TypeError("TCGA-SKCM scoring requires its SKCM cohort configuration")
        return tcga_inputs(
            read_beta_matrix(args.matrix, needed),
            pd.read_csv(args.selected, dtype={"case_id": str, "sample_id": str}),
            pd.read_csv(args.phenotype, dtype={"case_id": str, "sample_id": str}),
            tcga,
        )

    proxies = None if args.proxies is None else read_proxies(args.proxies)
    result = score_cohort(
        load, modality=modality, clock_ids=clocks, config=config, models=models, proxies=proxies
    )
    origins = None
    if args.cohort == "olink" and inputs is not None:
        require_finite_scores(result.scores)
        table = mgh_table(inputs, result.scores, args.schema)
    elif inputs is not None:
        table = nhanes_table(inputs, result.scores, args.schema)
        origins = nhanes_time_origins(inputs)
    else:
        identifier = "gsm" if args.cohort == "geo-dnam" else "sample_id"
        table = result.scores.rename_axis(identifier).reset_index()
    publish_scores(table, result, args.output, time_origins=origins)
    return table


if __name__ == "__main__":
    main()
