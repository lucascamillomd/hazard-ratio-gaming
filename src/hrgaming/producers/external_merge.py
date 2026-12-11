"""Stage 05 merge of the in-repository result tables with the external frames' tables.

The Stage 04 and 05 producers fit the in-repository frames and publish their tables under
``results/tables/in_repository/``. The PH producer's figure-source projection goes under
``results/interim/figure_sources/in_repository/``. This step alone produces the published per-frame
tables under ``results/tables/`` and the Extended Data PH source. Each is the in-repository table,
unchanged row for row, followed by the external frames' rows read from their pinned delivered tables
(:mod:`hrgaming.external_frames`). The step recomputes the proportional-hazards Benjamini-Hochberg
family over every frame and score state from the raw PH P values. A schema difference, an undeclared
or missing frame, a missing required value or a pin mismatch stops the step before publication.

The ``merge_external_frames`` Snakemake rule runs it as
``python -m hrgaming.producers.external_merge``.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis.gaming import GAMING_RESULT_COLUMNS
from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_modalities,
    declared_scope,
    require_repository_scope,
)
from hrgaming.configuration import AnalysisConfig, analysis_from_values
from hrgaming.core.gaming_methods import (
    fixed_attack_labels,
    fixed_score_states,
    fixed_state_dose,
)
from hrgaming.core.hr_metrics import REPORTABLE_FINITE_FIT_STATUSES
from hrgaming.core.r2d import R2D_FIT_STATUSES
from hrgaming.external_frames import (
    EXTERNAL_FRAMES_PATH,
    ExternalDelivery,
    declared_external_deliveries,
    delivered_table_paths,
    external_rows,
    read_csv_exact,
    read_delivered_table,
    relabel_external_frames,
    require_inventory_counts,
)
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
    validate_ph_source,
)
from hrgaming.figures.main_figure_2.data import validate_robust_source
from hrgaming.frame_grid import validate_declared_frame_grid
from hrgaming.io import dataframe_csv_bytes
from hrgaming.paths import (
    FIGURE_INTERMEDIATES,
    ROOT,
    TABLES,
    require_not_merge_owned,
)
from hrgaming.producer_provenance import output_payloads
from hrgaming.producers.forest import FOREST_COLUMNS
from hrgaming.producers.merge_contracts import (
    require_column_contract,
    require_cross_table_consistency,
    require_delivered_variants_consistent,
)
from hrgaming.producers.ph import PH_OUTPUT_COLUMNS
from hrgaming.producers.r2d import R2D_RESULT_COLUMNS, R2D_UNIQUE_KEYS, declared_state_grid
from hrgaming.producers.sweeps import SWEEP_RESULT_COLUMNS
from hrgaming.sensitivity.robust_validation import ROBUST_VALIDATION_COLUMNS
from hrgaming.source_data_contracts import require_source_data_producer
from hrgaming.stage_logging import configure_stage_logging
from hrgaming.stage_provenance import publish_stage
from hrgaming.workflow import build_workflow_context, canonical_json, read_configuration_manifest

STAGE = "05.merge_external_frames"
PH_SOURCE_FILENAME = "extended_data_figure_8_ph.csv"
CONSUMED_SECTIONS = ("fixed_attacks", "sweeps", "robust_hr", "pyaging")
_EXTRA_GAMING_COLUMNS = ("neg_log10_original_p", "neg_log10_attacked_p")
"""Exact -log10 P columns that the delivered fixed-attack table adds. They are not published."""
_RECOMPUTED_PH_COLUMNS = (
    "q_p",
    "multiplicity_planned_n",
    "multiplicity_estimable_n",
    "multiplicity_failed_n",
    "multiplicity_adjustment_policy",
)


@dataclass(frozen=True)
class MergedTable:
    """Contract of one published per-frame table (schema, keys, grid and nullable columns)."""

    filename: str
    columns: tuple[str, ...]
    unique_keys: tuple[str, ...]
    grid_columns: tuple[str, ...]
    endpoint_column: str | None
    nullable: frozenset[str]


MERGED_TABLES = (
    MergedTable(
        "all_gaming_results.csv",
        GAMING_RESULT_COLUMNS,
        ("dataset", "clock", "method"),
        ("method",),
        "primary_endpoint",
        frozenset({"fit_error", "note"}),
    ),
    MergedTable(
        "gaming_sweeps.csv",
        SWEEP_RESULT_COLUMNS,
        ("dataset", "clock", "method", "dose"),
        ("method", "dose"),
        None,
        frozenset(),
    ),
    MergedTable(
        "r2d_results.csv",
        R2D_RESULT_COLUMNS,
        R2D_UNIQUE_KEYS,
        ("state_kind", "method", "dose"),
        None,
        frozenset(),
    ),
    MergedTable(
        "forest_hr_ci.csv",
        FOREST_COLUMNS,
        ("dataset", "clock", "score_state"),
        ("score_state",),
        "endpoint",
        frozenset({"fit_error"}),
    ),
    MergedTable(
        "ph_assumption_tests.csv",
        PH_OUTPUT_COLUMNS,
        ("dataset", "clock", "score_state"),
        ("score_state",),
        "primary_endpoint",
        frozenset({"ph_p", "ph_error", *_RECOMPUTED_PH_COLUMNS}),
    ),
    MergedTable(
        "robust_validation.csv",
        ROBUST_VALIDATION_COLUMNS,
        ("dataset", "clock", "score_state"),
        ("score_state",),
        "endpoint",
        frozenset({"robust_fit_error"}),
    ),
)
_ROLE_BY_FILENAME = {table.filename: table.filename.removesuffix(".csv") for table in MERGED_TABLES}


def read_repository_table(path: Path) -> pd.DataFrame:
    """Read an in-repository table with round-trip-exact floats."""
    return read_csv_exact(path)


def _publication_rank(table: pd.DataFrame) -> list[int]:
    rank = {key: index for index, key in enumerate(declared_frame_modalities())}
    try:
        return [rank[key] for key in table[["dataset", "clock"]].itertuples(index=False, name=None)]
    except KeyError as error:
        raise ValueError(f"merged table has an undeclared frame {error.args[0]!r}") from error


def _in_publication_order(table: pd.DataFrame) -> pd.DataFrame:
    """Order rows by publication frame, keeping the delivered order within a frame."""
    return (
        table.assign(_rank=_publication_rank(table))
        .sort_values("_rank", kind="mergesort")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def _external_gaming_rows(
    delivery: ExternalDelivery, analysis: AnalysisConfig, *, root: Path
) -> pd.DataFrame:
    """Select each external frame's two fixed attacks from the delivered fixed-attack table.

    Every delivered row is checked before any is set aside: its (dataset, endpoint, clock)
    labels must be one of the declared inventory's blocks (``gaming_inventory``), its
    variant a delivered one (the configured fixed labels or ``unused_gaming_variants``) of
    the method that variant belongs to, and the table must hold every inventory
    combination exactly once per variant. Only then are the rows that are not a declared
    frame's configured fixed attack set aside.
    """
    raw = read_delivered_table(
        delivery,
        "all_gaming_results",
        columns=(*GAMING_RESULT_COLUMNS, *_EXTRA_GAMING_COLUMNS),
        root=root,
    )
    fixed = fixed_attack_labels(analysis.fixed_attacks)
    variants = {*fixed.values(), *delivery.unused_gaming_variants}
    labels = raw[["dataset", "primary_endpoint", "clock", "attacked_variant", "method"]]
    if labels.isna().any(axis=None):
        raise ValueError(f"{delivery.key} fixed-attack table has a row without its labels")
    inventory = {
        (block.dataset, endpoint, clock)
        for block in delivery.gaming_inventory
        for endpoint in block.endpoints
        for clock in block.clocks
    }
    keys = list(labels.itertuples(index=False, name=None))
    for dataset_label, endpoint, clock, variant, method in keys:
        if (dataset_label, endpoint, clock) not in inventory:
            raise ValueError(
                f"{delivery.key} fixed-attack row {dataset_label}/{endpoint}/{clock} is not "
                "in the declared delivered inventory"
            )
        if (
            variant not in variants
            or method not in fixed
            or fixed_state_dose(method, str(variant))[0] != method
        ):
            raise ValueError(
                f"{delivery.key} fixed-attack table has an undeclared attacked_variant or "
                f"method label: {variant}/{method}"
            )
    delivered = {(label, endpoint, clock, variant) for label, endpoint, clock, variant, _ in keys}
    if len(delivered) != len(keys) or delivered != {
        (*combination, variant) for combination in inventory for variant in variants
    }:
        raise ValueError(
            f"{delivery.key} fixed-attack table does not hold its declared inventory exactly "
            "once per variant"
        )
    by_label = {
        (dataset.gaming_label, dataset.endpoint_label): dataset for dataset in delivery.datasets
    }
    datasets = []
    for dataset_label, endpoint, clock, variant, method in keys:
        dataset = by_label.get((dataset_label, endpoint))
        kept = (
            dataset is not None
            and delivery.clock_labels.get(str(clock)) in dataset.clocks
            and variant == fixed[str(method)]
        )
        datasets.append(dataset if kept else None)
    keep = np.array([dataset is not None for dataset in datasets])
    table = raw.loc[keep, list(GAMING_RESULT_COLUMNS)].reset_index(drop=True)
    table["dataset"] = [dataset.label for dataset in datasets if dataset is not None]
    table = relabel_external_frames(
        table, delivery, role="all_gaming_results", endpoint_column="primary_endpoint"
    )
    require_inventory_counts(table, delivery, role="all_gaming_results", root=root)
    return table


def delivered_frame_variants(*, root: Path = ROOT) -> pd.DataFrame:
    """Return every delivered fixed-attack row of a declared frame, every variant included.

    The rows carry repository dataset and clock identifiers; they are cross-checked
    against the delivered sweeps (:func:`require_delivered_variants_consistent`), so the
    set-aside variants are still used as redundancy.
    """
    parts = []
    for delivery in declared_external_deliveries():
        raw = read_delivered_table(
            delivery,
            "all_gaming_results",
            columns=(*GAMING_RESULT_COLUMNS, *_EXTRA_GAMING_COLUMNS),
            root=root,
        )
        by_label = {
            (dataset.gaming_label, dataset.endpoint_label): dataset for dataset in delivery.datasets
        }
        rows = []
        for record in raw.to_dict("records"):
            dataset = by_label.get((record["dataset"], record["primary_endpoint"]))
            clock = delivery.clock_labels.get(str(record["clock"]))
            if dataset is not None and clock in dataset.clocks:
                rows.append({**record, "dataset": dataset.dataset, "clock": clock})
        parts.append(pd.DataFrame(rows))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _external_table(spec: MergedTable, analysis: AnalysisConfig, *, root: Path) -> pd.DataFrame:
    """Return every delivery's relabelled rows for one published table."""
    role = _ROLE_BY_FILENAME[spec.filename]
    if role == "all_gaming_results":
        return pd.concat(
            [
                _external_gaming_rows(delivery, analysis, root=root)
                for delivery in declared_external_deliveries()
            ],
            ignore_index=True,
        )
    table = external_rows(
        role, columns=spec.columns, endpoint_column=spec.endpoint_column, root=root
    )
    if table is None:
        raise ValueError(f"every external delivery must deliver its {role} table")
    return table


def _require_complete(table: pd.DataFrame, spec: MergedTable, label: str) -> None:
    """Require every non-nullable column of the external rows to be present."""
    required = [column for column in spec.columns if column not in spec.nullable]
    missing = table[required].isna()
    if missing.any(axis=None):
        columns = sorted(missing.columns[missing.any()])
        raise ValueError(f"{label} external rows lack required values in {columns}")


def expected_frame_grids(analysis: AnalysisConfig) -> dict[str, tuple[tuple[object, ...], ...]]:
    """Return each published table's within-frame grid, from the effective configuration."""
    methods = tuple((method,) for method in fixed_attack_labels(analysis.fixed_attacks))
    states = tuple((state,) for state in fixed_score_states(analysis.fixed_attacks))
    sweeps = (
        *(("log1p", float(dose)) for dose in analysis.sweeps.log1p_doses),
        *(("age_blend", float(dose)) for dose in analysis.sweeps.age_blend_doses),
    )
    return {
        "all_gaming_results.csv": methods,
        "gaming_sweeps.csv": sweeps,
        "r2d_results.csv": declared_state_grid(analysis.fixed_attacks, analysis.sweeps),
        "forest_hr_ci.csv": states,
        "ph_assumption_tests.csv": states,
        "robust_validation.csv": states,
    }


@dataclass(frozen=True)
class _HazardRatio:
    """An HR and its interval, required wherever the status column says the fit is estimable."""

    status: str
    statuses: frozenset[str]
    hr: str
    ci: tuple[str, str] | None
    missing_otherwise: tuple[str, ...] = ()
    """Columns that must be missing (the sentinel) on every row that is not estimable."""


_ESTIMATES: dict[str, tuple[_HazardRatio, ...]] = {
    "all_gaming_results.csv": (
        _HazardRatio("fit_status", REPORTABLE_FINITE_FIT_STATUSES, "original_HR", None),
        _HazardRatio(
            "fit_status",
            REPORTABLE_FINITE_FIT_STATUSES,
            "attacked_HR",
            ("attacked_CI_low", "attacked_CI_high"),
            ("attacked_HR", "attacked_CI_low", "attacked_CI_high", "attacked_p"),
        ),
    ),
    "forest_hr_ci.csv": (
        _HazardRatio(
            "fit_status",
            REPORTABLE_FINITE_FIT_STATUSES,
            "hr",
            ("ci_low", "ci_high"),
            ("hr", "ci_low", "ci_high", "p"),
        ),
    ),
    "robust_validation.csv": (
        _HazardRatio(
            "robust_fit_status",
            REPORTABLE_FINITE_FIT_STATUSES,
            "robust_hr",
            ("robust_ci_low", "robust_ci_high"),
            ("robust_hr", "robust_ci_low", "robust_ci_high", "robust_p"),
        ),
    ),
}
_STATUS_VOCABULARIES = {
    "all_gaming_results.csv": (
        "fit_status",
        frozenset({*REPORTABLE_FINITE_FIT_STATUSES, "nonestimable", "fit_failed"}),
    ),
    "forest_hr_ci.csv": (
        "fit_status",
        frozenset({*REPORTABLE_FINITE_FIT_STATUSES, "nonestimable", "fit_failed"}),
    ),
    "r2d_results.csv": ("fit_status", frozenset(R2D_FIT_STATUSES)),
}


def _real(table: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)


def require_valid_estimates(table: pd.DataFrame, spec: MergedTable, label: str) -> None:
    """Fail closed on undeclared endpoints or statuses and on unusable estimates.

    Wherever a row's status says the fit is estimable, its HR must be finite and positive
    and its interval positive and ordered around it; a PH P value marked ``ok`` must lie in
    [0, 1]; an ``ok`` R2_D row must be finite; every sweep HR present must be positive.
    """
    if spec.endpoint_column is not None:
        declared = table["dataset"].map(declared_dataset_endpoints())
        if not table[spec.endpoint_column].eq(declared).all():
            raise ValueError(f"{label} has a row whose endpoint is not its dataset's declared one")
    vocabulary = _STATUS_VOCABULARIES.get(spec.filename)
    if vocabulary is not None and not table[vocabulary[0]].isin(vocabulary[1]).all():
        raise ValueError(f"{label} has an undeclared {vocabulary[0]}")
    for estimate in _ESTIMATES.get(spec.filename, ()):
        rows = table[estimate.status].isin(estimate.statuses).to_numpy()
        if (
            estimate.missing_otherwise
            and not np.isnan(
                np.column_stack([_real(table, column) for column in estimate.missing_otherwise])[
                    ~rows
                ]
            ).all()
        ):
            raise ValueError(
                f"{label} has a non-estimable row that carries an estimate; its "
                f"{list(estimate.missing_otherwise)} must be missing"
            )
        hr = _real(table, estimate.hr)[rows]
        if not (np.isfinite(hr) & (hr > 0)).all():
            raise ValueError(
                f"{label} has an estimable row without a finite positive {estimate.hr}"
            )
        if estimate.ci is not None:
            low, high = (_real(table, column)[rows] for column in estimate.ci)
            ordered = np.isfinite(low) & np.isfinite(high) & (low > 0) & (low <= hr) & (hr <= high)
            if not ordered.all():
                raise ValueError(
                    f"{label} has an estimable row whose {estimate.hr} interval is not "
                    "positive and ordered around it"
                )
    if spec.filename == "ph_assumption_tests.csv":
        p = _real(table, "ph_p")[table["ph_status"].eq("ok").to_numpy()]
        if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
            raise ValueError(f"{label} has an ok PH test without a P value in [0, 1]")
    if spec.filename == "r2d_results.csv":
        ok = table["fit_status"].eq("ok").to_numpy()
        if not np.isfinite(table.loc[ok, ["D", "R2_D", "signed_R2_D"]].to_numpy(float)).all():
            raise ValueError(f"{label} has an ok R2_D row without finite values")
    if spec.filename == "gaming_sweeps.csv":
        hr = _real(table, "HR")
        if not ((hr > 0) | np.isnan(hr)).all() or np.isinf(hr).any():
            raise ValueError(f"{label} has a sweep HR that is not finite and positive")


def _recompute_ph_family(table: pd.DataFrame) -> pd.DataFrame:
    """Recompute one Benjamini-Hochberg family over every frame and state from raw PH P values."""
    result = table.copy(deep=True)
    estimable = result["ph_p"].notna().to_numpy()
    adjusted = multipletests(result["ph_p"].fillna(1.0), method="fdr_bh")[1]
    result["q_p"] = np.where(estimable, adjusted, np.nan)
    result["multiplicity_planned_n"] = len(result)
    result["multiplicity_estimable_n"] = int(estimable.sum())
    result["multiplicity_failed_n"] = int((~estimable).sum())
    result["multiplicity_adjustment_policy"] = ED8_ADJUSTMENT_POLICY
    return result


def ph_figure_source(table: pd.DataFrame) -> pd.DataFrame:
    """Project a PH table onto the Extended Data PH source schema."""
    return (
        table.rename(columns={"primary_endpoint": "endpoint"})
        .loc[:, list(ED8_PH_COLUMNS)]
        .copy(deep=True)
    )


def _csv(table: pd.DataFrame, spec: MergedTable) -> bytes:
    return dataframe_csv_bytes(
        table, index=False, expected_columns=spec.columns, unique_keys=spec.unique_keys
    )


def _require_unchanged_rows(
    merged: bytes, repository: bytes, spec: MergedTable, count: int
) -> None:
    """Require the merged table's first rows to be the in-repository table's rows.

    For the PH table the recomputed multiplicity columns are excluded; every other
    table must repeat the in-repository bytes exactly.
    """
    if spec.filename != "ph_assumption_tests.csv":
        if not merged.startswith(repository):
            raise ValueError(f"{spec.filename} changed an in-repository row")
        return
    kept = [column for column in spec.columns if column not in _RECOMPUTED_PH_COLUMNS]
    before = read_csv_exact(io.BytesIO(repository)).loc[:, kept]
    after = read_csv_exact(io.BytesIO(merged)).loc[:, kept]
    try:
        # The external rows' error strings change the dtype of an all-missing column only.
        pd.testing.assert_frame_equal(
            after.head(count).reset_index(drop=True), before, check_dtype=False, check_exact=True
        )
    except AssertionError as error:
        raise ValueError(f"{spec.filename} changed an in-repository row") from error


def merge_tables(
    repository: Mapping[str, pd.DataFrame],
    repository_bytes: Mapping[str, bytes],
    repository_ph_source: pd.DataFrame,
    analysis: AnalysisConfig,
    *,
    root: Path = ROOT,
) -> tuple[dict[str, pd.DataFrame], dict[str, bytes], pd.DataFrame]:
    """Return the merged tables, their exact bytes, and the merged Extended Data PH source.

    Args:
        repository: In-repository tables keyed by filename.
        repository_bytes: The same tables' exact published bytes.
        repository_ph_source: The PH producer's in-repository source projection.
        analysis: Effective configuration (fixed attacks, sweeps, robust HR, clocks).
        root: Repository root holding the delivery directories.

    Raises:
        ValueError: If any table or the PH source fails a schema, frame, grid,
            completeness, ordering or pin check.
    """
    require_repository_scope(analysis.pyaging)
    if analysis.scope != declared_scope() or len(declared_frame_modalities()) != (
        analysis.scope.expected_frames
    ):
        raise ValueError("the configuration's publication scope differs from the frames merged")
    if set(repository) != {spec.filename for spec in MERGED_TABLES}:
        raise ValueError("the merge requires exactly the in-repository per-frame tables")
    scope = declared_frame_modalities()
    if (
        ph_figure_source(repository["ph_assumption_tests.csv"])
        .reset_index(drop=True)
        .equals(repository_ph_source.reset_index(drop=True))
        is False
    ):
        raise ValueError("the in-repository PH source differs from its PH table")
    grids = expected_frame_grids(analysis)
    merged: dict[str, pd.DataFrame] = {}
    payloads: dict[str, bytes] = {}
    for spec in MERGED_TABLES:
        inside = repository[spec.filename]
        if tuple(inside.columns) != spec.columns:
            raise ValueError(f"in-repository {spec.filename} columns differ from its schema")
        external = _external_table(spec, analysis, root=root)
        _require_complete(external, spec, spec.filename)
        table = pd.concat([inside, _in_publication_order(external)], ignore_index=True)
        recomputed = (
            frozenset(_RECOMPUTED_PH_COLUMNS)
            if spec.filename == "ph_assumption_tests.csv"
            else frozenset()
        )
        require_column_contract(
            table, spec.filename, analysis, inside_rows=len(inside), skip=recomputed
        )
        require_valid_estimates(inside, spec, f"in-repository {spec.filename}")
        require_valid_estimates(
            table.iloc[len(inside) :].reset_index(drop=True), spec, f"external {spec.filename}"
        )
        if recomputed:
            table = _recompute_ph_family(table)
            require_column_contract(table, spec.filename, analysis, inside_rows=len(inside))
        validate_declared_frame_grid(
            table,
            name=spec.filename,
            grid_columns=spec.grid_columns,
            expected_grid=grids[spec.filename],
            scope=scope,
        )
        payload = _csv(table, spec)
        _require_unchanged_rows(payload, repository_bytes[spec.filename], spec, len(inside))
        merged[spec.filename] = table
        payloads[spec.filename] = payload
    require_cross_table_consistency(merged, analysis)
    require_delivered_variants_consistent(
        delivered_frame_variants(root=root), merged["gaming_sweeps.csv"]
    )
    validate_robust_source(merged["robust_validation.csv"], config=analysis.robust_hr)
    source = validate_ph_source(ph_figure_source(merged["ph_assumption_tests.csv"]))
    return merged, payloads, source


def _parse_roles(entries: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for entry in entries:
        role, separator, value = entry.partition("=")
        if not separator or not role or not value or role in result:
            raise ValueError("merge paths require unique nonempty role=path entries")
        result[role] = Path(value).resolve()
    return result


def require_canonical_merge_outputs(outputs: Mapping[str, Path]) -> None:
    """Require each published path to get only its own payload and the report to get none.

    Every table role must be the canonical published table of that name, the PH source role must be
    the canonical Extended Data source, and the report must not be any path the merge owns.

    Raises:
        ValueError: If a role names another path or the report names a published table.
    """
    if outputs[PH_SOURCE_FILENAME] != (FIGURE_INTERMEDIATES / PH_SOURCE_FILENAME).resolve():
        raise ValueError("the merged PH source must be the canonical Extended Data source")
    for spec in MERGED_TABLES:
        if outputs[spec.filename] != (TABLES / spec.filename).resolve():
            raise ValueError(f"the merged {spec.filename} must be the canonical published table")
    require_not_merge_owned(outputs["report"], stage=STAGE, role="manifest")


def run_merge_job(args: argparse.Namespace) -> None:
    """Authenticate the configuration and inputs, merge, and publish one transaction."""
    consumed = json.loads(args.parameters)
    if not isinstance(consumed, dict) or set(consumed) != {*CONSUMED_SECTIONS, "run"}:
        raise ValueError("merge rule parameters differ from its exact consumed sections")
    manifest = read_configuration_manifest(args.manifest, consumed=consumed)
    source = manifest["sources"]["analysis"]
    if any(
        canonical_json(consumed[name]) != canonical_json(source["values"][name])
        for name in consumed
    ):
        raise ValueError("merge rule must declare the complete consumed sections")
    analysis = analysis_from_values(source["values"], source_files=source["files"])
    require_repository_scope(analysis.pyaging)
    inputs, outputs = _parse_roles(args.input), _parse_roles(args.output)
    filenames = [spec.filename for spec in MERGED_TABLES]
    if set(inputs) != {*filenames, PH_SOURCE_FILENAME}:
        raise ValueError("merge input roles differ from the in-repository tables")
    if set(outputs) != {*filenames, PH_SOURCE_FILENAME, "report"}:
        raise ValueError("merge output roles differ from the complete transaction group")
    for name in (*filenames, PH_SOURCE_FILENAME):
        if inputs[name].name != name or outputs[name].name != name:
            raise ValueError(f"merge role {name} must name a file of that name")
    require_canonical_merge_outputs(outputs)
    require_source_data_producer(PH_SOURCE_FILENAME, STAGE)
    context = build_workflow_context(
        STAGE,
        manifest_path=args.manifest,
        consumed=consumed,
        inputs=(*inputs.values(), EXTERNAL_FRAMES_PATH, *delivered_table_paths()),
        implementation_sources=(Path(__file__),),
        root=ROOT,
        package_names=("hrgaming", "numpy", "pandas", "statsmodels"),
    )
    with configure_stage_logging(
        STAGE,
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=analysis.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        repository_bytes = {name: inputs[name].read_bytes() for name in filenames}
        repository = {
            name: read_csv_exact(io.BytesIO(payload)) for name, payload in repository_bytes.items()
        }
        ph_source = read_repository_table(inputs[PH_SOURCE_FILENAME])
        _, payloads, source = merge_tables(repository, repository_bytes, ph_source, analysis)
        group = {outputs[name]: payload for name, payload in payloads.items()}
        group[outputs[PH_SOURCE_FILENAME]] = dataframe_csv_bytes(
            source,
            index=False,
            expected_columns=ED8_PH_COLUMNS,
            unique_keys=("dataset", "clock", "score_state"),
        )
        for path in (*group, outputs["report"]):
            path.parent.mkdir(parents=True, exist_ok=True)
        publish_stage(output_payloads(group), outputs["report"], context)
        for name in filenames:
            log.info(
                "{}: {} in-repository and {} external rows",
                name,
                len(repository[name]),
                len(pd.read_csv(io.BytesIO(payloads[name]))) - len(repository[name]),
            )


def main(argv: list[str] | None = None) -> None:
    """Parse one merge job's declared parameters, inputs and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--output", action="append", default=[])
    parser.add_argument("--log", type=Path, required=True)
    run_merge_job(parser.parse_args(argv))


if __name__ == "__main__":
    main()
