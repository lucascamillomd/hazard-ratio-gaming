"""Analysis frames whose estimates were computed outside this repository.

A controlled-access cohort cannot place participant-level data in this repository. It
contributes frames as aggregate tables that a co-author computed with this repository's
own per-frame functions. Each delivery in ``config/external_frames.yaml`` declares,
among other fields:

- its directory,
- the role and relative path of every delivered table (``null`` for a table not yet
  delivered),
- the provider's dataset, endpoint and clock labels,
- each dataset's clocks in publication order.

The registry (``config/datasets.yaml``) holds each external dataset's modality,
endpoint, access and dependence. Its ``expected_files`` pin every delivered table by
SHA-256 and byte size. All registry records of one delivery pin the same tables,
because every table carries rows for all of the delivery's datasets. The registry also
derives a ``data/processed`` path for each expected file, but that path does not apply
to an external dataset. The module reads an external table only from the delivery
directory, through :func:`delivered_table_path`, after its bytes match the pin.

Importing the module reads nothing. :func:`declared_external_deliveries` loads and
validates the repository declaration once, on first use.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import pandas as pd

from hrgaming.configuration import (
    DEFAULT_DATASETS_PATH,
    PyagingConfig,
    _load_yaml_root,
    load_dataset_contracts,
    repository_pyaging,
)
from hrgaming.data_contracts import DatasetContract, biological_cohort, validate_frame
from hrgaming.io import sha256_file
from hrgaming.paths import ROOT

EXTERNAL_FRAMES_PATH = ROOT / "config" / "external_frames.yaml"
TABLE_ROLES = (
    "frames",
    "all_gaming_results",
    "gaming_sweeps",
    "r2d_results",
    "forest_hr_ci",
    "ph_assumption_tests",
    "robust_validation",
    "martingale_bins",
    "martingale_smooths",
    "age_residualization",
)
"""Every table role a delivery declares, in a fixed order."""
OPTIONAL_TABLE_ROLES = frozenset({"age_residualization"})
"""Roles a delivery may leave ``null``. A figure that needs a missing role omits that frame."""
_DELIVERY_FIELDS = frozenset(
    {
        "provider",
        "directory",
        "tables",
        "endpoints",
        "gaming_inventory",
        "unused_gaming_variants",
        "datasets",
        "clocks",
        "martingale_min_bin_size",
        "martingale_seeds",
    }
)
_DATASET_FIELDS = frozenset({"dataset", "label", "gaming_label", "endpoint_label", "clocks"})
_CLOCK_FIELDS = frozenset({"label", "scorer"})
_EXTERNAL_ACCESS = "restricted"
FRAME_INVENTORY_COLUMNS = ("dataset", "modality", "clock", "endpoint", "n", "n_events")
"""Columns of a delivery's frame inventory (tab-separated)."""


@dataclass(frozen=True)
class ExternalDataset:
    """One external dataset, with its registry identity and the provider's labels.

    ``modality`` and ``endpoint`` come from the registry. ``clocks`` holds repository
    clock keys in publication order.
    """

    dataset: str
    label: str
    gaming_label: str
    endpoint_label: str
    modality: str
    endpoint: str
    clocks: tuple[str, ...]


@dataclass(frozen=True)
class TablePin:
    """A delivered table's registry pin."""

    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class GamingBlock:
    """The rows of one provider dataset label in a delivered fixed-attack table."""

    dataset: str
    endpoints: tuple[str, ...]
    clocks: tuple[str, ...]


@dataclass(frozen=True)
class ExternalDelivery:
    """One validated delivery of externally computed aggregate tables."""

    key: str
    provider: str
    directory: str
    tables: Mapping[str, str | None]
    pins: Mapping[str, TablePin]
    endpoints: Mapping[str, str]
    gaming_inventory: tuple[GamingBlock, ...]
    unused_gaming_variants: tuple[str, ...]
    datasets: tuple[ExternalDataset, ...]
    clock_labels: Mapping[str, str]
    scorers: Mapping[str, str]
    martingale_min_bin_size: int
    """Smallest number of participants the provider allows in a delivered bin (disclosure floor)."""
    martingale_seeds: Mapping[tuple[str, str], int]
    """Bootstrap seed the provider reports for each frame (metadata, not proof of the draws)."""

    def frame_modalities(self) -> Mapping[tuple[str, str], str]:
        """Return each external frame's modality in publication order."""
        return MappingProxyType(
            {
                (dataset.dataset, clock): dataset.modality
                for dataset in self.datasets
                for clock in dataset.clocks
            }
        )


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a mapping with string keys")
    return value


def _exact(value: object, fields: frozenset[str], context: str) -> dict[str, Any]:
    mapping = _mapping(value, context)
    if set(mapping) != fields:
        missing = sorted(fields - set(mapping))
        unknown = sorted(set(mapping) - fields)
        raise ValueError(f"{context} fields differ: missing={missing}, unknown={unknown}")
    return mapping


def _text(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{context} must be a non-empty string without edge whitespace")
    return value


def _texts(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    items = tuple(_text(item, f"{context}[{index}]") for index, item in enumerate(value))
    if len(set(items)) != len(items):
        raise ValueError(f"{context} must not repeat a value")
    return items


def _positive_integer(value: object, context: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{context} must be a positive integer")
    return value


def _relative_path(value: object, context: str) -> str:
    text = _text(value, context)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or "\\" in text or path.as_posix() != text:
        raise ValueError(f"{context} must be a normalized relative POSIX path")
    return text


def _delivery_pins(
    datasets: tuple[str, ...],
    tables: Mapping[str, str | None],
    contracts: Mapping[str, DatasetContract],
    context: str,
) -> Mapping[str, TablePin]:
    """Return the registry pin of each delivered table.

    Every registry record of the delivery must pin the same set of tables.
    """
    delivered = {role: path for role, path in tables.items() if path is not None}
    names = [PurePosixPath(path).name for path in delivered.values()]
    if len(set(names)) != len(names):
        raise ValueError(f"{context} delivered tables must have distinct file names")
    pin_sets = []
    for dataset in datasets:
        files = contracts[dataset].expected_files
        pins = {Path(item.path).name: (item.sha256, item.size_bytes) for item in files}
        if len(pins) != len(files):
            raise ValueError(f"{dataset} registry pins a file name twice")
        pin_sets.append(pins)
    first = pin_sets[0]
    if any(pins != first for pins in pin_sets[1:]):
        raise ValueError(f"{context} registry records must pin the same delivered tables")
    if set(first) != set(names):
        raise ValueError(
            f"{context} registry pins {sorted(first)} differ from the delivered tables "
            f"{sorted(names)}"
        )
    result: dict[str, TablePin] = {}
    for role, path in delivered.items():
        digest, size = first[PurePosixPath(path).name]
        if size is None:
            raise ValueError(f"{context} registry pin of {path} must state size_bytes")
        result[role] = TablePin(digest, size)
    return MappingProxyType(result)


def _load_dataset(
    raw: object,
    index: int,
    *,
    context: str,
    contracts: Mapping[str, DatasetContract],
    pyaging: PyagingConfig,
    endpoints: Mapping[str, str],
) -> ExternalDataset:
    item = _exact(raw, _DATASET_FIELDS, f"{context}.datasets[{index}]")
    dataset = _text(item["dataset"], f"{context}.datasets[{index}].dataset")
    contract = contracts.get(dataset)
    if contract is None:
        raise ValueError(f"external dataset {dataset} has no registry record")
    if contract.access["classification"] != _EXTERNAL_ACCESS:
        raise ValueError(f"external dataset {dataset} must be registered as {_EXTERNAL_ACCESS}")
    if len(contract.modalities) != 1:
        raise ValueError(f"external dataset {dataset} must declare exactly one modality")
    modality = contract.modalities[0]
    endpoint_label = _text(item["endpoint_label"], f"{dataset}.endpoint_label")
    if endpoints.get(endpoint_label) != contract.endpoint:
        raise ValueError(
            f"external dataset {dataset} endpoint label {endpoint_label!r} must map to its "
            f"registry endpoint {contract.endpoint!r}"
        )
    clocks = _texts(item["clocks"], f"{dataset}.clocks")
    if not clocks:
        raise ValueError(f"external dataset {dataset} must declare clocks")
    for clock in clocks:
        definition = pyaging.clocks.get(clock)
        if definition is None or definition.modality != modality:
            raise ValueError(
                f"external dataset {dataset} clock {clock!r} is not a {modality} clock"
            )
    return ExternalDataset(
        dataset=dataset,
        label=_text(item["label"], f"{dataset}.label"),
        gaming_label=_text(item["gaming_label"], f"{dataset}.gaming_label"),
        endpoint_label=endpoint_label,
        modality=modality,
        endpoint=contract.endpoint,
        clocks=clocks,
    )


def _gaming_inventory(
    value: object, context: str, endpoints: Mapping[str, str]
) -> tuple[GamingBlock, ...]:
    """Load the delivered fixed-attack table's declared blocks."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context}.gaming_inventory must be a non-empty list")
    blocks = []
    for index, raw in enumerate(value):
        entry = _exact(
            raw,
            frozenset({"dataset", "endpoints", "clocks"}),
            f"{context}.gaming_inventory[{index}]",
        )
        block = GamingBlock(
            dataset=_text(entry["dataset"], f"{context}.gaming_inventory[{index}].dataset"),
            endpoints=_texts(entry["endpoints"], f"{context}.gaming_inventory[{index}].endpoints"),
            clocks=_texts(entry["clocks"], f"{context}.gaming_inventory[{index}].clocks"),
        )
        if not set(block.endpoints) <= set(endpoints) or not block.clocks:
            raise ValueError(f"{context}.gaming_inventory[{index}] names an undeclared endpoint")
        blocks.append(block)
    if len({block.dataset for block in blocks}) != len(blocks):
        raise ValueError(f"{context}.gaming_inventory repeats a dataset label")
    return tuple(blocks)


def _martingale_seeds(
    value: object, context: str, datasets: tuple[ExternalDataset, ...]
) -> Mapping[tuple[str, str], int]:
    """Load the provider's reported bootstrap seed for exactly the delivery's frames."""
    raw = _mapping(value, f"{context}.martingale_seeds")
    seeds: dict[tuple[str, str], int] = {}
    for name, clocks in raw.items():
        for clock, seed in _mapping(clocks, f"{context}.martingale_seeds.{name}").items():
            if type(seed) is not int or seed < 0:
                raise ValueError(
                    f"{context}.martingale_seeds.{name}.{clock} must be an integer >= 0"
                )
            seeds[(str(name), str(clock))] = seed
    expected = {(dataset.dataset, clock) for dataset in datasets for clock in dataset.clocks}
    if set(seeds) != expected:
        raise ValueError(f"{context}.martingale_seeds must name exactly the delivery's frames")
    return MappingProxyType(seeds)


def _load_delivery(
    key: str,
    raw: object,
    *,
    contracts: Mapping[str, DatasetContract],
    pyaging: PyagingConfig,
) -> ExternalDelivery:
    context = f"external delivery {key}"
    item = _exact(raw, _DELIVERY_FIELDS, context)
    raw_tables = _mapping(item["tables"], f"{context}.tables")
    if tuple(raw_tables) != TABLE_ROLES:
        raise ValueError(f"{context}.tables must declare exactly {list(TABLE_ROLES)} in order")
    tables: dict[str, str | None] = {}
    for role, path in raw_tables.items():
        if path is None:
            if role not in OPTIONAL_TABLE_ROLES:
                raise ValueError(f"{context} must deliver its {role} table")
            tables[role] = None
        else:
            tables[role] = _relative_path(path, f"{context}.tables.{role}")
    raw_endpoints = _mapping(item["endpoints"], f"{context}.endpoints")
    endpoints = {
        _text(label, f"{context}.endpoints"): _text(value, f"{context}.endpoints.{label}")
        for label, value in raw_endpoints.items()
    }
    datasets = tuple(
        _load_dataset(
            raw_dataset,
            index,
            context=context,
            contracts=contracts,
            pyaging=pyaging,
            endpoints=endpoints,
        )
        for index, raw_dataset in enumerate(
            item["datasets"] if isinstance(item["datasets"], list) else ()
        )
    )
    if not datasets:
        raise ValueError(f"{context}.datasets must be a non-empty list")
    names = [dataset.dataset for dataset in datasets]
    if len(set(names)) != len(names):
        raise ValueError(f"{context} repeats a dataset")
    labels = [dataset.label for dataset in datasets]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{context} repeats a provider dataset label")
    gaming_keys = [(dataset.gaming_label, dataset.endpoint_label) for dataset in datasets]
    if len(set(gaming_keys)) != len(gaming_keys):
        raise ValueError(f"{context} maps two datasets to one fixed-attack label and endpoint")
    if set(endpoints) != {dataset.endpoint_label for dataset in datasets}:
        raise ValueError(f"{context}.endpoints must map exactly the datasets' endpoint labels")
    cohorts = {biological_cohort(contracts, name) for name in names}
    if len(cohorts) != 1:
        raise ValueError(f"{context} datasets must share one registered biological cohort")
    raw_clocks = _mapping(item["clocks"], f"{context}.clocks")
    used = {clock for dataset in datasets for clock in dataset.clocks}
    if set(raw_clocks) != used:
        raise ValueError(f"{context}.clocks must declare exactly the datasets' clocks")
    clock_labels: dict[str, str] = {}
    scorers: dict[str, str] = {}
    for clock, raw_clock in raw_clocks.items():
        entry = _exact(raw_clock, _CLOCK_FIELDS, f"{context}.clocks.{clock}")
        label = _text(entry["label"], f"{context}.clocks.{clock}.label")
        if label in clock_labels:
            raise ValueError(f"{context} maps clock label {label!r} twice")
        clock_labels[label] = clock
        scorers[clock] = _text(entry["scorer"], f"{context}.clocks.{clock}.scorer")
    inventory = _gaming_inventory(item["gaming_inventory"], context, endpoints)
    blocks = {block.dataset: block for block in inventory}
    provider_clock = {clock: label for label, clock in clock_labels.items()}
    for dataset in datasets:
        block = blocks.get(dataset.gaming_label)
        if (
            block is None
            or dataset.endpoint_label not in block.endpoints
            or not {provider_clock[clock] for clock in dataset.clocks} <= set(block.clocks)
        ):
            raise ValueError(
                f"{context}.gaming_inventory does not hold dataset {dataset.dataset}'s rows"
            )
    seeds = _martingale_seeds(item["martingale_seeds"], context, datasets)
    return ExternalDelivery(
        key=key,
        provider=" ".join(_text(item["provider"], f"{context}.provider").split()),
        directory=_relative_path(item["directory"], f"{context}.directory"),
        tables=MappingProxyType(tables),
        pins=_delivery_pins(tuple(names), tables, contracts, context),
        endpoints=MappingProxyType(endpoints),
        gaming_inventory=inventory,
        unused_gaming_variants=_texts(item["unused_gaming_variants"], f"{context}.unused"),
        datasets=datasets,
        clock_labels=MappingProxyType(clock_labels),
        scorers=MappingProxyType(scorers),
        martingale_min_bin_size=_positive_integer(
            item["martingale_min_bin_size"], f"{context}.martingale_min_bin_size"
        ),
        martingale_seeds=seeds,
    )


def load_external_deliveries(
    path: Path = EXTERNAL_FRAMES_PATH,
    *,
    contracts: Mapping[str, DatasetContract] | None = None,
    pyaging: PyagingConfig | None = None,
) -> tuple[ExternalDelivery, ...]:
    """Load and validate every declared delivery against the registry and clock contract.

    Raises:
        ValueError: If a field is missing or unknown, a dataset is unregistered, not
            restricted, or of another modality than its clocks, an endpoint label does not
            map to the registry endpoint, the datasets of a delivery do not share one
            biological cohort, or the registry does not pin exactly the delivered tables.
    """
    document = _load_yaml_root(Path(path))
    root = _exact(document, frozenset({"schema_version", "deliveries"}), str(path))
    if root["schema_version"] != 1 or type(root["schema_version"]) is not int:
        raise ValueError(f"{path}: unsupported schema_version")
    contracts = load_dataset_contracts(DEFAULT_DATASETS_PATH) if contracts is None else contracts
    pyaging = repository_pyaging() if pyaging is None else pyaging
    raw = _mapping(root["deliveries"], f"{path}.deliveries")
    deliveries = tuple(
        _load_delivery(_text(key, "delivery key"), value, contracts=contracts, pyaging=pyaging)
        for key, value in raw.items()
    )
    datasets = [dataset.dataset for delivery in deliveries for dataset in delivery.datasets]
    if len(set(datasets)) != len(datasets):
        raise ValueError("an external dataset is declared by two deliveries")
    return deliveries


@lru_cache(maxsize=1)
def declared_external_deliveries() -> tuple[ExternalDelivery, ...]:
    """Return the repository's validated deliveries, loaded once on first use."""
    return load_external_deliveries()


def external_frame_modalities() -> Mapping[tuple[str, str], str]:
    """Return every external frame's modality, in delivery, dataset and clock order."""
    return MappingProxyType(
        {
            frame: modality
            for delivery in declared_external_deliveries()
            for frame, modality in delivery.frame_modalities().items()
        }
    )


def external_datasets() -> tuple[ExternalDataset, ...]:
    """Return every external dataset in publication order."""
    return tuple(
        dataset for delivery in declared_external_deliveries() for dataset in delivery.datasets
    )


def delivered_table_path(delivery: ExternalDelivery, role: str, *, root: Path = ROOT) -> Path:
    """Return one delivered table's path after checking its bytes against the registry pin.

    Raises:
        ValueError: If the role was not delivered, the path is not a regular file inside
            the delivery directory, or its size or SHA-256 differs from the pin.
    """
    relative = delivery.tables.get(role)
    if relative is None:
        raise ValueError(f"{delivery.key} did not deliver a {role} table")
    directory = (Path(root) / delivery.directory).resolve(strict=True)
    path = directory / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory):
        raise ValueError(f"{delivery.key} {role} table is not a regular file: {path}")
    pin = delivery.pins[role]
    if path.stat().st_size != pin.size_bytes or sha256_file(path) != pin.sha256:
        raise ValueError(f"{delivery.key} {role} table differs from its registry pin: {path}")
    return path


def read_csv_exact(source: Path | io.BytesIO, *, sep: str = ",") -> pd.DataFrame:
    """Read a CSV with round-trip-exact floats, so re-serialized values keep their digits."""
    # pandas accepts round_trip at runtime, but its bundled type annotation omits it.
    return pd.read_csv(source, sep=sep, float_precision="round_trip")  # ty: ignore[no-matching-overload]


def read_delivered_table(
    delivery: ExternalDelivery, role: str, *, columns: tuple[str, ...], root: Path = ROOT
) -> pd.DataFrame:
    """Read one pinned delivered table, requiring exactly ``columns`` in that order.

    The reader parses floats round-trip exactly, so a value that pandas re-serializes
    keeps its delivered digits. The frame inventory is tab-separated, and every other
    table is CSV.

    Raises:
        ValueError: If the pin check fails or the columns differ.
    """
    path = delivered_table_path(delivery, role, root=root)
    table = read_csv_exact(path, sep="\t" if role == "frames" else ",")
    if tuple(table.columns) != tuple(columns):
        raise ValueError(
            f"{delivery.key} {role} columns differ from the repository schema: "
            f"expected {list(columns)}, found {list(table.columns)}"
        )
    return table


def relabel_external_frames(
    table: pd.DataFrame,
    delivery: ExternalDelivery,
    *,
    role: str,
    endpoint_column: str | None,
) -> pd.DataFrame:
    """Map the provider's dataset, clock and endpoint labels to repository identifiers.

    Every row must belong to a declared frame of ``delivery``, with the dataset's
    endpoint label and registry modality, and every declared frame must be present.

    Raises:
        ValueError: If a label is undeclared, a row's endpoint or modality differs from
            its dataset's declaration, or the frame set differs from the declaration.
    """
    datasets = {dataset.label: dataset for dataset in delivery.datasets}
    result = table.copy(deep=True)
    unknown = sorted(set(result["dataset"].astype(str)) - set(datasets))
    if unknown:
        raise ValueError(f"{delivery.key} {role} has undeclared dataset labels: {unknown}")
    rows = [datasets[label] for label in result["dataset"]]
    if (
        endpoint_column is not None
        and not result[endpoint_column].eq([dataset.endpoint_label for dataset in rows]).all()
    ):
        raise ValueError(f"{delivery.key} {role} rows carry another endpoint than their dataset")
    if not result["modality"].eq([dataset.modality for dataset in rows]).all():
        raise ValueError(f"{delivery.key} {role} rows carry another modality than their dataset")
    clocks = [delivery.clock_labels.get(str(label)) for label in result["clock"]]
    if any(
        clock is None or clock not in dataset.clocks
        for clock, dataset in zip(clocks, rows, strict=True)
    ):
        raise ValueError(f"{delivery.key} {role} has an undeclared clock label")
    result["dataset"] = [dataset.dataset for dataset in rows]
    result["clock"] = clocks
    if endpoint_column is not None:
        result[endpoint_column] = [dataset.endpoint for dataset in rows]
    observed = set(result[["dataset", "clock"]].itertuples(index=False, name=None))
    expected = set(delivery.frame_modalities())
    if observed != expected:
        raise ValueError(
            f"{delivery.key} {role} frames differ from the declaration: "
            f"missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}"
        )
    return result


def frame_inventory(delivery: ExternalDelivery, *, root: Path = ROOT) -> pd.DataFrame:
    """Return the delivery's relabelled frame inventory (``n`` and ``n_events`` per frame).

    The function first checks each dataset's rows against its registry schema.

    Raises:
        ValueError: If a dataset's rows violate its registry schema, the inventory
            repeats a frame, or a count is not a positive integer or exceeds the frame's
            participants.
    """
    raw = read_delivered_table(delivery, "frames", columns=FRAME_INVENTORY_COLUMNS, root=root)
    contracts = load_dataset_contracts(DEFAULT_DATASETS_PATH)
    for dataset in delivery.datasets:
        rows = raw.loc[raw["dataset"].eq(dataset.label)].reset_index(drop=True)
        violations = validate_frame(rows, contracts[dataset.dataset].schema).violations
        if violations:
            raise ValueError(f"{dataset.dataset} frame inventory violates its schema: {violations}")
    table = relabel_external_frames(raw, delivery, role="frames", endpoint_column="endpoint")
    if table.duplicated(["dataset", "clock"]).any():
        raise ValueError(f"{delivery.key} frame inventory repeats a frame")
    counts = table[["n", "n_events"]]
    if (
        not all(pd.api.types.is_integer_dtype(dtype) for dtype in counts.dtypes)
        or (counts <= 0).any(axis=None)
        or (table["n_events"] > table["n"]).any()
    ):
        raise ValueError(f"{delivery.key} frame inventory counts are invalid")
    return table


def require_inventory_counts(
    table: pd.DataFrame, delivery: ExternalDelivery, *, role: str, root: Path = ROOT
) -> None:
    """Require every relabelled row's ``n`` and ``n_events`` to equal its frame inventory.

    A table without count columns (the dose sweeps) has nothing to check.

    Raises:
        ValueError: If a count differs from the delivery's frame inventory.
    """
    inventory = frame_inventory(delivery, root=root).set_index(["dataset", "clock"])
    keys = pd.MultiIndex.from_frame(table[["dataset", "clock"]])
    for column in ("n", "n_events"):
        if column not in table.columns:
            continue
        expected = inventory[column].reindex(keys).to_numpy()
        if not (table[column].to_numpy() == expected).all():
            raise ValueError(f"{delivery.key} {role} {column} differs from the frame inventory")


def external_rows(
    role: str, *, columns: tuple[str, ...], endpoint_column: str | None, root: Path = ROOT
) -> pd.DataFrame | None:
    """Return every delivery's relabelled rows of one table role, in publication order.

    The function returns ``None`` when no delivery has delivered the role, which only an
    optional role allows, so a consumer can omit the external frames. A role that only
    some deliveries have delivered raises an error, because a figure cannot cover just
    part of the external frames.

    Raises:
        ValueError: If only some deliveries deliver the role, or any check of
            :func:`read_delivered_table`, :func:`relabel_external_frames` or
            :func:`require_inventory_counts` fails.
    """
    deliveries = declared_external_deliveries()
    delivered = [delivery for delivery in deliveries if delivery.tables[role] is not None]
    if not delivered:
        return None
    if len(delivered) != len(deliveries):
        raise ValueError(f"the {role} table is delivered for only some external deliveries")
    parts = []
    for delivery in delivered:
        table = relabel_external_frames(
            read_delivered_table(delivery, role, columns=columns, root=root),
            delivery,
            role=role,
            endpoint_column=endpoint_column,
        )
        require_inventory_counts(table, delivery, role=role, root=root)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def delivered_table_paths(*, root: Path = ROOT) -> tuple[Path, ...]:
    """Return every delivered table of every delivery, each checked against its pin."""
    return tuple(
        delivered_table_path(delivery, role, root=root)
        for delivery in declared_external_deliveries()
        for role, relative in delivery.tables.items()
        if relative is not None
    )


def external_martingale_seed(frame_key: tuple[str, str]) -> int | None:
    """Return an external frame's declared bootstrap seed, else ``None``."""
    for delivery in declared_external_deliveries():
        if frame_key in delivery.martingale_seeds:
            return delivery.martingale_seeds[frame_key]
    return None


def external_martingale_min_bin_size(frame_key: tuple[str, str]) -> int | None:
    """Return the declared disclosure floor of an external frame's bins, else ``None``."""
    for delivery in declared_external_deliveries():
        if frame_key in delivery.frame_modalities():
            return delivery.martingale_min_bin_size
    return None


__all__ = [
    "EXTERNAL_FRAMES_PATH",
    "FRAME_INVENTORY_COLUMNS",
    "OPTIONAL_TABLE_ROLES",
    "TABLE_ROLES",
    "ExternalDataset",
    "ExternalDelivery",
    "GamingBlock",
    "TablePin",
    "declared_external_deliveries",
    "delivered_table_path",
    "delivered_table_paths",
    "external_datasets",
    "external_frame_modalities",
    "external_martingale_min_bin_size",
    "external_martingale_seed",
    "external_rows",
    "frame_inventory",
    "load_external_deliveries",
    "read_csv_exact",
    "read_delivered_table",
    "relabel_external_frames",
    "require_inventory_counts",
]
