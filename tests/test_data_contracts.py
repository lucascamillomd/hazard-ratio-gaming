"""Tests for immutable dataset contracts and observational frame validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from contracts.repository_inventory import CLOCKS_BY_DATASET, EXTERNAL_CLOCKS_BY_DATASET
from pandas.testing import assert_frame_equal
from typed_invocation import mutate_object, setitem_object

from hrgaming import configuration as config
from hrgaming.analysis_frames import declared_dataset_order
from hrgaming.configuration import DEFAULT_DATASETS_PATH
from hrgaming.data_contracts import (
    DatasetContract,
    DatasetSchema,
    biological_cohort,
    load_dataset_contracts,
    load_dataset_schema,
)

DECLARED_DATASET_IDS = frozenset(CLOCKS_BY_DATASET) | frozenset(EXTERNAL_CLOCKS_BY_DATASET)
RETIRED_SCHEMA_IDS = frozenset({"GSE279950", "GSE240704", "GSE243240"})
"""Retired cohorts whose schemas stay byte-identical only to authenticate old records."""


def _valid_schema() -> dict[str, Any]:
    """Return one schema fixture exercising every supported constraint."""
    return {
        "schema_version": 1,
        "dataset_id": "demo",
        "row_grain": "one row per observation",
        "fields": [
            {
                "name": "id",
                "type": "integer",
                "logical_type": "identifier",
                "unit": None,
                "nullable": False,
                "key": True,
                "description": "Stable observation identifier.",
                "inclusive_range": {"minimum": 1, "maximum": 4},
            },
            {
                "name": "group",
                "type": "string",
                "logical_type": "categorical",
                "unit": None,
                "nullable": False,
                "key": False,
                "description": "Demonstration group.",
                "categories": ["a", "b"],
            },
            {
                "name": "start",
                "type": "number",
                "logical_type": "continuous",
                "unit": "days",
                "nullable": False,
                "key": False,
                "description": "Interval start.",
                "inclusive_range": {"minimum": 0.0, "maximum": 10.0},
            },
            {
                "name": "end",
                "type": "number",
                "logical_type": "continuous",
                "unit": "days",
                "nullable": False,
                "key": False,
                "description": "Interval end.",
                "inclusive_range": {"minimum": 0.0, "maximum": 10.0},
            },
            {
                "name": "flag",
                "type": "boolean",
                "logical_type": "boolean",
                "unit": None,
                "nullable": False,
                "key": False,
                "description": "Demonstration Boolean flag.",
            },
        ],
        "ordered_keys": ["id"],
        "rules": [{"type": "compare_fields", "left": "start", "operator": "le", "right": "end"}],
        "joins": [
            {
                "name": "subjects",
                "local_fields": ["id"],
                "reference_fields": ["subject_id"],
                "reference_keys": [[1], [2], [3]],
                "cardinality": "many_to_one",
                "unmatched_policy": "error",
            }
        ],
    }


def _valid_contract() -> dict[str, Any]:
    """Return one complete registry entry independent of real data files."""
    return {
        "id": "demo",
        "title": "Demonstration cohort",
        "source": {"name": "Example archive", "identifier": "EXAMPLE:1"},
        "received_form": "A tabular export supplied by the upstream Example archive.",
        "acquisition": {
            "method": "automatic",
            "manual_boundary": "No manual acquisition step is required.",
        },
        "release_identity": "release 2026-01",
        "expected_files": [{"name": "demo.csv", "sha256": "a" * 64, "size_bytes": 123}],
        "access": {
            "classification": "public",
            "license": "CC0-1.0",
            "consent": "Not applicable to this synthetic fixture.",
            "restrictions": "None.",
        },
        "row_grains": {
            "raw": "one row per received observation",
            "processed": "one row per harmonized observation",
            "analysis": "one row per analysis observation",
        },
        "schema": "schemas/demo.schema.yaml",
        "upstream_source": "Example archive release endpoint",
        "downstream_stages": ["02_preprocessing", "04_analysis"],
        "modalities": ["dnam"],
        "endpoint": "OS",
        "dependence": None,
    }


def _write_registry(
    tmp_path: Path, *, contract: dict[str, Any] | None = None, schema: dict[str, Any] | None = None
) -> Path:
    """Write a complete local registry and its referenced dataset schema."""
    schema_path = tmp_path / "schemas/demo.schema.yaml"
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(
        yaml.safe_dump(schema or _valid_schema(), sort_keys=False), encoding="utf-8"
    )
    path = tmp_path / "datasets.yaml"
    path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "datasets": {"demo": contract or _valid_contract()}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _valid_frame() -> pd.DataFrame:
    """Return a frame satisfying the complete schema fixture."""
    index = pd.Index(["row-c", "row-a", "row-b"], name="source_row")
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "group": pd.Series(["a", "b", "a"], index=index, dtype="string"),
            "start": [0.0, 1.0, 2.0],
            "end": [1.0, 2.0, 3.0],
            "flag": [True, False, True],
        },
        index=index,
    )
    frame.attrs["units"] = {"start": "days", "end": "days"}
    return frame


def _loaded_schema(tmp_path: Path, schema: dict[str, Any] | None = None) -> DatasetSchema:
    """Return the schema loaded through its registry reference."""
    return load_dataset_contracts(_write_registry(tmp_path, schema=schema))["demo"].schema


def _codes(report: Any) -> tuple[str, ...]:
    return tuple(item.code for item in report.violations)


def _snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy whose attrs no longer alias the original frame's."""
    before = frame.copy(deep=True)
    before.attrs.clear()
    before.attrs.update({"units": dict(frame.attrs["units"])})
    return before


def _assert_unchanged(frame: pd.DataFrame, before: pd.DataFrame) -> None:
    assert_frame_equal(frame, before, check_exact=True, check_like=False)
    assert frame.attrs == before.attrs


class _CountingInvalidComparison:
    """Invalid number-like value that records forbidden ordered comparisons."""

    def __init__(self) -> None:
        self.comparisons = 0

    def __le__(self, other: object) -> bool:
        self.comparisons += 1
        raise RuntimeError("invalid values must not be compared")


def test_loader_returns_sorted_read_only_typed_contracts(tmp_path: Path) -> None:
    """Contracts are typed, sorted, and protected by a read-only mapping."""
    first, second = _valid_contract(), _valid_contract()
    first["id"], second["id"] = "zeta", "alpha"
    schema = _valid_schema()
    schema["dataset_id"] = "zeta"
    path = _write_registry(tmp_path, contract=first, schema=schema)
    alpha_schema = _valid_schema()
    alpha_schema["dataset_id"] = "alpha"
    (tmp_path / "schemas/alpha.schema.yaml").write_text(
        yaml.safe_dump(alpha_schema, sort_keys=False), encoding="utf-8"
    )
    second["schema"] = "schemas/alpha.schema.yaml"
    root = yaml.safe_load(path.read_text(encoding="utf-8"))
    root["datasets"] = {"zeta": first, "alpha": second}
    path.write_text(yaml.safe_dump(root, sort_keys=False), encoding="utf-8")
    loaded = load_dataset_contracts(path)
    assert tuple(loaded) == ("alpha", "zeta")
    assert isinstance(loaded["alpha"], DatasetContract)
    with pytest.raises(TypeError):
        setitem_object(loaded, "other", loaded["alpha"])


def test_loader_rejects_unknown_and_duplicate_keys(tmp_path: Path) -> None:
    """Unknown and duplicate registry keys fail closed."""
    contract = _valid_contract()
    contract["invented"] = "surprise"
    with pytest.raises(ValueError, match="unknown"):
        load_dataset_contracts(_write_registry(tmp_path, contract=contract))
    path = _write_registry(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "schema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset_contracts(path)


def _write_two_cohort_registry(
    tmp_path: Path, *, parent_dependence: str | None, child_dependence: str | None
) -> Path:
    """Write a registry of two single-modality cohorts, ``parent`` and ``child``."""
    contracts = {}
    for name, dependence in (("parent", parent_dependence), ("child", child_dependence)):
        contract = _valid_contract()
        contract["id"] = name
        contract["schema"] = f"schemas/{name}.schema.yaml"
        contract["dependence"] = dependence
        schema = _valid_schema()
        schema["dataset_id"] = name
        schema_path = tmp_path / f"schemas/{name}.schema.yaml"
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema_path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
        contracts[name] = contract
    path = tmp_path / "datasets.yaml"
    path.write_text(
        yaml.safe_dump({"schema_version": 1, "datasets": contracts}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_single_modality_dependence_names_the_cohort_its_participants_come_from(
    tmp_path: Path,
) -> None:
    """A dependent cohort shares the biological cohort it names; others are their own."""
    contracts = load_dataset_contracts(
        _write_two_cohort_registry(tmp_path, parent_dependence=None, child_dependence="parent")
    )
    assert biological_cohort(contracts, "child") == "parent"
    assert biological_cohort(contracts, "parent") == "parent"


@pytest.mark.parametrize(
    ("parent_dependence", "child_dependence", "message"),
    [
        (None, "ghost", "unregistered cohort"),
        ("child", "parent", "independent cohort"),
        (None, "child", "another cohort"),
    ],
    ids=["unregistered", "chained", "self"],
)
def test_dependence_must_name_another_registered_independent_cohort(
    tmp_path: Path, parent_dependence: str | None, child_dependence: str, message: str
) -> None:
    """Reject a dependence on an unknown cohort, a dependent cohort, or the cohort itself."""
    path = _write_two_cohort_registry(
        tmp_path, parent_dependence=parent_dependence, child_dependence=child_dependence
    )
    with pytest.raises(ValueError, match=message):
        load_dataset_contracts(path)


def test_registry_declares_nhanes_dnam_a_participant_subset_of_nhanes_iv() -> None:
    """NHANES_DNAM is not an independent cohort, because its participants are NHANES IV's.

    The MESA AF and RNA-seq datasets are MESA Exam 1 participants, registered as drawn
    from the MESA proteomic cohort, so the three MESA datasets are one biological cohort.
    """
    contracts = load_dataset_contracts(DEFAULT_DATASETS_PATH)
    assert contracts["NHANES_DNAM"].dependence == "NHANES_IV"
    assert {
        dataset: biological_cohort(contracts, dataset)
        for dataset in contracts
        if biological_cohort(contracts, dataset) != dataset
    } == {
        "NHANES_DNAM": "NHANES_IV",
        "MESA_PROTEOME_AF": "MESA_PROTEOME_T2D",
        "MESA_RNA_T2D": "MESA_PROTEOME_T2D",
    }


def test_integer_categories_load_and_validate_with_exact_no_bool_semantics(tmp_path: Path) -> None:
    """Integer categories support exact integers while rejecting boolean substitutions."""
    schema_data = _valid_schema()
    schema_data["fields"][0]["logical_type"] = "categorical"
    schema_data["fields"][0]["categories"] = [1, 2, 3]
    schema = _loaded_schema(tmp_path, schema_data)
    assert schema.fields[0].categories == (1, 2, 3)
    assert "category" not in _codes(config.validate_frame(_valid_frame(), schema))
    assert "category" in _codes(config.validate_frame(_valid_frame().assign(id=[1, 2, 4]), schema))

    schema_data["fields"][0]["categories"] = [True]
    with pytest.raises(ValueError, match=r"categor.*integer"):
        load_dataset_contracts(_write_registry(tmp_path, schema=schema_data))


def test_validate_frame_accepts_valid_frame_with_immutable_report(tmp_path: Path) -> None:
    """Valid data yield an immutable passing report that carries the frame identity."""
    report = config.validate_frame(_valid_frame(), _loaded_schema(tmp_path))
    assert report.passed is True
    assert (report.dataset_id, report.schema_version, report.row_count) == ("demo", 1, 3)
    assert report.checked_fields == ("id", "group", "start", "end", "flag")
    assert report.violations == ()
    with pytest.raises(FrozenInstanceError):
        mutate_object(report, "__setattr__", "passed", False)


def _with_start_unit(frame: pd.DataFrame, unit: str) -> pd.DataFrame:
    frame.attrs["units"]["start"] = unit
    return frame


def _one_to_one_join(schema: dict[str, Any]) -> None:
    schema["joins"][0]["cardinality"] = "one_to_one"


@pytest.mark.parametrize(
    ("mutation", "schema_edit", "expected_code"),
    [
        (lambda frame: frame.drop(columns=["group"]), None, "missing_field"),
        (lambda frame: frame.assign(extra=1), None, "unknown_field"),
        (lambda frame: frame.assign(id=["1", "2", "3"]), None, "dtype"),
        (lambda frame: frame.assign(group=["a", "invalid", "a"]), None, "category"),
        (lambda frame: frame.assign(start=[0.0, -1.0, 2.0]), None, "range"),
        (lambda frame: frame.assign(group=["a", None, "a"]), None, "nullability"),
        (lambda frame: frame.assign(id=[1, 1, 3]), None, "duplicate_key"),
        (
            lambda frame: frame.assign(
                id=pd.Series([1, None, 3], dtype="Int64", index=frame.index)
            ),
            None,
            "null_key",
        ),
        (lambda frame: frame.assign(id=[2, 1, 3]), None, "order"),
        (
            lambda frame: frame.assign(start=[0.0, 4.0, 2.0], end=[1.0, 2.0, 3.0]),
            None,
            "cross_field",
        ),
        (lambda frame: frame.assign(id=[1, 2, 4]), None, "join_unmatched"),
        (lambda frame: frame.assign(id=[1, 1, 3]), _one_to_one_join, "join_cardinality"),
        (lambda frame: _with_start_unit(frame, "hours"), None, "unit"),
    ],
    ids=[
        "missing_field",
        "unknown_field",
        "dtype",
        "category",
        "range",
        "nullability",
        "duplicate_key",
        "null_key",
        "order",
        "cross_field",
        "join_unmatched",
        "join_cardinality",
        "unit",
    ],
)
def test_validate_frame_reports_each_value_violation(
    tmp_path: Path,
    mutation: Callable[[pd.DataFrame], pd.DataFrame],
    schema_edit: Callable[[dict[str, Any]], None] | None,
    expected_code: str,
) -> None:
    """Each required failure class has a stable machine-readable code."""
    schema = _valid_schema()
    if schema_edit is not None:
        schema_edit(schema)
    report = config.validate_frame(mutation(_valid_frame()), _loaded_schema(tmp_path, schema))
    assert report.passed is False
    assert expected_code in _codes(report)


def test_validate_frame_reports_unexpected_unit_for_unitless_field(tmp_path: Path) -> None:
    """Explicit unit metadata on a declared unitless field is a deterministic failure."""
    frame = _valid_frame()
    frame.attrs["units"]["group"] = "label"
    report = config.validate_frame(frame, _loaded_schema(tmp_path))
    unexpected = next(item for item in report.violations if item.code == "unexpected_unit")
    assert unexpected.fields == ("group",)
    assert unexpected.count == 1


def test_cross_field_skips_operators_for_primitive_type_invalid_values(tmp_path: Path) -> None:
    """Invalid scalar types are marked uncomparable without invoking their operators."""
    frame = _valid_frame()
    invalid = _CountingInvalidComparison()
    frame["start"] = pd.Series([0.0, invalid, 2.0], index=frame.index, dtype="object")
    report = config.validate_frame(frame, _loaded_schema(tmp_path))
    failure = next(item for item in report.violations if item.code == "cross_field_type")
    assert failure.row_labels == ("row-a",)
    assert invalid.comparisons == 0


def test_cross_field_marks_out_of_category_values_uncomparable(tmp_path: Path) -> None:
    """Primitive-valid values outside a categorical logical type are not compared."""
    schema_data = _valid_schema()
    schema_data["fields"][0]["logical_type"] = "categorical"
    schema_data["fields"][0]["categories"] = [1, 2, 3]
    schema_data["rules"] = [
        {"type": "compare_fields", "left": "id", "operator": "le", "right": "id"}
    ]
    report = config.validate_frame(
        _valid_frame().assign(id=[1, 4, 3]), _loaded_schema(tmp_path, schema_data)
    )
    assert "category" in _codes(report)
    failure = next(item for item in report.violations if item.code == "cross_field_type")
    assert failure.row_labels == ("row-a",)


def test_validate_frame_honors_allow_unmatched_policy(tmp_path: Path) -> None:
    """Explicit allow policy suppresses unmatched-key failures."""
    schema_data = _valid_schema()
    schema_data["joins"][0]["unmatched_policy"] = "allow"
    report = config.validate_frame(
        _valid_frame().assign(id=[1, 2, 4]), _loaded_schema(tmp_path, schema_data)
    )
    assert "join_unmatched" not in _codes(report)


@pytest.mark.parametrize("invalid", [False, True])
def test_validation_never_mutates_or_filters_input(tmp_path: Path, invalid: bool) -> None:
    """Passing and failing checks preserve exact frame state."""
    frame = _valid_frame()
    if invalid:
        frame.loc["row-a", "group"] = "invalid"
    before = _snapshot(frame)
    config.validate_frame(frame, _loaded_schema(tmp_path))
    _assert_unchanged(frame, before)


def _load_analysis_ready_fixture(dataset_id: str, schema: DatasetSchema) -> pd.DataFrame:
    """Read one exact-ID synthetic contract fixture and attach declared units."""
    fixture = Path(__file__).parent / "fixtures/data_contracts" / f"{dataset_id}.csv"
    frame = pd.read_csv(fixture)
    frame.attrs["units"] = {
        field.name: field.unit for field in schema.fields if field.unit is not None
    }
    return frame


def test_every_declared_dataset_has_one_consumed_machine_readable_schema() -> None:
    """Require the exact registry key set and exactly one schema file per dataset."""
    # Pin the registry independently of the clock inventory it is also shared with.
    assert DECLARED_DATASET_IDS == frozenset(
        {
            "GSE224218",
            "NHANES_DNAM",
            "NHANES_III",
            "NHANES_IV",
            "TCGA-SKCM",
            "TCGA-NORMAL",
            "MGH_COVID19",
            "MESA_PROTEOME_T2D",
            "MESA_PROTEOME_AF",
            "MESA_RNA_T2D",
        }
    )
    contracts = load_dataset_contracts(DEFAULT_DATASETS_PATH)
    assert frozenset(contracts) == DECLARED_DATASET_IDS
    assert frozenset(declared_dataset_order()) == DECLARED_DATASET_IDS
    assert tuple(contracts) == tuple(sorted(DECLARED_DATASET_IDS))
    schema_files = set((DEFAULT_DATASETS_PATH.parent / "schemas").glob("*.schema.yaml"))
    assert {path.stem.removesuffix(".schema") for path in schema_files} == (
        DECLARED_DATASET_IDS | RETIRED_SCHEMA_IDS
    )
    assert not RETIRED_SCHEMA_IDS & set(contracts)

    for dataset_id, contract in contracts.items():
        schema = load_dataset_schema(DEFAULT_DATASETS_PATH.parent / contract.schema_reference)
        assert schema == contract.schema
        assert schema.dataset_id == dataset_id
        assert all(field.description for field in schema.fields)
        report = config.validate_frame(_load_analysis_ready_fixture(dataset_id, schema), schema)
        assert report.dataset_id == dataset_id
        assert report.violations == ()


@pytest.mark.parametrize("dataset", ["NHANES_DNAM", "NHANES_III", "NHANES_IV"])
def test_nhanes_clock_units_follow_the_pyaging_clock_contract(dataset: str) -> None:
    """Each NHANES clock column carries the unit pyaging.yaml declares (HD is unitless)."""
    contract = load_dataset_contracts(DEFAULT_DATASETS_PATH)[dataset]
    clocks = config.repository_pyaging().clocks
    units = {field.name: field.unit for field in contract.schema.fields if field.name in clocks}
    assert units
    assert units == {clock: clocks[clock].unit for clock in units}


def test_tcga_normal_schema_validates_diagnosis_origin_rows():
    """The pooled normal schema checks identifiers, project, outcome and four RNA scores."""
    contract = load_dataset_contracts(DEFAULT_DATASETS_PATH)["TCGA-NORMAL"]
    schema = contract.schema
    assert {field.name for field in schema.fields} == {
        "case_id",
        "sample_id",
        "project_id",
        "age_years",
        "female",
        "time_days",
        "event",
        "tage_mortality",
        "tage_chronoage",
        "pasta_reg",
        "pasta",
    }
    frame = _load_analysis_ready_fixture("TCGA-NORMAL", schema)
    assert config.validate_frame(frame, schema).violations == ()
    frame.loc[0, "event"] = 2
    assert config.validate_frame(frame, schema).violations
    assert {Path(item.path).name for item in contract.expected_files} == {
        "selected_samples.csv",
        "phenotype.csv",
        "clinical_exclusions.csv",
        "TCGA-NORMAL_transcriptomic_scores.csv",
    }
    skcm = load_dataset_contracts(DEFAULT_DATASETS_PATH)["TCGA-SKCM"]
    assert not {"tage_mortality", "tage_chronoage", "pasta_reg", "pasta"} & {
        field.name for field in skcm.schema.fields
    }
    assert all("transcriptomic_scores" not in item.path for item in skcm.expected_files)
