"""Tests for the external-frame declaration, the pinned delivered tables and the Stage 05 merge."""

from __future__ import annotations

import dataclasses
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results
from contracts.repository_inventory import EXTERNAL_CLOCKS_BY_DATASET, PUBLICATION_FRAME_KEYS
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import (
    declared_frame_keys,
    declared_scope,
    external_frame_keys,
    repository_frame_keys,
)
from hrgaming.configuration import analysis_from_values, load_analysis
from hrgaming.external_frames import (
    TABLE_ROLES,
    declared_external_deliveries,
    delivered_table_path,
    frame_inventory,
    load_external_deliveries,
    read_csv_exact,
    relabel_external_frames,
)
from hrgaming.figures.estimator_comparison import comparison_frame_keys
from hrgaming.paths import ROOT
from hrgaming.producers.external_merge import (
    MERGED_TABLES,
    merge_tables,
    ph_figure_source,
)
from hrgaming.producers.external_merge import (
    PH_SOURCE_FILENAME as PH_SOURCE,
)

ANALYSIS = load_analysis()
DELIVERY = declared_external_deliveries()[0]
REPOSITORY_TABLES = ROOT / "results/tables/in_repository"
# The in-repository tables are committed outputs; the PH producer's figure-source
# projection is an ignored intermediate, so the tests derive it from the PH table.
requires_repository_tables = pytest.mark.skipif(
    not all((REPOSITORY_TABLES / spec.filename).is_file() for spec in MERGED_TABLES),
    reason="the in-repository Stage 04/05 tables are not built in this checkout",
)


def test_publication_scope_is_the_in_repository_frames_then_the_external_frames():
    """scope.yaml counts both; the external frames follow the in-repository ones."""
    assert declared_frame_keys() == PUBLICATION_FRAME_KEYS
    assert declared_frame_keys() == (*repository_frame_keys(), *external_frame_keys())
    assert declared_scope().expected_frames == len(PUBLICATION_FRAME_KEYS)
    assert {dataset for dataset, _ in external_frame_keys()} == set(EXTERNAL_CLOCKS_BY_DATASET)


def test_declaration_maps_provider_labels_and_delivers_every_table():
    """Every role is declared and delivered, the age-residualized fits included."""
    assert tuple(DELIVERY.tables) == TABLE_ROLES
    assert [role for role, path in DELIVERY.tables.items() if path is None] == []
    assert DELIVERY.clock_labels["oa_Conventional_gen1_years"] == "organage_conventional"
    assert DELIVERY.clock_labels["oa_Organismal_gen2_loghaz"] == "organage_organismal_mortality"
    assert {dataset.endpoint for dataset in DELIVERY.datasets} == {
        "incident_treated_t2d",
        "incident_af",
    }


@requires_committed_results
def test_frame_inventory_matches_the_delivered_counts():
    """The relabelled inventory holds the twelve frames with their n and events."""
    inventory = frame_inventory(DELIVERY).set_index(["dataset", "clock"])
    assert set(inventory.index) == set(external_frame_keys())
    counts = inventory.groupby("dataset")[["n", "n_events"]].first()
    assert counts.loc["MESA_PROTEOME_T2D"].tolist() == [2976, 305]
    assert counts.loc["MESA_PROTEOME_AF"].tolist() == [3286, 61]
    assert counts.loc["MESA_RNA_T2D"].tolist() == [1010, 98]


@requires_committed_results
def test_delivered_table_that_differs_from_its_pin_fails(tmp_path: Path):
    """A changed byte in a delivered table fails before it is read."""
    target = tmp_path / DELIVERY.directory
    shutil.copytree(ROOT / DELIVERY.directory, target)
    assert delivered_table_path(DELIVERY, "frames", root=tmp_path).is_file()
    path = target / str(DELIVERY.tables["forest_hr_ci"])
    path.write_bytes(path.read_bytes().replace(b"0.98", b"0.99", 1))
    with pytest.raises(ValueError, match="differs from its registry pin"):
        delivered_table_path(DELIVERY, "forest_hr_ci", root=tmp_path)


def test_undelivered_role_has_no_path():
    """A role the declaration leaves null has nothing to read."""
    undelivered = dataclasses.replace(
        DELIVERY, tables={**DELIVERY.tables, "age_residualization": None}
    )
    with pytest.raises(ValueError, match="did not deliver"):
        delivered_table_path(undelivered, "age_residualization")


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("dataset", "MESA_unknown", "undeclared dataset labels"),
        ("clock", "oa_Brain_gen1_years", "undeclared clock label"),
        ("endpoint", "afib", "another endpoint"),
        ("modality", "dnam", "another modality"),
    ],
)
@requires_committed_results
def test_relabelling_rejects_undeclared_or_inconsistent_rows(column, value, message):
    """Each row must belong to a declared frame with its dataset's endpoint and modality."""
    table = pd.read_csv(delivered_table_path(DELIVERY, "forest_hr_ci"))
    table.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        relabel_external_frames(table, DELIVERY, role="forest_hr_ci", endpoint_column="endpoint")


@requires_committed_results
def test_relabelling_rejects_a_missing_frame():
    """A delivery that lost a frame cannot pass as complete."""
    table = pd.read_csv(delivered_table_path(DELIVERY, "forest_hr_ci"))
    table = table.loc[table.clock.ne("pasta")]
    with pytest.raises(ValueError, match="missing="):
        relabel_external_frames(table, DELIVERY, role="forest_hr_ci", endpoint_column="endpoint")


def test_registry_must_pin_exactly_the_delivered_tables(tmp_path: Path):
    """A declared table without a registry pin fails the declaration."""
    text = (ROOT / "config/external_frames.yaml").read_text()
    path = tmp_path / "external_frames.yaml"
    path.write_text(
        text.replace(
            "age_residualization: stage04_06/age_residualization.csv",
            "age_residualization: extra.csv",
        )
    )
    with pytest.raises(ValueError, match="registry pins"):
        load_external_deliveries(path)


def test_comparison_covers_every_frame_once_residualized_fits_are_delivered():
    """With the MESA residualized fits delivered, the comparison covers all declared frames."""
    assert comparison_frame_keys() == declared_frame_keys()


def _repository_inputs():
    payloads = {
        spec.filename: (REPOSITORY_TABLES / spec.filename).read_bytes() for spec in MERGED_TABLES
    }
    tables = {name: read_csv_exact(io.BytesIO(payload)) for name, payload in payloads.items()}
    return tables, payloads, ph_figure_source(tables["ph_assumption_tests.csv"])


@requires_repository_tables
def test_merge_appends_external_frames_after_unchanged_in_repository_rows():
    """Every merged table covers the publication frames; in-repository bytes lead it."""
    tables, payloads, source = _repository_inputs()
    merged, merged_payloads, ph_source = merge_tables(tables, payloads, source, ANALYSIS)
    for spec in MERGED_TABLES:
        table = merged[spec.filename]
        assert set(table[["dataset", "clock"]].itertuples(index=False, name=None)) == set(
            declared_frame_keys()
        )
        if spec.filename != "ph_assumption_tests.csv":
            assert merged_payloads[spec.filename].startswith(payloads[spec.filename])
    gaming = merged["all_gaming_results.csv"]
    assert len(gaming) == 2 * len(declared_frame_keys())
    assert set(gaming["attacked_variant"]) == {"log1p_x50", "w=0.99"}
    ph = merged["ph_assumption_tests.csv"]
    planned = len(declared_frame_keys()) * 3
    estimable = ph["ph_p"].notna().to_numpy()
    expected = np.where(
        estimable, multipletests(ph["ph_p"].fillna(1.0), method="fdr_bh")[1], np.nan
    )
    np.testing.assert_allclose(ph["q_p"], expected, rtol=0, atol=1e-15, equal_nan=True)
    assert set(ph["multiplicity_planned_n"]) == {planned}
    assert len(ph_source) == planned


@requires_repository_tables
def test_merge_fails_on_a_missing_required_external_value(monkeypatch):
    """An external row without a required estimate stops the merge."""
    import hrgaming.producers.external_merge as merge

    original = merge.external_rows

    def drop_hr(role, **kwargs):
        table = original(role, **kwargs)
        if role == "forest_hr_ci" and table is not None:
            table.loc[0, "hr"] = np.nan
        return table

    monkeypatch.setattr(merge, "external_rows", drop_hr)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match="lack required values"):
        merge_tables(tables, payloads, source, ANALYSIS)


@requires_repository_tables
def test_merge_fails_on_an_unconfigured_fixed_attack(monkeypatch):
    """The external fixed attacks must be the configured ones."""
    import hrgaming.producers.external_merge as merge

    monkeypatch.setattr(
        merge,
        "fixed_attack_labels",
        lambda _fixed: {"monotone": "log1p_x2", "age_blend": "w=0.99"},
    )
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match="undeclared attacked_variant or method label"):
        merge_tables(tables, payloads, source, ANALYSIS)


@requires_repository_tables
def test_merge_reproduces_the_published_tables():
    """The merge of the committed in-repository tables is the published bytes."""
    tables, payloads, source = _repository_inputs()
    _, merged_payloads, _ = merge_tables(tables, payloads, source, ANALYSIS)
    for name, payload in merged_payloads.items():
        assert payload == (ROOT / "results/tables" / name).read_bytes(), name


def _with_forest_row(tables, **values):
    forest = tables["forest_hr_ci.csv"].copy()
    for column, value in values.items():
        forest.loc[0, column] = value
    return {**tables, "forest_hr_ci.csv": forest}


@requires_repository_tables
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"hr": np.nan}, "finite positive hr"),
        ({"hr": -1.0}, "finite positive hr"),
        ({"ci_low": 5.0}, "positive and ordered"),
        ({"endpoint": "undeclared_endpoint"}, "declared one"),
        ({"fit_status": "converged"}, "fit_status holds an undeclared value"),
    ],
)
def test_merge_rejects_an_unusable_in_repository_row(values, message):
    """An in-repository row marked estimable must carry a usable HR and its endpoint."""
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=message):
        merge_tables(_with_forest_row(tables, **values), payloads, source, ANALYSIS)


@requires_repository_tables
@pytest.mark.parametrize(
    ("role", "column", "value", "message"),
    [
        ("forest_hr_ci", "hr", -1.0, "finite positive hr"),
        ("robust_validation", "robust_ci_high", 0.5, "positive and ordered"),
        ("ph_assumption_tests", "ph_p", 1.5, "ph_p lies outside"),
        ("gaming_sweeps", "HR", -2.0, "sweep HR"),
    ],
)
def test_merge_rejects_an_unusable_pinned_external_estimate(
    monkeypatch, role, column, value, message
):
    """The merge still checks a delivered row that passed its pin, so an ok HR of -1 fails."""
    import hrgaming.producers.external_merge as merge

    original = merge.external_rows

    def corrupt(table_role, **kwargs):
        table = original(table_role, **kwargs)
        if table_role == role and table is not None:
            table.loc[0, column] = value
        return table

    monkeypatch.setattr(merge, "external_rows", corrupt)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=message):
        merge_tables(tables, payloads, source, ANALYSIS)


@requires_repository_tables
def test_merge_grid_comes_from_the_effective_sweep_configuration():
    """Without dose 1 in the configuration, the tables' dose-1 rows fail the merge."""
    values = json.loads(ANALYSIS.canonical_json())
    values["sweeps"]["log1p_doses"] = [
        dose for dose in values["sweeps"]["log1p_doses"] if dose != 1
    ]
    analysis = analysis_from_values(values, source_files=ANALYSIS.source_files)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match="exact declared frame-grid product"):
        merge_tables(tables, payloads, source, analysis)


def _writer_calls():
    from hrgaming.analysis import gaming
    from hrgaming.producers import forest, r2d, sweeps
    from hrgaming.sensitivity import robust_validation

    return {
        "all_gaming_results.csv": lambda rows, **kw: gaming.serialize_gaming_results(
            rows, pyaging=ANALYSIS.pyaging, **kw
        ),
        "forest_hr_ci.csv": lambda rows, **kw: forest.serialize_forest_results(
            rows, pyaging=ANALYSIS.pyaging, **kw
        ),
        "gaming_sweeps.csv": lambda rows, **kw: sweeps.serialize_gaming_sweeps(
            rows, analysis=ANALYSIS, **kw
        ),
        "r2d_results.csv": lambda rows, **kw: r2d.serialize_r2d_results(
            rows, analysis=ANALYSIS, **kw
        ),
        "robust_validation.csv": lambda rows, **kw: robust_validation.serialize_validation_output(
            rows, pyaging=ANALYSIS.pyaging, config=ANALYSIS.robust_hr, **kw
        ),
    }


@requires_repository_tables
@pytest.mark.parametrize("filename", sorted(_writer_calls()))
def test_in_repository_writers_cannot_reach_the_published_tables(filename):
    """Only the merge publishes results/tables/; other writers default to in_repository and stay."""
    from hrgaming.paths import REPOSITORY_TABLES, TABLES

    write = _writer_calls()[filename]
    rows = read_csv_exact(REPOSITORY_TABLES / filename)
    assert list(write(rows)) == [REPOSITORY_TABLES / filename]
    with pytest.raises(ValueError, match="merged publication tables"):
        write(rows, tables_dir=TABLES)


@requires_repository_tables
def test_ph_writer_cannot_reach_the_published_table_or_source():
    """The PH pair is refused at the published table and the canonical ED8 source."""
    from hrgaming.paths import FIGURE_INTERMEDIATES, REPOSITORY_FIGURE_INTERMEDIATES, TABLES
    from hrgaming.producers import ph

    table, _payloads, source = _repository_inputs()
    rows = table["ph_assumption_tests.csv"]
    in_repository = {
        "table_path": REPOSITORY_TABLES / "ph_assumption_tests.csv",
        "source_path": REPOSITORY_FIGURE_INTERMEDIATES / PH_SOURCE,
    }
    assert set(ph._serialize_output_pair(rows, source, **in_repository)) == set(
        in_repository.values()
    )
    for role, published in (
        ("table_path", TABLES / "ph_assumption_tests.csv"),
        ("source_path", FIGURE_INTERMEDIATES / PH_SOURCE),
    ):
        with pytest.raises(ValueError, match="merged publication tables"):
            ph._serialize_output_pair(rows, source, **{**in_repository, role: published})


def test_declaration_rejects_duplicate_keys(tmp_path: Path):
    """A repeated key in the external declaration fails instead of keeping the last value."""
    text = (ROOT / "config/external_frames.yaml").read_text()
    path = tmp_path / "external_frames.yaml"
    path.write_text(
        text.replace(
            "    directory: results/external/mesa\n",
            "    directory: results/external/mesa\n    directory: results/external/other\n",
        )
    )
    with pytest.raises(ValueError, match="duplicate key"):
        load_external_deliveries(path)


def test_declaration_states_the_provider_bin_floor():
    """The MESA disclosure floor is declared, so the martingale check can enforce it."""
    assert DELIVERY.martingale_min_bin_size == 11


# The tests below cover column contracts, explicit set-aside, scope and cross-table consistency.


def _mutated(tables, filename, column, value, *, rows=(0,)):
    table = tables[filename].copy()
    if not pd.api.types.is_object_dtype(table[column]) and isinstance(value, str):
        table[column] = table[column].astype(object)
    elif pd.api.types.is_integer_dtype(table[column]) and isinstance(value, float):
        table[column] = table[column].astype(float)
    for row in rows:
        table.loc[row, column] = value
    return {**tables, filename: table}


_INSIDE_VARIANTS = [
    ("forest_hr_ci.csv", "p", 1.5, "outside \\[0, 1\\]"),
    ("forest_hr_ci.csv", "n_events", 153, "exceeds n"),
    ("forest_hr_ci.csv", "n", np.nan, "integral count"),
    ("forest_hr_ci.csv", "n", 151.5, "integral count"),
    ("forest_hr_ci.csv", "candidate", "log1p_x2", "undeclared value"),
    ("forest_hr_ci.csv", "weak_identification", "maybe", "boolean"),
    ("forest_hr_ci.csv", "hr", "garbage", "parse as numbers"),
    ("forest_hr_ci.csv", "fit_status", "converged", "undeclared value"),
    ("all_gaming_results.csv", "original_p", -0.01, "outside \\[0, 1\\]"),
    ("all_gaming_results.csv", "attacked_p", 1.5, "outside \\[0, 1\\]"),
    ("all_gaming_results.csv", "original_C", 1.2, "outside \\[0, 1\\]"),
    ("all_gaming_results.csv", "cox_status", "converged_somehow", "undeclared value"),
    ("all_gaming_results.csv", "attacked_variant", "log1p_x2", "undeclared value"),
    ("all_gaming_results.csv", "attacked_variant", "w=0.99", "configured one"),
    ("all_gaming_results.csv", "orient", -1, "clock declaration"),
    ("all_gaming_results.csv", "attacked_fit_rung", "made_up_rung", "undeclared value"),
    ("gaming_sweeps.csv", "HR", "garbage", "parse as numbers"),
    ("gaming_sweeps.csv", "p", 1.5, "outside \\[0, 1\\]"),
    ("gaming_sweeps.csv", "dose_label", "age-blend weight w", "configured one"),
    ("r2d_results.csv", "R2_D", 22.0, "outside \\[0, 1\\]"),
    ("r2d_results.csv", "signed_R2_D", -1.5, "outside \\[-1, 1\\]"),
    ("r2d_results.csv", "convergence", "sort_of", "undeclared value"),
    ("ph_assumption_tests.csv", "ph_representation", "other", "undeclared value"),
    ("robust_validation.csv", "quantile_count", 40.0, "effective configuration"),
    ("robust_validation.csv", "robust_p", np.inf, "infinite"),
    ("robust_validation.csv", "covariance_estimator", "sandwich", "undeclared value"),
]


@requires_repository_tables
@pytest.mark.parametrize(("filename", "column", "value", "message"), _INSIDE_VARIANTS)
def test_merge_rejects_each_column_contract_breach_in_repository(filename, column, value, message):
    """Numbers parse, probabilities lie in [0, 1], counts are whole, labels are declared."""
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=f"in-repository {filename}.*{message}|{message}"):
        merge_tables(_mutated(tables, filename, column, value), payloads, source, ANALYSIS)


def _corrupt_delivered(monkeypatch, role, change):
    """Corrupt one delivered table after its pin check, as a revised pin would allow."""
    import hrgaming.external_frames as frames
    import hrgaming.producers.external_merge as merge

    original = frames.read_delivered_table

    def read(delivery, table_role, **kwargs):
        table = original(delivery, table_role, **kwargs)
        return change(table.copy()) if table_role == role else table

    monkeypatch.setattr(frames, "read_delivered_table", read)
    monkeypatch.setattr(merge, "read_delivered_table", read)


def _published_row(table):
    """Return the first delivered row that is published (not set aside)."""
    kept = table["clock"].isin(DELIVERY.clock_labels)
    if "attacked_variant" in table.columns:
        kept &= table["attacked_variant"].isin(["log1p_x50", "w=0.99"])
        kept &= table["dataset"].isin({dataset.gaming_label for dataset in DELIVERY.datasets})
    return table.index[kept][0]


def _set(column, value):
    def change(table):
        if isinstance(value, str) and not pd.api.types.is_object_dtype(table[column]):
            table[column] = table[column].astype(object)
        table.loc[_published_row(table), column] = value
        return table

    return change


def _swap_sweep_series(table):
    rows = table["dataset"].eq("MESA_e1_proteome_T2D")
    first, second = "oa_Conventional_gen1_years", "oa_Organismal_gen1_years"
    clocks = table.loc[rows, "clock"]
    table.loc[rows, "clock"] = clocks.map({first: second, second: first}).fillna(clocks)
    return table


def _extra_gaming_row(endpoint=None, clock=None):
    def change(table):
        row = table.iloc[[0]].copy()
        if endpoint is not None:
            row["primary_endpoint"] = endpoint
        if clock is not None:
            row["clock"] = clock
        return pd.concat([table, row], ignore_index=True)

    return change


_EXTERNAL_VARIANTS = [
    ("forest_hr_ci", _set("p", 1.5), "outside \\[0, 1\\]"),
    ("forest_hr_ci", _set("hr", "garbage"), "parse as numbers"),
    ("gaming_sweeps", _set("HR", "garbage"), "parse as numbers"),
    ("gaming_sweeps", _set("p", -0.2), "outside \\[0, 1\\]"),
    ("r2d_results", _set("R2_D", 3.0), "outside \\[0, 1\\]"),
    ("gaming_sweeps", _swap_sweep_series, "disagree for frame"),
    ("all_gaming_results", _extra_gaming_row(endpoint="unknown_endpoint"), "inventory"),
    ("all_gaming_results", _extra_gaming_row(clock="pasta"), "inventory"),
    ("all_gaming_results", _extra_gaming_row(clock="oa_Unknown_gen1_years"), "inventory"),
    ("all_gaming_results", _extra_gaming_row(), "exactly once per variant"),
    ("all_gaming_results", _set("cox_status", "unknown"), "undeclared value"),
    ("all_gaming_results", _set("original_p", -0.5), "outside \\[0, 1\\]"),
]


@requires_repository_tables
@pytest.mark.parametrize(("role", "change", "message"), _EXTERNAL_VARIANTS)
def test_merge_rejects_each_breach_in_a_pinned_delivery(monkeypatch, role, change, message):
    """Delivered rows obey the same contracts; nothing is dropped without a declared reason."""
    _corrupt_delivered(monkeypatch, role, change)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=message):
        merge_tables(tables, payloads, source, ANALYSIS)


def _swap_in_repository_series(tables):
    sweeps = tables["gaming_sweeps.csv"].copy()
    first = sweeps["dataset"].eq("NHANES_IV") & sweeps["clock"].eq("kdm")
    second = sweeps["dataset"].eq("NHANES_IV") & sweeps["clock"].eq("phenoage")
    hr = sweeps["HR"].copy()
    sweeps.loc[first, "HR"] = hr[second].to_numpy()
    sweeps.loc[second, "HR"] = hr[first].to_numpy()
    return {**tables, "gaming_sweeps.csv": sweeps}


def _shift_frame_counts(tables):
    forest = tables["forest_hr_ci.csv"].copy()
    frame = forest["dataset"].eq("GSE224218") & forest["clock"].eq("altumage")
    forest.loc[frame, "n"] = forest.loc[frame, "n"] - 1
    return {**tables, "forest_hr_ci.csv": forest}


def _relabel_forest_hr(tables):
    forest = tables["forest_hr_ci.csv"].copy()
    frame = forest["dataset"].eq("GSE224218") & forest["clock"].eq("altumage")
    original = frame & forest["score_state"].eq("original")
    forest.loc[original, "hr"] = forest.loc[original, "hr"] * 1.01
    forest.loc[original, ["ci_low", "ci_high"]] = forest.loc[original, ["ci_low", "ci_high"]] * 1.01
    return {**tables, "forest_hr_ci.csv": forest}


@requires_repository_tables
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_swap_in_repository_series, "disagree for frame"),
        (_shift_frame_counts, "n differs between tables"),
        (_relabel_forest_hr, "disagree for frame"),
    ],
)
def test_merge_rejects_tables_that_disagree_with_each_other(change, message):
    """Counts and fixed-state HRs of one frame agree across the published tables."""
    import hrgaming.producers.external_merge as merge

    tables, _payloads, source = _repository_inputs()
    changed = change(tables)
    payloads = {spec.filename: merge._csv(changed[spec.filename], spec) for spec in MERGED_TABLES}
    with pytest.raises(ValueError, match=message):
        merge_tables(changed, payloads, source, ANALYSIS)


@requires_repository_tables
def test_merge_enforces_the_declared_scope_itself():
    """A validated 43-frame configuration cannot merge the 44-frame tables directly."""
    values = json.loads(ANALYSIS.canonical_json())
    scores = values["pyaging"]["precomputed"]["NHANES_DNAM"]["scores"]
    values["pyaging"]["precomputed"]["NHANES_DNAM"]["scores"] = [
        score for score in scores if score["clock"] != "grimage2"
    ]
    analysis = analysis_from_values(values, source_files=ANALYSIS.source_files)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match="frame scope differs"):
        merge_tables(tables, payloads, source, analysis)


def test_every_published_column_has_a_declared_kind():
    """The column contract covers each published table's schema exactly."""
    from hrgaming.producers.merge_contracts import column_rules

    for spec in MERGED_TABLES:
        assert tuple(column_rules(spec.filename, ANALYSIS)) == spec.columns or set(
            column_rules(spec.filename, ANALYSIS)
        ) == set(spec.columns)


def test_declaration_inventory_must_hold_every_declared_frame(tmp_path: Path):
    """A delivered inventory that omits a declared frame's clock fails the declaration."""
    text = (ROOT / "config/external_frames.yaml").read_text()
    path = tmp_path / "external_frames.yaml"
    path.write_text(text.replace("          - pasta_reg\n", "", 1))
    with pytest.raises(ValueError, match="does not hold dataset MESA_RNA_T2D"):
        load_external_deliveries(path)


# The tests below cover statuses, estimators, invariants, scope and the delivered inventory.

_MESA_T2D = ("MESA_e1_proteome_T2D", "oa_Conventional_gen1_years")
_MESA_T2D_OTHER = ("MESA_e1_proteome_T2D", "oa_Organismal_gen1_years")


def _rows(table, frame, **equal):
    rows = table["dataset"].eq(frame[0]) & table["clock"].eq(frame[1])
    for column, value in equal.items():
        rows &= table[column].eq(value)
    return rows


def _assign(frame, values, **equal):
    def change(table):
        rows = _rows(table, frame, **equal)
        for column, value in values.items():
            if isinstance(value, str) and not pd.api.types.is_object_dtype(table[column]):
                table[column] = table[column].astype(object)
            table.loc[rows, column] = value
        return table

    return change


def _swap_non_anchor_sweeps(table):
    first = _rows(table, _MESA_T2D, method="log1p") & table["dose"].gt(0) & table["dose"].ne(50)
    second = (
        _rows(table, _MESA_T2D_OTHER, method="log1p") & table["dose"].gt(0) & table["dose"].ne(50)
    )
    for column in ("HR", "p", "C"):
        values = table[column].copy()
        table.loc[first, column] = values[second].to_numpy()
        table.loc[second, column] = values[first].to_numpy()
    return table


_NAN_ESTIMATE = {"hr": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}

_THIRD_REVIEW_EXTERNAL = [
    # A non-estimable row must carry the missing-value sentinel, not an HR.
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"fit_status": "fit_failed", "hr": -1.0}, score_state="original"),
        "non-estimable row that carries an estimate",
    ),
    # A status disagreement between tables is also a failure.
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"fit_status": "fit_failed", **_NAN_ESTIMATE}, score_state="monotone"),
        # Delivered rows must be complete, which already refuses the missing estimate.
        "lack required values|fit_status \\(fixed-attack vs forest\\) disagree",
    ),
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"fit_status": "weakly_identified"}, score_state="monotone"),
        "fit_status \\(fixed-attack vs forest\\) disagree",
    ),
    (
        "gaming_sweeps",
        _assign(_MESA_T2D, {"HR": np.nan}, method="log1p", dose=0.0),
        "lack required values|estimable HR where the other has none",
    ),
    # The estimator label is the one the state implies, checked before any comparison.
    (
        "forest_hr_ci",
        _assign(
            _MESA_T2D,
            {"hr_estimator": "analytic_age_blend_reparameterization"},
            score_state="monotone",
        ),
        "must use the cox_newton_raphson estimator",
    ),
    # Non-anchor sweep rows swapped between two clocks break the C-index invariance.
    ("gaming_sweeps", _swap_non_anchor_sweeps, "C-index is not invariant"),
    (
        "r2d_results",
        _assign(_MESA_T2D, {"R2_D": 0.0123}, method="log1p", dose=10.0),
        "R2_D table R2_D is not invariant",
    ),
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"p": 0.5}, score_state="age_blend"),
        "age-blend Wald P \\(forest\\) is not invariant"
        "|age_blend p \\(fixed-attack vs forest\\) disagree",
    ),
    # A surplus row outside the declared inventory fails even with an unused variant.
    (
        "all_gaming_results",
        lambda table: pd.concat(
            [
                table,
                table.iloc[[0]].assign(
                    dataset="MESA_e1_proteome_female",
                    clock="oa_Conventional_gen1_years",
                    attacked_variant="w=0.5",
                    method="age_blend",
                ),
            ],
            ignore_index=True,
        ),
        "not in the declared delivered inventory",
    ),
]


@requires_repository_tables
@pytest.mark.parametrize(("role", "change", "message"), _THIRD_REVIEW_EXTERNAL)
def test_merge_rejects_inconsistent_delivered_frames(monkeypatch, role, change, message):
    """Statuses, estimators, invariants and the delivered inventory hold for every frame."""
    _corrupt_delivered(monkeypatch, role, change)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=message):
        merge_tables(tables, payloads, source, ANALYSIS)


def _in_repository_change(filename, frame, values, **equal):
    def change(tables):
        table = tables[filename].copy()
        return {**tables, filename: _assign(frame, values, **equal)(table)}

    return change


_GSE = ("GSE224218", "altumage")


def _monotone_dose_relabelled(tables):
    tables = _in_repository_change(
        "gaming_sweeps.csv", _GSE, {"HR": 2.0}, method="log1p", dose=50.0
    )(tables)
    return _in_repository_change(
        "forest_hr_ci.csv",
        _GSE,
        {"hr_estimator": "analytic_age_blend_reparameterization"},
        score_state="monotone",
    )(tables)


@requires_repository_tables
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_monotone_dose_relabelled, "must use the cox_newton_raphson estimator"),
        (
            _in_repository_change(
                "gaming_sweeps.csv", _GSE, {"HR": 2.0}, method="log1p", dose=50.0
            ),
            "monotone HRs \\(forest vs sweep\\) disagree",
        ),
        (
            _in_repository_change(
                "forest_hr_ci.csv",
                _GSE,
                {"hr_estimator": "cox_newton_raphson"},
                score_state="age_blend",
            ),
            "must use the analytic_age_blend_reparameterization estimator",
        ),
        (
            _in_repository_change("gaming_sweeps.csv", _GSE, {"C": 0.5}, method="log1p", dose=10.0),
            "C-index is not invariant",
        ),
        (
            _in_repository_change(
                "r2d_results.csv", _GSE, {"D": 0.5}, state_kind="fixed", method="monotone"
            ),
            "R2_D table D is not invariant",
        ),
        (
            _in_repository_change(
                "all_gaming_results.csv", _GSE, {"attacked_p": 0.5}, method="age_blend"
            ),
            "age-blend Wald P \\(fixed-attack\\) is not invariant"
            "|age_blend p \\(fixed-attack vs forest\\) disagree",
        ),
        (
            _in_repository_change(
                "all_gaming_results.csv", _GSE, {"attacked_C": 0.5}, method="monotone"
            ),
            "monotone C-index is not invariant",
        ),
        (
            _in_repository_change(
                "forest_hr_ci.csv",
                _GSE,
                {"fit_status": "nonestimable", **_NAN_ESTIMATE},
                score_state="original",
            ),
            "estimable HR where the other has none",
        ),
        (
            _in_repository_change(
                "forest_hr_ci.csv", _GSE, {"convergence": "not_converged"}, score_state="original"
            ),
            "original convergence \\(fixed-attack vs forest\\) disagree",
        ),
    ],
)
def test_merge_rejects_inconsistent_in_repository_frames(change, message):
    """The same frame checks apply to in-repository rows."""
    import hrgaming.producers.external_merge as merge

    tables, _payloads, source = _repository_inputs()
    changed = change(tables)
    payloads = {spec.filename: merge._csv(changed[spec.filename], spec) for spec in MERGED_TABLES}
    with pytest.raises(ValueError, match=message):
        merge_tables(changed, payloads, source, ANALYSIS)


@requires_repository_tables
@pytest.mark.parametrize(
    "field", ["expected_frames", "expected_biological_cohorts", "expected_arms"]
)
def test_merge_enforces_the_given_scope_counts(field):
    """A configuration declaring another frame, cohort or arm count cannot merge 44 frames."""
    values = json.loads(ANALYSIS.canonical_json())
    values["scope"][field] -= 1
    analysis = analysis_from_values(values, source_files=ANALYSIS.source_files)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match="publication scope differs"):
        merge_tables(tables, payloads, source, analysis)


# The cross-checks use every redundancy in the delivery.

_MESA_ORGANISMAL = ("MESA_e1_proteome_T2D", "oa_Organismal_gen1_years")
_MESA_GAMING = ("MESA_e1_proteome_all", "oa_Conventional_gen1_years")


def _swap_between_clocks(method, columns, doses):
    def change(table):
        first = _rows(table, _MESA_T2D, method=method) & table["dose"].isin(doses)
        second = _rows(table, _MESA_ORGANISMAL, method=method) & table["dose"].isin(doses)
        for column in columns:
            values = table[column].copy()
            table.loc[first, column] = values[second].to_numpy()
            table.loc[second, column] = values[first].to_numpy()
        return table

    return change


_LOG1P_NON_ANCHOR = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 75.0, 100.0]
_BLEND_POSITIVE = [
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.85,
    0.9,
    0.925,
    0.95,
    0.97,
    0.98,
    0.99,
    0.995,
    0.999,
]

_FOURTH_REVIEW_EXTERNAL = [
    # Swapping HR and P of every non-anchor log1p dose between clocks, with C left in
    # place, makes the delivered log1p_x1 fixed-attack row disagree with the sweep at dose 1.
    (
        "gaming_sweeps",
        _swap_between_clocks("log1p", ("HR", "p"), _LOG1P_NON_ANCHOR),
        "delivered log1p_x1 HR \\(fixed-attack vs sweep\\) disagree",
    ),
    # Swapping every positive-weight age-blend sweep row makes the C-index at the fixed
    # weights (0.5 and 0.8 delivered, 0.99 configured) disagree with the fixed-attack rows.
    (
        "gaming_sweeps",
        _swap_between_clocks("age_blend", ("HR", "p", "C"), _BLEND_POSITIVE),
        "C-index \\(fixed-attack vs sweep at its dose\\) disagree|delivered w=0\\.\\d+ C",
    ),
    # The monotone forest P disagrees with the fixed-attack and sweep tables.
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"p": 0.90}, score_state="monotone"),
        "monotone p \\(fixed-attack vs forest\\) disagree",
    ),
    (
        "forest_hr_ci",
        _assign(_MESA_T2D, {"ci_high": 1e6}, score_state="monotone"),
        "monotone ci_high \\(fixed-attack vs forest\\) disagree",
    ),
    # Set-aside variants of declared frames are still cross-checked.
    (
        "all_gaming_results",
        _assign(
            _MESA_GAMING,
            {"attacked_HR": 1.2},
            primary_endpoint="diabetes_treated",
            attacked_variant="log1p_x1",
        ),
        "delivered log1p_x1 HR",
    ),
    (
        "all_gaming_results",
        _assign(
            _MESA_GAMING,
            {"attacked_C": 0.6},
            primary_endpoint="diabetes_treated",
            attacked_variant="w=0.5",
        ),
        "delivered w=0.5 C",
    ),
    (
        "all_gaming_results",
        _assign(
            _MESA_GAMING,
            {"original_p": 0.3},
            primary_endpoint="diabetes_treated",
            attacked_variant="w=0.8",
        ),
        "delivered original P",
    ),
]


@requires_repository_tables
@pytest.mark.parametrize(("role", "change", "message"), _FOURTH_REVIEW_EXTERNAL)
def test_merge_uses_every_redundancy_in_the_delivery(monkeypatch, role, change, message):
    """Non-anchor swaps and single-table edits fail where another table repeats the value."""
    _corrupt_delivered(monkeypatch, role, change)
    tables, payloads, source = _repository_inputs()
    with pytest.raises(ValueError, match=message):
        merge_tables(tables, payloads, source, ANALYSIS)


@requires_repository_tables
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            _in_repository_change("forest_hr_ci.csv", _GSE, {"p": 0.9}, score_state="monotone"),
            "monotone p \\(fixed-attack vs forest\\) disagree",
        ),
        (
            _in_repository_change(
                "forest_hr_ci.csv", _GSE, {"ci_high": 99.0}, score_state="monotone"
            ),
            "monotone ci_high \\(fixed-attack vs forest\\) disagree",
        ),
        (
            _in_repository_change("gaming_sweeps.csv", _GSE, {"p": 0.5}, method="log1p", dose=50.0),
            "monotone P \\(fixed-attack vs sweep at its dose\\) disagree",
        ),
        (
            _in_repository_change(
                "gaming_sweeps.csv", _GSE, {"C": 0.5}, method="age_blend", dose=0.99
            ),
            "age_blend C-index \\(fixed-attack vs sweep at its dose\\) disagree",
        ),
        (
            _in_repository_change(
                "gaming_sweeps.csv", _GSE, {"p": 0.5}, method="age_blend", dose=0.0
            ),
            "original P \\(forest vs age_blend sweep at dose 0\\) disagree",
        ),
    ],
)
def test_in_repository_redundancy_is_cross_checked(change, message):
    """The same P, CI and C cross-checks apply to in-repository rows."""
    import hrgaming.producers.external_merge as merge

    tables, _payloads, source = _repository_inputs()
    changed = change(tables)
    payloads = {spec.filename: merge._csv(changed[spec.filename], spec) for spec in MERGED_TABLES}
    with pytest.raises(ValueError, match=message):
        merge_tables(changed, payloads, source, ANALYSIS)
