"""Tests for NHANES_DNAM, NCHS's precomputed whole-blood DNAm clocks joined to DEMO and the LMF."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from hrgaming import nhanes_dnam
from hrgaming.configuration import load_analysis
from hrgaming.nhanes import load_input_map as load_nhanes_input_map
from hrgaming.paths import precomputed_scores

INPUT_MAP = nhanes_dnam.load_input_map()
SURVIVAL = load_nhanes_input_map().survival
COLUMNS = nhanes_dnam.clock_columns(load_analysis().pyaging)
CLOCK_COLUMNS = tuple(COLUMNS.values())

# SEQN: (weight, clock values, DEMO cycle, ELIGSTAT, MORTSTAT, PERMTH_EXM, PERMTH_INT).
_ROWS = {
    1: (5.0, (60.0, 55.0, 70.0, 1.1), 1999, 1, 0, 100, 101),
    2: (0.0, (np.nan,) * 4, 1999, 1, 0, 90, 91),
    3: (5.0, (61.0, 56.0, 71.0, 1.2), None, None, None, None, None),
    4: (5.0, (62.0, 57.0, 72.0, 1.0), 2001, 2, None, None, None),
    5: (5.0, (63.0, 58.0, 73.0, 1.3), 2001, 1, 1, None, 50),
    6: (5.0, (64.0, 59.0, 74.0, 1.4), 1999, 1, 0, 0, 0),
    7: (5.0, (65.0, 60.0, 75.0, 1.5), 2001, 1, 0, None, None),
    8: (5.0, (66.0, np.nan, 76.0, 1.6), 2001, 1, 0, 80, 81),
}
_AGES = {1: 55, 2: 70, 4: 80, 5: 85, 6: 52, 7: 64, 8: 77}


def _dnam() -> pd.DataFrame:
    frame = pd.DataFrame({"SEQN": np.array(list(_ROWS), dtype="int64")})
    frame[INPUT_MAP.weight] = [row[0] for row in _ROWS.values()]
    for index, column in enumerate(CLOCK_COLUMNS):
        frame[column] = [row[1][index] for row in _ROWS.values()]
    return frame


def _demographics() -> dict[int, pd.DataFrame]:
    tables = {}
    for wave in INPUT_MAP.wave_years:
        seqn = [seqn for seqn, row in _ROWS.items() if row[2] == wave]
        tables[wave] = pd.DataFrame(
            {
                INPUT_MAP.age_variable: [float(_AGES[seqn]) for seqn in seqn],
                INPUT_MAP.sex_variable: [1.0 + seqn % 2 for seqn in seqn],
            },
            index=pd.Index(seqn, name="SEQN"),
        )
    return tables


def _mortality(skip: frozenset[int] = frozenset()) -> pd.DataFrame:
    rows = [
        (row[2], seqn, *row[3:])
        for seqn, row in _ROWS.items()
        if row[2] is not None and seqn not in skip
    ]
    columns = [
        "wave_year",
        "SEQN",
        SURVIVAL.linkage_column,
        SURVIVAL.event_column,
        SURVIVAL.time_column,
        SURVIVAL.interview_time_column,
    ]
    frame = pd.DataFrame(rows, columns=pd.Index(columns))
    for column in columns[1:]:
        frame[column] = pd.array(frame[column].tolist(), dtype="Int64")
    return frame


def _candidates(**kwargs) -> pd.DataFrame:
    return nhanes_dnam.candidates(
        _dnam(),
        kwargs.get("demographics", _demographics()),
        kwargs.get("mortality", _mortality()),
        INPUT_MAP,
        SURVIVAL,
        COLUMNS,
    )


def test_clock_columns_come_from_the_precomputed_clock_contract():
    """The four NCHS columns, in the cohort's clock order, are owned by pyaging.yaml."""
    assert dict(COLUMNS) == {
        "horvath2013": "HorvathAge",
        "dnamphenoage": "PhenoAge",
        "grimage2": "GrimAge2Mort",
        "dunedinpoam": "DunedinPoAm",
    }
    assert INPUT_MAP.raw_files() == (
        "dnmepi.sas7bdat",
        "DEMO.xpt",
        "DEMO_B.xpt",
        "NHANES_1999_2000_MORT_2019_PUBLIC.dat",
        "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
    )


def test_each_participant_leaves_at_its_own_step_and_interview_time_is_kept():
    """Missing clocks, no DEMO record, ineligible linkage, and no or zero follow-up exclude."""
    frame = _candidates()
    table, origins = nhanes_dnam.build_cohort(frame, COLUMNS)
    assert table.columns.tolist() == [*nhanes_dnam.IDENTITY_COLUMNS, *COLUMNS]
    assert table["sampleID"].tolist() == ["1999_1", "2001_5"]
    assert table["time"].tolist() == [100, 50]
    assert table["event"].tolist() == [0, 1]
    assert table["age"].tolist() == [55, 85]
    assert table["female"].tolist() == [1, 1]
    assert table["horvath2013"].tolist() == [60.0, 63.0]
    assert origins["time_origin"].tolist() == ["examination", "interview"]
    remaining = {step: int(frame[step].sum()) for step in nhanes_dnam.ATTRITION_STEPS}
    assert remaining == {
        "source_rows": 8,
        "clocks_present": 6,
        "demographics_linked": 5,
        "mortality_linked": 4,
        "follow_up_present": 3,
        "positive_follow_up": 2,
        "follow_up_from_interview": 1,
    }


def test_attrition_counts_every_step_and_band_including_unlinked_participants():
    """The ledger has every step and band; a SEQN in no DEMO file has the unlinked band."""
    attrition = nhanes_dnam.attrition_by_age_band(_candidates(), INPUT_MAP)
    bands = nhanes_dnam.age_band_labels(INPUT_MAP.attrition_age_bands)
    assert len(attrition) == len(nhanes_dnam.ATTRITION_STEPS) * len(bands)
    by_step = attrition.groupby("step", sort=False)[["n", "events"]].sum()
    assert by_step.loc["clocks_present", "n"] == 6
    assert by_step.loc["positive_follow_up"].tolist() == [2, 1]
    unlinked = attrition.set_index(["step", "age_band"]).loc[
        ("clocks_present", nhanes_dnam.UNLINKED_AGE_BAND), "n"
    ]
    assert unlinked == 1


def test_missingness_ledger_ties_missing_clocks_to_the_zero_weight():
    """Missing scores are reported per step, with how many carry subsample weight 0."""
    missingness = nhanes_dnam.missingness_by_step(_candidates(), INPUT_MAP, SURVIVAL, COLUMNS)
    indexed = missingness.set_index(["step", "variable"]).loc[
        :, ["n_rows", "n_missing", "n_missing_zero_weight"]
    ]
    assert indexed.loc[("source_rows", "HorvathAge")].tolist() == [8, 1, 1]
    assert indexed.loc[("source_rows", "PhenoAge")].tolist() == [8, 2, 1]
    assert indexed.loc[("clocks_present", "PhenoAge")].tolist() == [6, 0, 0]
    assert indexed.loc[("clocks_present", INPUT_MAP.age_variable)].tolist() == [6, 1, 0]
    assert indexed.loc[("mortality_linked", SURVIVAL.time_column)].tolist() == [4, 2, 0]
    assert "follow_up_from_interview" not in set(missingness["step"])


def test_a_seqn_in_two_demo_files_fails():
    """A participant's cycle is the one DEMO file holding its SEQN."""
    demographics = _demographics()
    demographics[2001] = pd.concat([demographics[2001], demographics[1999].loc[[1]]])
    with pytest.raises(ValueError, match="more than one DEMO file"):
        _candidates(demographics=demographics)


def test_a_linked_participant_without_an_lmf_record_fails():
    """A participant who reaches the mortality step must have a Linked Mortality File record."""
    with pytest.raises(ValueError, match="no record in the Linked Mortality Files"):
        _candidates(mortality=_mortality(skip=frozenset({5})))


def test_an_undeclared_sex_code_fails():
    """DEMO sex is 1 (male) or 2 (female)."""
    demographics = _demographics()
    demographics[1999].loc[1, INPUT_MAP.sex_variable] = 3.0
    with pytest.raises(ValueError, match="sex"):
        _candidates(demographics=demographics)


def test_input_map_requires_the_same_cycles_for_demo_and_mortality(tmp_path):
    """The DEMO and mortality files name the same cycles."""
    document = yaml.safe_load(nhanes_dnam.INPUT_MAP_PATH.read_text(encoding="utf-8"))
    document["mortality_files"] = {1999: "NHANES_1999_2000_MORT_2019_PUBLIC.dat"}
    path = tmp_path / "map.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="same cycles"):
        nhanes_dnam.load_input_map(path)


@pytest.mark.skipif(
    not precomputed_scores("NHANES_DNAM").is_file(),
    reason="requires the gitignored data/processed/NHANES_DNAM table",
)
def test_processed_table_holds_the_documented_cohort():
    """2,532 participants with four clocks, 1,361 deaths, ages 50-85, none interview-timed."""
    path = precomputed_scores("NHANES_DNAM")
    table = pd.read_csv(path)
    origins = pd.read_csv(path.with_name("NHANES_DNAM_time_origin.csv"))
    assert table.columns.tolist() == [*nhanes_dnam.IDENTITY_COLUMNS, *COLUMNS]
    assert len(table) == 2532
    assert int(table["event"].sum()) == 1361
    assert (int(table["age"].min()), int(table["age"].max())) == (50, 85)
    assert table.loc[:, list(COLUMNS)].notna().all().all()
    assert origins["sampleID"].tolist() == table["sampleID"].tolist()
    assert set(origins["time_origin"]) == {"examination"}


def test_an_undeclared_eligibility_code_fails():
    """ELIGSTAT 9 is not an NCHS code, so it fails instead of silently excluding someone."""
    mortality = _mortality()
    mortality.loc[mortality["SEQN"].eq(1), SURVIVAL.linkage_column] = 9
    with pytest.raises(ValueError, match="declared codes"):
        _candidates(mortality=mortality)


def test_a_missing_eligibility_code_fails():
    """An LMF record without ELIGSTAT is not silently unlinked."""
    mortality = _mortality()
    mortality.loc[mortality["SEQN"].eq(1), SURVIVAL.linkage_column] = pd.NA
    with pytest.raises(ValueError, match="declared codes"):
        _candidates(mortality=mortality)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_an_infinite_clock_score_fails(value):
    """An infinite score is neither present nor missing; it stops the build."""
    import hrgaming.nhanes_dnam as module

    dnam = _dnam()
    dnam.loc[0, CLOCK_COLUMNS[0]] = value
    with pytest.raises(ValueError, match="infinite"):
        module.candidates(dnam, _demographics(), _mortality(), INPUT_MAP, SURVIVAL, COLUMNS)


def test_dataset_schema_requires_all_four_clock_scores():
    """The processed schema reports a row without a clock score as a nullability violation."""
    from hrgaming.data_contracts import load_dataset_schema, validate_frame

    schema = load_dataset_schema(nhanes_dnam.ROOT / "config/schemas/NHANES_DNAM.schema.yaml")
    table, _ = nhanes_dnam.build_cohort(_candidates(), COLUMNS)

    def nullability(frame):
        return {
            violation.fields
            for violation in validate_frame(frame, schema).violations
            if violation.code == "nullability"
        }

    assert nullability(table) == set()
    for clock in COLUMNS:
        missing = table.copy()
        missing.loc[missing.index[0], clock] = np.nan
        assert nullability(missing) == {(clock,)}


def test_input_map_rejects_duplicate_keys(tmp_path):
    """A repeated key in the source map fails instead of keeping the last value."""
    text = nhanes_dnam.INPUT_MAP_PATH.read_text(encoding="utf-8")
    path = tmp_path / "map.yaml"
    path.write_text(text + "schema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        nhanes_dnam.load_input_map(path)


def _destinations(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return {
        "table": tmp_path / "NHANES_DNAM.csv",
        "time_origin": tmp_path / "NHANES_DNAM_time_origin.csv",
        "attrition": tmp_path / "attrition.csv",
        "missingness": tmp_path / "missingness.csv",
    }


def test_writer_requires_the_four_declared_scores(tmp_path):
    """A configuration without a clock cannot publish a three-score cohort."""
    frame = _candidates()
    table, origins = nhanes_dnam.build_cohort(frame, COLUMNS)
    ledgers = (
        nhanes_dnam.attrition_by_age_band(frame, INPUT_MAP),
        nhanes_dnam.missingness_by_step(frame, INPUT_MAP, SURVIVAL, COLUMNS),
    )
    nhanes_dnam.write_cohort(table, origins, *ledgers, _destinations(tmp_path / "ok"))
    for clock in COLUMNS:
        reduced = {name: column for name, column in COLUMNS.items() if name != clock}
        partial, partial_origins = nhanes_dnam.build_cohort(frame, reduced)
        with pytest.raises(ValueError, match="registry schema's columns"):
            nhanes_dnam.write_cohort(
                partial, partial_origins, *ledgers, _destinations(tmp_path / clock)
            )


def test_writer_requires_every_score_on_every_row(tmp_path):
    """A row without a score cannot be published."""
    frame = _candidates()
    table, origins = nhanes_dnam.build_cohort(frame, COLUMNS)
    table.loc[table.index[0], "grimage2"] = np.nan
    ledgers = (
        nhanes_dnam.attrition_by_age_band(frame, INPUT_MAP),
        nhanes_dnam.missingness_by_step(frame, INPUT_MAP, SURVIVAL, COLUMNS),
    )
    with pytest.raises(ValueError, match="all of its declared clock scores"):
        nhanes_dnam.write_cohort(table, origins, *ledgers, _destinations(tmp_path))


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("grimage2", lambda size: np.ones(size, dtype=bool)),
        ("grimage2", lambda size: np.full(size, 1 + 2j)),
        ("grimage2", lambda size: np.arange(size, dtype="int64")),
        ("grimage2", lambda size: pd.arrays.SparseArray(np.full(size, 1 + 2j))),
        ("grimage2", lambda size: pd.arrays.SparseArray(np.full(size, 60.0))),
        ("grimage2", lambda size: pd.array(np.full(size, 60.0), dtype="Float64")),
        ("age", lambda size: pd.array(np.full(size, 60), dtype="Int64")),
        ("age", lambda size: np.full(size, 60.5)),
        ("event", lambda size: np.zeros(size, dtype=bool)),
        ("sampleID", lambda size: np.arange(size)),
    ],
)
def test_writer_requires_the_schema_dtypes_exactly(tmp_path, column, values):
    """Scores are real floats, counts and codes are integers, identifiers are text."""
    frame = _candidates()
    table, origins = nhanes_dnam.build_cohort(frame, COLUMNS)
    table[column] = values(len(table))
    if column == "sampleID":
        origins["sampleID"] = table["sampleID"]
    ledgers = (
        nhanes_dnam.attrition_by_age_band(frame, INPUT_MAP),
        nhanes_dnam.missingness_by_step(frame, INPUT_MAP, SURVIVAL, COLUMNS),
    )
    with pytest.raises(ValueError, match=f"{column} must have the schema's"):
        nhanes_dnam.write_cohort(table, origins, *ledgers, _destinations(tmp_path))
