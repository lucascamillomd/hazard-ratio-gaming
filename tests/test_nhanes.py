"""NHANES III and IV clock-input builders on synthetic BioAge tables, XPT, and LMF files.

Synthetic XPT files are written with a minimal SAS transport (v5) writer so the
builder reads them through the same ``pandas.read_sas`` path as the CDC files.
Synthetic NCHS Linked Mortality Files are fixed-width text written at the
positions NCHS publishes in its 2019 SAS and R read-in programs.
"""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from _data_scoring_support import log_arguments, record_acquisition

from hrgaming import nhanes
from hrgaming.configuration import load_analysis

ROOT = Path(__file__).parents[1]
PYAGING = load_analysis().pyaging


# Minimal SAS XPORT v5 writer.


def _ibm_double(value: float) -> bytes:
    """Encode one float as an IBM System/360 double (big-endian), NaN as SAS '.'."""
    if math.isnan(value):
        return b"." + b"\x00" * 7
    if value == 0:
        return b"\x00" * 8
    sign = 0x80 if value < 0 else 0
    fraction, exponent = abs(value), 64
    while fraction >= 1:
        fraction /= 16
        exponent += 1
    while fraction < 1 / 16:
        fraction *= 16
        exponent -= 1
    mantissa = round(fraction * (1 << 56))
    if mantissa >= 1 << 56:
        mantissa >>= 4
        exponent += 1
    return bytes([sign | exponent]) + mantissa.to_bytes(7, "big")


def _record(text: str) -> bytes:
    payload = text.encode("ascii")
    assert len(payload) == 80, len(payload)
    return payload


def _pad(payload: bytes) -> bytes:
    return payload + b" " * (-len(payload) % 80)


def _write_xpt(path: Path, frame: pd.DataFrame) -> None:
    """Write an all-numeric frame as a one-member SAS transport file."""
    stamp = "01JAN26:00:00:00"
    name = path.stem.upper()[:8]
    header = b"".join(
        [
            _record("HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!" + "0" * 30 + "  "),
            _record("SAS     SAS     SASLIB  9.4     X64_7PRO" + " " * 24 + stamp),
            _record(stamp + " " * 64),
            _record(
                "HEADER RECORD*******MEMBER  HEADER RECORD!!!!!!!"
                + "0" * 17
                + "160000000014"
                + "0  "
            ),
            _record("HEADER RECORD*******DSCRPTR HEADER RECORD!!!!!!!" + "0" * 30 + "  "),
            _record("SAS     " + name.ljust(8) + "SASDATA 9.4     X64_7PRO" + " " * 24 + stamp),
            _record(stamp + " " * 16 + " " * 40 + "DATA    "),
            _record(
                "HEADER RECORD*******NAMESTR HEADER RECORD!!!!!!!000000"
                + f"{frame.shape[1]:04d}"
                + "0" * 20
                + "  "
            ),
        ]
    )
    namestr = b"".join(
        struct.pack(
            ">hhhh8s40s8shhh2s8shhl52s",
            1,
            0,
            8,
            index + 1,
            column.encode("ascii").ljust(8),
            b" " * 40,
            b" " * 8,
            0,
            0,
            0,
            b"\x00\x00",
            b" " * 8,
            0,
            0,
            8 * index,
            b"\x00" * 52,
        )
        for index, column in enumerate(frame.columns)
    )
    observations = b"".join(
        _ibm_double(float(value)) for row in frame.itertuples(index=False) for value in row
    )
    path.write_bytes(
        header
        + _pad(namestr)
        + _record("HEADER RECORD*******OBS     HEADER RECORD!!!!!!!" + "0" * 30 + "  ")
        + _pad(observations)
    )


def test_xpt_writer_round_trips_through_the_builder_reader(tmp_path):
    """The helper writes what pandas reads, and the reader restores exact zeros."""
    frame = pd.DataFrame(
        {"SEQN": [1.0, 2.0, 3.0], "X": [0.0, 12.5, np.nan], "Y": [-3.25, 7.0, 99.0]}
    )
    _write_xpt(tmp_path / "T.xpt", frame)
    pd.testing.assert_frame_equal(
        nhanes.read_xpt(tmp_path / "T.xpt"), frame.astype({"SEQN": "int64"})
    )


# Synthetic cohort.

SYNTHETIC_ROWS = [
    # SEQN, year, age, gender, eligstat, status, time, RIDSTATR, HUQ050, BPXDAR
    (1, 1999, 45, 1, 1, 0, 120, 2, 3, 70),
    (2, 1999, 70, 2, 1, 1, 60, 2, 0, 64),
    (3, 1999, 30, 1, 1, 0, 100, 1, 2, np.nan),  # interviewed, not examined
    (4, 1999, 19, 2, 1, 0, 110, 2, 1, 66),  # under 20
    (5, 2001, 50, 1, 3, np.nan, np.nan, 2, 2, np.nan),  # not linked
    (6, 2001, 60, 2, 1, 0, 0, 2, 3, np.nan),  # no follow-up
    (7, 2001, 85, 2, 1, 1, 14, 2, 4, np.nan),
    (8, 2001, 40, 1, 1, 0, 101, 2, 99, np.nan),
    (9, 2011, 55, 1, 1, 0, 40, 2, 1, np.nan),  # outside the 1999-2010 waves
]


# Underlying-cause groups of the synthetic deaths: 4 (accidents) and 10 (all other
# causes), which BioAge recoded to survivors and all-cause mortality keeps.
SYNTHETIC_UCOD = {2: 4, 7: 10}

# NHANES positions (1-based, inclusive) in NCHS's 2019 SAS_ReadInProgramAllSurveys.sas
# and R_ReadInProgramAllSurveys.R, typed here independently of the tracked map.
PUBLISHED_LMF_LAYOUT = {
    "SEQN": (1, 6),
    "ELIGSTAT": (15, 15),
    "MORTSTAT": (16, 16),
    "UCOD_LEADING": (17, 19),
    "DIABETES": (20, 20),
    "HYPERTEN": (21, 21),
    "PERMTH_INT": (43, 45),
    "PERMTH_EXM": (46, 48),
}


_FROM_EXAM = object()


def _lmf_line(
    seqn: int, eligstat: int, mortstat=None, ucod=None, permth_exm=None, permth_int=_FROM_EXAM
) -> str:
    """Return one right-trimmed LMF record as NCHS writes it, with '.' for a missing value.

    PERMTH_INT defaults to one month more than PERMTH_EXM for a linked record.
    """
    line = [" "] * 48

    def put(name: str, text: str) -> None:
        start, end = PUBLISHED_LMF_LAYOUT[name]
        assert len(text) <= end - start + 1
        line[start - 1 : start - 1 + len(text)] = text

    def number(value, width: int) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "."
        return f"{int(value)}".rjust(width)

    put("SEQN", f"{seqn:05d}")
    put("ELIGSTAT", str(eligstat))
    put("MORTSTAT", number(mortstat, 1))
    if ucod is not None:
        put("UCOD_LEADING", f"{ucod:03d}")
    dead = mortstat == 1
    put("DIABETES", "0" if dead else ".")
    put("HYPERTEN", "1" if dead else ".")
    if permth_int is _FROM_EXAM:
        linked = eligstat == 1
        permth_int = permth_exm + 1 if linked and permth_exm is not None else None
    put("PERMTH_INT", number(permth_int, 3))
    put("PERMTH_EXM", number(permth_exm, 3))
    return "".join(line).rstrip()


def _write_lmf(path: Path, lines: list[str]) -> None:
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))


def _lmf_lines(rows, overrides: dict[int, dict] | None = None) -> list[str]:
    """Return LMF records for synthetic ``rows``; an override ``drop`` leaves a respondent out."""
    overrides = overrides or {}
    lines = []
    for seqn, _, _, _, eligstat, status, time, *_ in rows:
        fields = {
            "eligstat": eligstat,
            "mortstat": None if np.isnan(status) else int(status),
            "ucod": SYNTHETIC_UCOD.get(seqn),
            "permth_exm": None if np.isnan(time) else int(time),
            **overrides.get(seqn, {}),
        }
        if fields.pop("drop", False):
            continue
        lines.append(_lmf_line(seqn, **fields))
    return lines


def _synthetic_lmf_lines(year: int, overrides: dict[int, dict] | None = None) -> list[str]:
    """Return LMF records for the synthetic respondents of ``year`` plus one LMF-only child."""
    lines = _lmf_lines([row for row in SYNTHETIC_ROWS if row[1] == year], overrides)
    # A child that the BioAge table never lists, with eligstat 2 and no follow-up.
    lines.append(_lmf_line(90 + year % 100, 2))
    return lines


def _write_synthetic_lmf(directory: Path, overrides: dict[int, dict] | None = None) -> None:
    for year in (1999, 2001):
        _write_lmf(directory / f"LMF_{year}.dat", _synthetic_lmf_lines(year, overrides))


def _synthetic_bioage() -> pd.DataFrame:
    """Return BioAge rows without any mortality column, so survival comes from the LMF."""
    rows = pd.DataFrame(
        [row[:4] for row in SYNTHETIC_ROWS],
        columns=pd.Index(["seqn", "year", "age", "gender"]),
    ).astype(float)
    frame = pd.DataFrame(
        {
            "sampleID": [
                f"{int(year)}_{int(seqn)}" for seqn, year in zip(rows.seqn, rows.year, strict=True)
            ],
            **{column: rows[column] for column in rows.columns if column != "seqn"},
        }
    )
    # BioAge writes SEQN 100000 as "1e+05"; out-of-wave identifiers are never read.
    frame.loc[frame.year.eq(2011), "sampleID"] = "2011_1e+05"
    count = len(frame)
    frame["albumin_gL"] = np.linspace(38.0, 46.0, count)
    frame["crp"] = np.linspace(0.1, 0.9, count)
    frame["totchol"] = 200.0
    frame["bun"] = 14.0
    frame["fev"] = [3000.0] * 4 + [np.nan] * (count - 4)
    frame["lncrp"] = np.log1p(frame["crp"])
    # BioAge sets ``pregnant`` for every NHANES III examination-file row.
    frame["pregnant"] = 0.0
    return frame


def _write_synthetic_xpt(directory: Path) -> None:
    rows = pd.DataFrame(
        SYNTHETIC_ROWS,
        columns=pd.Index(
            [
                "SEQN",
                "year",
                "RIDAGEYR",
                "RIAGENDR",
                "eligstat",
                "status",
                "time",
                "RIDSTATR",
                "HUQ050",
                "BPXDAR",
            ]
        ),
    ).astype(float)
    in_scope = rows[rows.year < 2011]
    _write_xpt(directory / "DEMO.xpt", in_scope[["SEQN", "RIDSTATR", "RIDAGEYR", "RIAGENDR"]])
    exam = in_scope[["SEQN", "HUQ050", "BPXDAR"]].copy()
    readings = {
        5: (80.0, 70.0, 72.0, np.nan),
        6: (np.nan, np.nan, np.nan, np.nan),
        7: (60.0, 0.0, 50.0, 54.0),
        8: (90.0, 0.0, 0.0, np.nan),
    }
    for index, column in enumerate(["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]):
        exam[column] = [readings.get(int(seqn), (np.nan,) * 4)[index] for seqn in exam.SEQN]
    _write_xpt(directory / "Q.xpt", exam)


def _source(file: str, variable: str, **extra) -> dict:
    return {"file": file, "variable": variable, "factor": 1.0, **extra}


def _test_map(absent: list[str] | None = None) -> dict:
    return {
        "schema_version": 1,
        "pyaging_revision": PYAGING.revision,
        "bioage": {"repository": "https://github.com/dayoonkwon/BioAge", "commit": "0" * 40},
        "survival": {
            "release": "NCHS public-use Linked Mortality Files, 2019 release",
            "layout_source": "NCHS SAS_ReadInProgramAllSurveys.sas, NHANES version",
            "layout": {name: list(span) for name, span in PUBLISHED_LMF_LAYOUT.items()},
            "files": {
                "NHANES_III": {1991: "LMF_III.dat"},
                "NHANES_IV": {1999: "LMF_1999.dat", 2001: "LMF_2001.dat"},
            },
            "time": {"column": "PERMTH_EXM", "unit": "months", "description": "follow-up"},
            "interview_time": {"column": "PERMTH_INT", "description": "fallback follow-up"},
            "event": {"column": "MORTSTAT", "description": "all-cause death"},
            "linkage": {"column": "ELIGSTAT", "linked_code": 1},
        },
        "cohorts": {
            "NHANES_III": {
                "bioage_table": "NHANES3",
                "bioage_file": "NHANES3.rda",
                "wave_years": [1991],
                "examination": {"record_column": "pregnant"},
                "absent": [],
            },
            "NHANES_IV": {
                "bioage_table": "NHANES4",
                "bioage_file": "NHANES4.rda",
                "wave_years": [1999, 2001],
                "examination": {
                    "variable": "RIDSTATR",
                    "examined_code": 2,
                    "age_variable": "RIDAGEYR",
                    "sex_variable": "RIAGENDR",
                    "files": {1999: "DEMO", 2001: "DEMO"},
                },
                "absent": ["cotinine"] if absent is None else absent,
            },
        },
        "minimum_age": 20,
        "attrition_age_bands": [20, 40, 60, 80],
        "clock_features": {
            "phenoage": ["albumin", "c_reactive_protein", "age"],
            "kdmage": [
                "total_cholesterol",
                "blood_urea_nitrogen",
                "forced_expiratory_volume",
                "age",
                "female",
            ],
            "homeostaticdysregulation": ["albumin", "female"],
            "linage2": [
                "diastolic_blood_pressure",
                "healthcare_visits_past_year",
                "cotinine",
                "age",
                "female",
            ],
        },
        "features": {
            "albumin": {"unit": "g/L", "bioage": {"column": "albumin_gL", "factor": 1.0}},
            "c_reactive_protein": {"unit": "mg/dL", "bioage": {"column": "crp", "factor": 1.0}},
            "age": {"unit": "years", "bioage": {"column": "age", "factor": 1.0}},
            "female": {
                "unit": "indicator (1 = female, 0 = male)",
                "bioage": {"column": "gender", "factor": 1.0, "recode": "bioage_gender"},
            },
            "total_cholesterol": {
                "unit": "mmol/L",
                "bioage": {"column": "totchol", "factor": 0.02586},
            },
            "blood_urea_nitrogen": {"unit": "mmol/L", "bioage": {"column": "bun", "factor": 0.357}},
            "forced_expiratory_volume": {"unit": "L", "bioage": {"column": "fev", "factor": 0.001}},
            "diastolic_blood_pressure": {
                "unit": "mmHg",
                "cycles": {
                    1999: _source("Q", "BPXDAR"),
                    2001: {
                        "file": "Q",
                        "derive": "cdc_blood_pressure_average",
                        "variables": ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
                        "factor": 1.0,
                    },
                },
            },
            "healthcare_visits_past_year": {
                "unit": "visit code",
                "cycles": {
                    1999: _source("Q", "HUQ050"),
                    2001: _source("Q", "HUQ050"),
                },
            },
            "cotinine": {"unit": "ng/mL", "cycles": {1999: None, 2001: None}},
        },
    }


def _map(tmp_path: Path, document: dict | None = None) -> nhanes.InputMap:
    path = tmp_path / "map.yaml"
    path.write_text(yaml.safe_dump(document or _test_map(), sort_keys=False), encoding="utf-8")
    return nhanes.load_input_map(path)


def _raw_dir(tmp_path: Path, overrides: dict[int, dict] | None = None) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    _write_synthetic_xpt(raw)
    _write_synthetic_lmf(raw, overrides)
    return raw


def _build_iv(tmp_path: Path, bioage: pd.DataFrame, raw: Path) -> pd.DataFrame:
    input_map = _map(tmp_path)
    mortality = nhanes.read_mortality("NHANES_IV", raw, input_map)
    return nhanes.build_cohort(
        "NHANES_IV", bioage, raw, mortality=mortality, pyaging=PYAGING, input_map=input_map
    )


def _flow_iv(tmp_path: Path, raw: Path) -> pd.DataFrame:
    input_map = _map(tmp_path)
    mortality = nhanes.read_mortality("NHANES_IV", raw, input_map)
    return nhanes.attrition_by_age_band(
        "NHANES_IV", _synthetic_bioage(), raw, mortality=mortality, input_map=input_map
    )


@pytest.fixture
def cohort(tmp_path):
    """Build the synthetic NHANES IV cohort, indexed by sampleID."""
    raw = _raw_dir(tmp_path)
    return _build_iv(tmp_path, _synthetic_bioage(), raw).set_index("sampleID")


def test_eligible_respondents_are_adult_examined_linked_and_followed(cohort):
    """Under-20, unexamined, unlinked, zero-follow-up, and out-of-wave rows drop.

    sampleID is ``{wave_year}_{SEQN}``, and every death is an event whatever its
    underlying cause: SEQN 2 died of accidents (UCOD_LEADING 4), SEQN 7 of all other
    causes (10).
    """
    assert SYNTHETIC_UCOD == {2: 4, 7: 10}
    assert list(cohort.index) == ["1999_1", "1999_2", "2001_7", "2001_8"]
    assert cohort["event"].tolist() == [0, 1, 1, 0]
    assert cohort["time"].tolist() == [120, 60, 14, 101]
    assert cohort["wave_year"].tolist() == [1999, 1999, 2001, 2001]
    assert cohort["female"].tolist() == [0.0, 1.0, 1.0, 0.0]
    for column, dtype in {"wave_year": "int64", "time": "int64", "event": "int64"}.items():
        assert cohort[column].dtype == dtype


def test_non_examined_respondent_never_enters_even_with_follow_up(tmp_path, cohort):
    """RIDSTATR=1 (interview only) excludes a respondent who has linked follow-up."""
    assert "1999_3" not in cohort.index
    flow = _flow_iv(tmp_path, tmp_path / "raw")
    totals = flow.groupby("step", sort=False)["n"].sum()
    assert totals.to_dict() == {
        "source_waves": 8,
        "minimum_age": 7,
        "examined": 6,
        "mortality_linked": 5,
        "examination_follow_up": 5,
        "positive_follow_up": 4,
        "follow_up_from_interview": 0,
    }
    examined = flow[flow.step == "examined"].set_index("age_band")["n"]
    assert examined["20-39"] == 0
    assert set(flow["age_band"]) == {"<20", "20-39", "40-59", "60-79", "80+"}
    assert flow.groupby("step").size().eq(5).all()


def test_unit_conversions_follow_the_pyaging_registry(cohort):
    """Cholesterol and BUN become mmol/L, FEV becomes litres, CRP stays raw mg/dL."""
    bioage = _synthetic_bioage().set_index("sampleID").loc[cohort.index]
    np.testing.assert_allclose(cohort["total_cholesterol"], 200.0 * 0.02586)
    np.testing.assert_allclose(cohort["blood_urea_nitrogen"], 14.0 * 0.357)
    np.testing.assert_allclose(cohort["forced_expiratory_volume"].iloc[:2], [3.0, 3.0])
    assert cohort["forced_expiratory_volume"].iloc[2:].isna().all()
    np.testing.assert_allclose(cohort["c_reactive_protein"], bioage["crp"])
    np.testing.assert_allclose(cohort["albumin"], bioage["albumin_gL"])
    assert cohort["age"].tolist() == [45.0, 70.0, 85.0, 40.0]


def test_huq050_is_used_as_is_including_refusal_codes(cohort):
    """HUQ050 passes through unchanged; pyaging scores 77/99 itself."""
    assert cohort["healthcare_visits_past_year"].tolist() == [3.0, 0.0, 4.0, 99.0]


def test_diastolic_average_follows_the_cdc_rule(cohort):
    """Published BPXDAR is used as is; later cycles drop the first reading and zeros."""
    assert cohort["diastolic_blood_pressure"].tolist() == [70.0, 64.0, 52.0, 0.0]


def test_absent_feature_is_reported_and_omitted(tmp_path, cohort):
    """A feature listed absent has no column and is reported; others are present."""
    assert "cotinine" not in cohort.columns
    present, absent = nhanes.cohort_features("NHANES_IV", PYAGING, _map(tmp_path))
    assert absent == ("cotinine",)
    clinical = [name for name in present if name not in {"age", "female"}]
    assert list(cohort.columns) == [
        "wave_year",
        "age",
        "female",
        "time",
        "event",
        "time_origin",
        *clinical,
    ]
    assert set(present) == {
        "age",
        "female",
        "albumin",
        "c_reactive_protein",
        "total_cholesterol",
        "blood_urea_nitrogen",
        "forced_expiratory_volume",
        "diastolic_blood_pressure",
        "healthcare_visits_past_year",
    }


@pytest.mark.parametrize(
    ("absent", "match"),
    [
        pytest.param([], "cotinine", id="unsourced_feature_not_listed_absent"),
        pytest.param(["cotinine", "albumin"], "albumin", id="sourced_feature_listed_absent"),
    ],
)
def test_map_absent_list_must_name_exactly_the_unsourced_features(tmp_path, absent, match):
    """An unsourced feature must be listed absent; a sourced one must not (it would drop data)."""
    with pytest.raises(ValueError, match=match):
        _map(tmp_path, _test_map(absent=absent))


def _absent_phenoage_input(document: dict) -> None:
    document["cohorts"]["NHANES_IV"]["absent"] = ["cotinine", "albumin"]
    document["features"]["albumin"] = {"unit": "g/L", "cycles": {1999: None, 2001: None}}


def _other_pyaging_revision(document: dict) -> None:
    document["pyaging_revision"] = "v0.5.6"


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        pytest.param(_absent_phenoage_input, "phenoage", id="phenoage_input_absent"),
        pytest.param(_other_pyaging_revision, r"v0\.5\.6", id="other_pyaging_revision"),
    ],
)
def test_cohort_features_refuse_a_map_the_pyaging_contract_cannot_use(tmp_path, edit, match):
    """PhenoAge has no reference values, and feature lists are pinned to one pyaging release."""
    document = _test_map()
    edit(document)
    input_map = _map(tmp_path, document)
    with pytest.raises(ValueError, match=match):
        nhanes.cohort_features("NHANES_IV", PYAGING, input_map)


def test_duplicate_seqn_in_an_xpt_file_fails(tmp_path):
    """A transport file that repeats a respondent stops the build."""
    _write_xpt(tmp_path / "D.xpt", pd.DataFrame({"SEQN": [1.0, 1.0], "X": [2.0, 3.0]}))
    with pytest.raises(ValueError, match="duplicate SEQN"):
        nhanes.read_xpt(tmp_path / "D.xpt")


def test_duplicate_sample_id_in_bioage_fails(tmp_path):
    """A BioAge table that repeats a respondent stops the build."""
    raw = _raw_dir(tmp_path)
    bioage = _synthetic_bioage()
    bioage = pd.concat([bioage, bioage.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        _build_iv(tmp_path, bioage, raw)


def test_age_disagreeing_with_demographics_fails(tmp_path):
    """BioAge age must equal the CDC screening age for every in-scope respondent."""
    raw = _raw_dir(tmp_path)
    bioage = _synthetic_bioage()
    bioage.loc[0, "age"] = 46.0
    with pytest.raises(ValueError, match="RIDAGEYR"):
        _build_iv(tmp_path, bioage, raw)


def _nhanes_iii(
    tmp_path: Path, overrides: dict[int, dict] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, nhanes.InputMap]:
    """Return the synthetic respondents as one NHANES III wave, with their LMF records."""
    bioage = _synthetic_bioage()
    bioage["year"] = 1991.0
    bioage["sampleID"] = [f"1991_{index + 1}" for index in range(len(bioage))]
    bioage.loc[0, "pregnant"] = np.nan  # no examination record
    # Linked, with neither examination nor interview follow-up.
    overrides = {2: {"permth_exm": None, "permth_int": None}, **(overrides or {})}
    raw = tmp_path / "raw_iii"
    raw.mkdir()
    _write_lmf(raw / "LMF_III.dat", _lmf_lines(SYNTHETIC_ROWS, overrides))
    input_map = _map(tmp_path)
    return bioage, nhanes.read_mortality("NHANES_III", raw, input_map), input_map


def test_nhanes_iii_separates_examination_linkage_and_follow_up(tmp_path):
    """NHANES III needs no XPT; each exclusion is counted under its own step."""
    bioage, mortality, input_map = _nhanes_iii(tmp_path)
    frame = nhanes.build_cohort(
        "NHANES_III", bioage, None, mortality=mortality, pyaging=PYAGING, input_map=input_map
    )
    assert frame["sampleID"].tolist() == ["1991_3", "1991_7", "1991_8", "1991_9"]
    assert set(frame.columns) == {
        "sampleID",
        "wave_year",
        "age",
        "female",
        "time",
        "event",
        "time_origin",
        "albumin",
        "c_reactive_protein",
        "total_cholesterol",
        "blood_urea_nitrogen",
        "forced_expiratory_volume",
    }
    flow = nhanes.attrition_by_age_band(
        "NHANES_III", bioage, None, mortality=mortality, input_map=input_map
    )
    assert flow.groupby("step", sort=False)["n"].sum().to_dict() == {
        "source_waves": 9,
        "minimum_age": 8,
        "examined": 7,
        "mortality_linked": 6,
        "examination_follow_up": 5,
        "positive_follow_up": 4,
        "follow_up_from_interview": 0,
    }


# All-cause mortality from the NCHS Linked Mortality Files.


def test_lmf_reader_uses_the_published_positions(tmp_path):
    """Fields come from NCHS's published columns; '.' and blanks are missing."""
    assert {
        name: tuple(span) for name, span in nhanes.load_input_map().survival.layout.items()
    } == PUBLISHED_LMF_LAYOUT
    # SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, UCOD 17-19, flags 20-21, PERMTH 43-45, 46-48.
    death = "12345 " + " " * 8 + "1" + "1" + "004" + "1" + "0" + " " * 21 + "250" + "247"
    alive = "00007 " + " " * 8 + "1" + "0" + "   " + "." + "." + " " * 21 + " 12" + "  9"
    child = "00008 " + " " * 8 + "2" + "." + "   " + "." + "." + " " * 21 + ".  ."
    assert len(death) == len(alive) == 48
    _write_lmf(tmp_path / "L.dat", [death, alive, child])
    frame = nhanes.read_lmf(tmp_path / "L.dat", nhanes.load_input_map().survival.layout)
    assert list(frame.columns) == list(PUBLISHED_LMF_LAYOUT)
    assert frame.iloc[0].tolist() == [12345, 1, 1, 4, 1, 0, 250, 247]
    assert frame.iloc[1].tolist()[:3] == [7, 1, 0]
    assert frame.iloc[1].tolist()[6:] == [12, 9]
    assert frame.iloc[1, 3:6].isna().all()
    assert frame.iloc[2].tolist()[:2] == [8, 2]
    assert frame.iloc[2, 2:].isna().all()


def test_lmf_with_a_shifted_layout_fails(tmp_path):
    """A character outside every published field means the layout differs, so the build stops."""
    shifted = "12345 " + " " * 9 + "1" + "1" + "004" + "1" + "0" + " " * 20 + "250" + "247"
    _write_lmf(tmp_path / "L.dat", [shifted])
    with pytest.raises(ValueError, match="layout"):
        nhanes.read_lmf(tmp_path / "L.dat", nhanes.load_input_map().survival.layout)


def test_duplicate_seqn_in_an_lmf_file_fails(tmp_path):
    """An LMF file that repeats a SEQN stops the build."""
    _write_lmf(tmp_path / "L.dat", [_lmf_line(4, 1, 0, None, 10), _lmf_line(4, 1, 1, 1, 5)])
    with pytest.raises(ValueError, match="duplicate SEQN"):
        nhanes.read_lmf(tmp_path / "L.dat", nhanes.load_input_map().survival.layout)


def test_nhanes_iii_death_after_240_months_keeps_its_event_and_full_time(tmp_path):
    """Follow-up has no 240-month cap, so a death at month 300 stays an event at 300 months."""
    bioage, mortality, input_map = _nhanes_iii(
        tmp_path, {7: {"mortstat": 1, "ucod": 1, "permth_exm": 300}}
    )
    frame = nhanes.build_cohort(
        "NHANES_III", bioage, None, mortality=mortality, pyaging=PYAGING, input_map=input_map
    ).set_index("sampleID")
    assert frame.loc["1991_7", ["time", "event"]].tolist() == [300, 1]
    assert frame.loc["1991_8", ["time", "event"]].tolist() == [101, 0]


@pytest.mark.parametrize(
    ("override", "step_before", "step", "excluded"),
    [
        pytest.param(
            {"eligstat": 2, "mortstat": None, "permth_exm": None},
            "examined",
            "mortality_linked",
            2,  # SEQN 8 and the never-linked SEQN 5
            id="eligstat_2_at_mortality_linkage",
        ),
        pytest.param(
            {"permth_exm": None, "permth_int": None},
            "mortality_linked",
            "examination_follow_up",
            1,
            id="no_follow_up_time_at_examination_follow_up",
        ),
    ],
)
def test_respondent_leaves_at_its_own_attrition_step(
    tmp_path, override, step_before, step, excluded
):
    """Ineligible linkage, or neither PERMTH_EXM nor PERMTH_INT, excludes at its own step."""
    raw = _raw_dir(tmp_path, {8: override})
    frame = _build_iv(tmp_path, _synthetic_bioage(), raw)
    assert frame["sampleID"].tolist() == ["1999_1", "1999_2", "2001_7"]
    totals = _flow_iv(tmp_path, raw).groupby("step", sort=False)["n"].sum()
    assert totals[step_before] - totals[step] == excluded
    assert totals["follow_up_from_interview"] == 0


def test_missing_examination_time_falls_back_to_the_interview_time(tmp_path, cohort):
    """No PERMTH_EXM but a PERMTH_INT: time is PERMTH_INT and time_origin is interview."""
    assert set(cohort["time_origin"]) == {"examination"}
    raw = _raw_dir(tmp_path, {8: {"permth_exm": None, "permth_int": 103}})
    frame = _build_iv(tmp_path, _synthetic_bioage(), raw).set_index("sampleID")
    assert list(frame.index) == ["1999_1", "1999_2", "2001_7", "2001_8"]
    assert frame["time_origin"].tolist() == ["examination"] * 3 + ["interview"]
    assert frame["time"].tolist() == [120, 60, 14, 103]
    assert frame["time"].dtype == "int64"


def test_build_cohort_rejects_a_time_origin_outside_the_declared_origins(tmp_path, monkeypatch):
    """A follow-up origin other than examination or interview stops the build."""
    real_candidates = nhanes._candidates

    def unknown_origin(*args, **kwargs):
        frame = real_candidates(*args, **kwargs)
        frame.loc[frame["positive_follow_up"].idxmax(), "time_origin"] = "home_visit"
        return frame

    monkeypatch.setattr(nhanes, "_candidates", unknown_origin)
    with pytest.raises(ValueError, match="time_origin outside"):
        _build_iv(tmp_path, _synthetic_bioage(), _raw_dir(tmp_path))


def test_attrition_counts_respondents_followed_from_the_interview(tmp_path):
    """The follow_up_from_interview line counts final respondents and deaths timed so."""
    raw = _raw_dir(
        tmp_path,
        {
            7: {"permth_exm": None, "permth_int": 15},  # a death, timed from the interview
            8: {"permth_exm": None, "permth_int": 103},
            6: {"permth_exm": None, "permth_int": 0},  # interview time zero is still excluded
        },
    )
    flow = _flow_iv(tmp_path, raw)
    totals = flow.groupby("step", sort=False)[["n", "events"]].sum()
    assert list(totals.index) == [
        "source_waves",
        "minimum_age",
        "examined",
        "mortality_linked",
        "examination_follow_up",
        "positive_follow_up",
        "follow_up_from_interview",
    ]
    assert totals.loc["examination_follow_up", "n"] == 5
    assert totals.loc["positive_follow_up"].tolist() == [4, 2]
    assert totals.loc["follow_up_from_interview"].tolist() == [2, 1]
    by_band = flow[flow.step == "follow_up_from_interview"].set_index("age_band")["n"]
    assert by_band["80+"] == 1
    assert by_band["40-59"] == 1
    assert by_band["20-39"] == 0


def test_examined_respondent_without_an_lmf_record_fails(tmp_path):
    """An examined adult missing from the LMF stops the build instead of vanishing."""
    raw = _raw_dir(tmp_path, {8: {"drop": True}})
    with pytest.raises(ValueError, match=r"2001_8|SEQN \[8\]"):
        _build_iv(tmp_path, _synthetic_bioage(), raw)


def test_bioage_mortality_columns_are_never_read(tmp_path, cohort):
    """BioAge status, time, eligstat, and permth columns cannot change the outcome."""
    raw = tmp_path / "raw"
    poisoned = _synthetic_bioage()
    poisoned["status"] = 0.0
    poisoned["time"] = 240.0
    poisoned["eligstat"] = 3.0
    poisoned["permth_int"] = 1.0
    poisoned["permth_exm"] = 1.0
    poisoned["ucod_leading"] = 4.0
    frame = _build_iv(tmp_path, poisoned, raw).set_index("sampleID")
    pd.testing.assert_frame_equal(frame, cohort)
    survival = nhanes.load_input_map().survival
    named = {
        survival.time_column,
        survival.interview_time_column,
        survival.event_column,
        survival.linkage_column,
    }
    assert named <= set(survival.layout)
    assert not named & {"status", "time", "eligstat", "permth_int", "permth_exm"}


def test_read_bioage_table_reads_the_named_table(tmp_path):
    """The rda reader returns the named data frame and rejects any other name."""
    pyreadr = pytest.importorskip("pyreadr")
    frame = _synthetic_bioage()
    pyreadr.write_rdata(str(tmp_path / "NHANES4.rda"), frame, df_name="NHANES4")
    read = nhanes.read_bioage_table(tmp_path / "NHANES4.rda", "NHANES4")
    pd.testing.assert_frame_equal(read.reset_index(drop=True), frame, check_dtype=False)
    with pytest.raises(ValueError, match="NHANES3"):
        nhanes.read_bioage_table(tmp_path / "NHANES4.rda", "NHANES3")


def _raw_cohort(tmp_path: Path) -> tuple[Path, Path]:
    pyreadr = pytest.importorskip("pyreadr")
    raw = tmp_path / "data/raw/NHANES_IV"
    raw.mkdir(parents=True)
    _write_synthetic_xpt(raw)
    _write_synthetic_lmf(raw)
    pyreadr.write_rdata(str(raw / "NHANES4.rda"), _synthetic_bioage(), df_name="NHANES4")
    manifest = record_acquisition(sorted(raw.iterdir()), raw / "acquisition_manifest.json")
    map_path = tmp_path / "map.yaml"
    map_path.write_text(yaml.safe_dump(_test_map(), sort_keys=False), encoding="utf-8")
    return manifest, map_path


def _cli(manifest: Path, map_path: Path, tmp_path: Path) -> list[str]:
    return [
        "--dataset",
        "NHANES_IV",
        "--manifest",
        str(manifest),
        "--input-map",
        str(map_path),
        "--analysis",
        str(ROOT / "config/analysis"),
        "--output",
        str(tmp_path / "interim/clock_inputs.parquet"),
        "--attrition",
        str(tmp_path / "interim/attrition.csv"),
        *log_arguments(tmp_path / "log.txt"),
    ]


@pytest.mark.parametrize("relative", [False, True], ids=["absolute_paths", "relative_paths"])
def test_cli_publishes_clock_inputs_and_attrition(tmp_path, monkeypatch, relative):
    """The rule entry point writes a Parquet table and the attrition flow.

    Snakemake passes paths relative to the working directory; both forms publish.
    """
    manifest, map_path = _raw_cohort(tmp_path)
    if relative:
        monkeypatch.chdir(tmp_path)
        manifest, map_path = manifest.relative_to(tmp_path), map_path.relative_to(tmp_path)
    nhanes.main(_cli(manifest, map_path, Path(".") if relative else tmp_path))
    frame = pd.read_parquet(tmp_path / "interim/clock_inputs.parquet")
    assert frame["sampleID"].tolist() == ["1999_1", "1999_2", "2001_7", "2001_8"]
    flow = pd.read_csv(tmp_path / "interim/attrition.csv")
    assert list(flow.columns) == ["dataset", "step", "age_band", "n", "events"]
    assert "absent features: ['cotinine']" in (tmp_path / "log.txt").read_text()


# The tracked map.

LINAGE2_NUMERIC = 57
LINAGE2_QUESTIONNAIRE = 26
# The pinned BioAge columns and unit factors of the converted features.
CONVERTED = {
    "total_cholesterol": ("totchol", 0.02586),
    "blood_urea_nitrogen": ("bun", 0.357),
    "forced_expiratory_volume": ("fev", 0.001),
    "c_reactive_protein": ("crp", 1.0),
}


def test_tracked_map_maps_every_linage2_input_or_lists_it_absent():
    """All 85 LinAge2 inputs are present for NHANES IV unless listed absent (none are)."""
    input_map = nhanes.load_input_map()
    linage2 = input_map.clock_features["linage2"]
    assert len(linage2) == LINAGE2_NUMERIC + LINAGE2_QUESTIONNAIRE + 2 == 85
    assert linage2[-2:] == ("age", "female")
    present, absent = nhanes.cohort_features("NHANES_IV", PYAGING, input_map)
    assert absent == ()
    assert set(linage2) <= set(present)
    iii_present, iii_absent = nhanes.cohort_features("NHANES_III", PYAGING, input_map)
    assert iii_absent == ()
    assert set(iii_present) == set(input_map.clock_features["phenoage"]) | set(
        input_map.clock_features["kdmage"]
    )


def test_tracked_map_declares_every_cycle_and_the_brief_conversions():
    """Each XPT feature names all six cycles; the pinned unit factors are exact."""
    input_map = nhanes.load_input_map()
    waves = input_map.cohorts["NHANES_IV"].wave_years
    assert waves == (1999, 2001, 2003, 2005, 2007, 2009)
    for feature in input_map.features.values():
        if feature.bioage is None:
            assert tuple(feature.cycles) == waves
    factors = {
        name: (feature.bioage.column, feature.bioage.factor)
        for name, feature in input_map.features.items()
        if feature.bioage and name in CONVERTED
    }
    assert factors == CONVERTED
    visits = input_map.features["healthcare_visits_past_year"].cycles
    assert {source.variable for source in visits.values() if source} == {"HUQ050"}


def test_tracked_map_names_and_units_match_the_pyaging_registry():
    """Every mapped feature exists in the installed pyaging registry with the declared unit."""
    utils = pytest.importorskip("pyaging.utils")
    input_map = nhanes.load_input_map()
    names = list(input_map.features)
    records = utils.resolve_feature_ranges(names, "clinical biomarkers")
    assert {record["feature"]: record["unit"] for record in records} == {
        name: feature.unit for name, feature in input_map.features.items()
    }


@pytest.mark.skipif(
    os.environ.get("HRGAMING_RUN_PYAGING_MODELS") != "1",
    reason="downloads pyaging model files; set HRGAMING_RUN_PYAGING_MODELS=1",
)
def test_tracked_clock_features_equal_the_pyaging_models(monkeypatch, tmp_path):
    """The map's clock feature lists equal the pyaging model files at the map's revision."""
    predict = pytest.importorskip("pyaging.predict")
    monkeypatch.setenv("PYAGING_DATA_REVISION", nhanes.load_input_map().pyaging_revision)
    for clock, features in nhanes.load_input_map().clock_features.items():
        model = predict.load_clock(clock, dir=str(tmp_path), verbose=False)
        assert tuple(model.features) == features


def test_tracked_map_reads_the_2019_lmf_for_every_wave():
    """All-cause MORTSTAT and uncapped PERMTH_EXM from each wave's 2019 public-use file."""
    input_map = nhanes.load_input_map()
    survival = input_map.survival
    assert (survival.time_column, survival.event_column) == ("PERMTH_EXM", "MORTSTAT")
    assert (survival.linkage_column, survival.linked_code) == ("ELIGSTAT", 1)
    assert survival.interview_time_column == "PERMTH_INT"
    assert dict(survival.files["NHANES_III"]) == {1991: "NHANES_III_MORT_2019_PUBLIC.dat"}
    assert dict(survival.files["NHANES_IV"]) == {
        year: f"NHANES_{year}_{year + 1}_MORT_2019_PUBLIC.dat"
        for year in input_map.cohorts["NHANES_IV"].wave_years
    }
