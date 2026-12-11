"""MGH COVID-19 cohort builder on synthetic workbooks laid out like the Mendeley files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _data_scoring_support import log_arguments, record_acquisition

from hrgaming import mgh_covid
from hrgaming.paths import ROOT

INPUT_MAP = ROOT / "config/schemas/mgh_covid19_inputs.yaml"

# Public ID, COVID, Age cat, Acuity 0/3/7/28, Acuity max.
SURVIVOR = (1.0, 1, 1, 5, 4, 3, 2, 2)
CLINICAL_COLUMNS = [
    "Public ID",
    "COVID",
    "Age cat",
    "Acuity 0",
    "Acuity 3",
    "Acuity 7",
    "Acuity 28",
    "Acuity max",
]
# Columns are OlinkID, Assay, UniProt and Panel. IL6 is on two panels, and CASC4 is
# renamed GOLM2.
ASSAYS = [
    ("OID1", "AAA", "P00001", "Oncology"),
    ("OID2", "IL6", "P05231", "Cardiometabolic"),
    ("OID3", "IL6", "P05231", "Inflammation"),
    ("OID4", "CASC4", "Q6P4E1", "Neurology"),
    ("OID5", "ZZZ", "P00002", "Neurology"),
]


def _clinical(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=CLINICAL_COLUMNS)  # ty: ignore[invalid-argument-type]


def _write(
    directory: Path,
    clinical: pd.DataFrame,
    npx: pd.DataFrame | None = None,
    assays: list[tuple] = ASSAYS,
) -> Path:
    """Write the three workbooks and their manifest; return the manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    ids = clinical["Public ID"].tolist()
    if npx is None:
        rng = np.random.default_rng(0)
        npx = pd.DataFrame({"Public ID": [f"{int(i)}_D0" for i in ids], "Day": 0})
        for assay in assays:
            npx[assay[0]] = rng.normal(size=len(ids))
    with pd.ExcelWriter(directory / "clinical_metadata.xlsx") as writer:
        clinical.to_excel(writer, sheet_name="Subject-level metadata", index=False)
        pd.DataFrame({"code": ["Age cat"]}).to_excel(writer, sheet_name="Annotations", index=False)
    with pd.ExcelWriter(directory / "olink_npx.xlsx") as writer:
        npx.to_excel(writer, sheet_name="Olink Proteomics", index=False)
    table = pd.DataFrame(
        {
            "OlinkID": [a[0] for a in assays],
            "Assay": [a[1] for a in assays],
            "UniProt": [a[2] for a in assays],
            "MissingFreq": 0.0,
            "LOD": 0.1,
            "Panel": [a[3] for a in assays],
            "Panel_Version": "v1",
        }
    )
    with pd.ExcelWriter(directory / "olink_assays.xlsx") as writer:
        # Row 0 is a title; the header is row 1, as in the Supplemental Table.
        pd.DataFrame([["Supplemental Table 2A"]]).to_excel(
            writer, sheet_name="2A-Olink-Assay", index=False, header=False
        )
        table.to_excel(writer, sheet_name="2A-Olink-Assay", index=False, startrow=1)
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="2B Olink proteins", index=False)
    files = [
        directory / "clinical_metadata.xlsx",
        directory / "olink_npx.xlsx",
        directory / "olink_assays.xlsx",
    ]
    return record_acquisition(files, directory / "acquisition_manifest.json")


@pytest.fixture
def aliases(tmp_path) -> Path:
    """Write one rename that the synthetic assays contain (the real table has nine)."""
    path = tmp_path / "aliases.csv"
    path.write_text("uniprot,old_symbol,symbol\nQ6P4E1,CASC4,GOLM2\n", encoding="utf-8")
    return path


def _build(tmp_path, aliases, clinical, **kwargs):
    manifest = _write(tmp_path / "raw", clinical, **kwargs)
    return mgh_covid.build_cohort(manifest, INPUT_MAP, aliases)


def test_event_time_from_first_death_window(tmp_path, aliases):
    """Deaths in windows 0, 3, 7, and 28 time at their window ends; survivors time at 28."""
    cohort = _build(
        tmp_path,
        aliases,
        _clinical(
            [
                (1.0, 1, 3, 1, 1, 1, 1, 1),
                (2.0, 1, 3, 4, 1, 1, 1, 1),
                (3.0, 0, 3, 4, 3, 1, 1, 1),
                (4.0, 1, 3, 4, 3, 2, 1, 1),
                (5.0, 1, 3, 5, 4, 3, 2, 2),
            ]
        ),
    )
    frame = cohort.clock_inputs.set_index("sampleID")
    assert frame["time"].to_dict() == {"001": 1, "002": 3, "003": 7, "004": 28, "005": 28}
    assert frame["event"].to_dict() == {"001": 1, "002": 1, "003": 1, "004": 1, "005": 0}
    assert frame["covid"].to_dict() == {"001": 1, "002": 1, "003": 0, "004": 1, "005": 1}


def test_build_rejects_resurrection(tmp_path, aliases):
    """An acuity-1 window followed by another acuity fails naming the patient."""
    clinical = _clinical([(7.0, 1, 3, 4, 1, 3, 2, 1)])
    with pytest.raises(ValueError, match="007"):
        _build(tmp_path, aliases, clinical)


def test_build_rejects_acuity_max_disagreement(tmp_path, aliases):
    """Windows and Acuity max must agree on whether the patient died."""
    died_but_max_not_death = _clinical([(8.0, 1, 3, 4, 1, 1, 1, 2)])
    with pytest.raises(ValueError, match="Acuity max"):
        _build(tmp_path / "a", aliases, died_but_max_not_death)
    survived_but_max_death = _clinical([(8.0, 1, 3, 4, 3, 3, 2, 1)])
    with pytest.raises(ValueError, match="Acuity max"):
        _build(tmp_path / "b", aliases, survived_but_max_death)


def test_acuity_max_may_differ_from_window_minimum_without_death(tmp_path, aliases):
    """Acuity max is not compared with the window minimum for survivors."""
    # Window minimum is 3 but the continuous maximum severity reached was 2.
    cohort = _build(tmp_path, aliases, _clinical([(9.0, 0, 2, 4, 4, 3, 3, 2)]))
    row = cohort.clock_inputs.iloc[0]
    assert (row["event"], row["time"]) == (0, 28)


def test_age_midpoints(tmp_path, aliases):
    """Each age band maps to its configured midpoint and codebook label."""
    clinical = _clinical([(float(band), 0, band, 5, 5, 5, 5, 5) for band in range(1, 6)])
    frame = _build(tmp_path, aliases, clinical).clock_inputs
    assert frame["age"].tolist() == [27.0, 42.5, 57.0, 72.0, 85.0]
    assert frame["age_band"].tolist() == ["20-34", "36-49", "50-64", "65-79", "80+"]


def test_aliases_by_uniprot(tmp_path, aliases):
    """A renamed symbol is replaced by its alias, and columns are sorted symbols."""
    frame = _build(tmp_path, aliases, _clinical([SURVIVOR])).clock_inputs
    proteins = list(frame.columns[len(mgh_covid.IDENTITY_COLUMNS) :])
    assert proteins == sorted(["AAA", "GOLM2", "IL6", "ZZZ"])
    assert "CASC4" not in frame.columns


def test_alias_with_unknown_uniprot_fails(tmp_path):
    """An alias row that matches no assay fails the build."""
    manifest = _write(tmp_path / "raw", _clinical([SURVIVOR]))
    bad = tmp_path / "aliases.csv"
    bad.write_text("uniprot,old_symbol,symbol\nP99999,FOO,BAR\n", encoding="utf-8")
    with pytest.raises(ValueError, match="P99999"):
        mgh_covid.build_cohort(manifest, INPUT_MAP, bad)


def test_duplicate_assays_averaged(tmp_path, aliases):
    """A symbol on several panels is the mean of its NPX values."""
    clinical = _clinical([SURVIVOR, (2.0, 0, 2, 5, 5, 5, 5, 5)])
    npx = pd.DataFrame(
        {
            "Public ID": ["1_D0", "2_D0"],
            "Day": [0, 0],
            "OID1": [1.0, 1.0],
            "OID2": [2.0, 4.0],
            "OID3": [4.0, 8.0],
            "OID4": [0.0, 0.0],
            "OID5": [0.0, 0.0],
        }
    )
    frame = _build(tmp_path, aliases, clinical, npx=npx).clock_inputs
    assert frame["IL6"].tolist() == [3.0, 6.0]


def test_subject_without_day0_sample_is_excluded(tmp_path, aliases):
    """Patients lacking a day-0 sample leave the table and enter the ledger."""
    clinical = _clinical([SURVIVOR, (2.0, 0, 2, 5, 5, 5, 5, 5), (3.0, 1, 2, 1, 1, 1, 1, 1)])
    npx = pd.DataFrame(
        {
            "Public ID": ["1_D0", "1_D3", "3_DE", "3_D3.1"],
            "Day": [0, 3, "E", 3],
            **{oid: [0.5, 0.6, 0.7, 0.8] for oid, *_ in ASSAYS},
        }
    )
    cohort = _build(tmp_path, aliases, clinical, npx=npx)
    assert cohort.clock_inputs["sampleID"].tolist() == ["001"]
    assert cohort.exclusions.to_dict("records") == [
        {"sampleID": "002", "reason": "no_day0_olink_sample"},
        {"sampleID": "003", "reason": "no_day0_olink_sample"},
    ]


def test_day0_death_is_kept(tmp_path, aliases):
    """A death inside the day-0 window stays in the table."""
    cohort = _build(tmp_path, aliases, _clinical([(1.0, 1, 4, 1, 1, 1, 1, 1)]))
    assert cohort.clock_inputs[["time", "event"]].iloc[0].tolist() == [1, 1]


def test_raw_files_unchanged_and_cli_writes_outputs(tmp_path, aliases):
    """The CLI publishes both outputs and leaves the raw files byte-identical."""
    manifest = _write(tmp_path / "raw", _clinical([SURVIVOR, (2.0, 0, 2, 5, 5, 5, 5, 5)]))
    raw = sorted((tmp_path / "raw").iterdir())
    before = {path.name: path.read_bytes() for path in raw}
    out = tmp_path / "interim"
    mgh_covid.main(
        [
            "--manifest",
            str(manifest),
            "--input-map",
            str(INPUT_MAP),
            "--aliases",
            str(aliases),
            "--clock-inputs",
            str(out / "clock_inputs.parquet"),
            "--exclusions",
            str(out / "exclusions.csv"),
            *log_arguments(tmp_path / "log.txt"),
        ]
    )
    assert {path.name: path.read_bytes() for path in raw} == before
    table = pd.read_parquet(out / "clock_inputs.parquet")
    assert table["sampleID"].tolist() == ["001", "002"]
    assert pd.read_csv(out / "exclusions.csv").columns.tolist() == ["sampleID", "reason"]


def _npx(labels: list[str], days: list) -> pd.DataFrame:
    return pd.DataFrame(
        {"Public ID": labels, "Day": days, **{oid: [0.5] * len(labels) for oid, *_ in ASSAYS}}
    )


def test_public_id_parsed_from_sample_label(tmp_path, aliases):
    """Subjects come from the label prefix; replicates and later days are not day 0."""
    clinical = _clinical([SURVIVOR, (12.0, 0, 2, 5, 5, 5, 5, 5)])
    npx = _npx(["1_D0", "12_D0", "12_D7", "12_D7.1", "1_DE.2"], [0, 0, 7, 7, "E"])
    frame = _build(tmp_path, aliases, clinical, npx=npx).clock_inputs
    assert frame["sampleID"].tolist() == ["001", "012"]


def test_malformed_sample_label_fails(tmp_path, aliases):
    """A label outside the pattern fails closed, even on a later-day row."""
    for label in ("1", "1_D5", "x_D0", "1_D0.", "1_d0"):
        npx = _npx(["1_D0", label], [0, 3])
        with pytest.raises(ValueError, match="malformed"):
            _build(tmp_path / label.replace(".", "p"), aliases, _clinical([SURVIVOR]), npx=npx)


def test_sample_label_day_mismatch_fails(tmp_path, aliases):
    """The day in the label must equal the Day column."""
    npx = _npx(["1_D0", "1_D3"], [0, 7])
    with pytest.raises(ValueError, match="disagrees with Day"):
        _build(tmp_path, aliases, _clinical([SURVIVOR]), npx=npx)


def test_two_day0_samples_for_one_subject_fail(tmp_path, aliases):
    """A repeated day-0 sample is ambiguous and fails."""
    npx = _npx(["1_D0", "1_D0.1"], [0, 0])
    with pytest.raises(ValueError, match="more than one day-0"):
        _build(tmp_path, aliases, _clinical([SURVIVOR]), npx=npx)
