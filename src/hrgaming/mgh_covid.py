"""MGH COVID-19 day-0 Olink cohort: clock inputs for the OrganAge proteomic clocks.

The table has one row per patient with a day-0 Olink sample. ``sampleID`` is the
zero-padded ``Public ID`` (``"001"``). ``time`` and ``event`` encode 28-day all-cause
mortality from the four acuity windows. A patient whose first acuity-1 (death) window
ends on day ``d`` has ``event = 1`` and ``time = d``. Other patients have ``event = 0``
and ``time = censor_day``. Death is absorbing, so a later non-death acuity, or
disagreement between the windows and ``Acuity max``, fails the build. The build does
not compare ``Acuity max`` with the window minimum, because ``Acuity max`` covers days
0-28 continuously. ``age`` is the midpoint of the age band ``Age cat``. Protein columns
carry the assay symbol after the HGNC renames in the tracked alias table (keyed on
UniProt). The build averages symbols measured on several panels on the NPX scale.
Patients without a day-0 sample go to the exclusions ledger.

``config/schemas/mgh_covid19_inputs.yaml`` declares the sources and rules
(:func:`load_input_map`). Run as ``python -m hrgaming.mgh_covid``. The Snakemake rule
``build_mgh_covid19_cohort`` calls it.
"""

from __future__ import annotations

import argparse
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml

from hrgaming.acquisition import verified_inputs
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.paths import ROOT
from hrgaming.rule_logging import add_log_arguments, rule_log

INPUT_MAP_PATH = ROOT / "config/schemas/mgh_covid19_inputs.yaml"
ALIASES_PATH = ROOT / "config/mgh_olink_symbol_aliases.csv"
# Patient identity, covariate and outcome columns. They are never clock features.
IDENTITY_COLUMNS: tuple[str, ...] = ("sampleID", "age", "age_band", "time", "event", "covid")
EXCLUSION_COLUMNS: tuple[str, ...] = ("sampleID", "reason")
NO_DAY0_REASON = "no_day0_olink_sample"
ALIAS_COLUMNS: tuple[str, ...] = ("uniprot", "old_symbol", "symbol")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Olink sample label: subject, draw day (0, 3, 7, or E for the last draw), optional replicate.
_SAMPLE_LABEL = re.compile(r"(\d+)_D(0|3|7|E)(\.\d+)?")


@dataclass(frozen=True)
class Window:
    """One acuity column and the day its window ends."""

    acuity_column: str
    end_day: int


@dataclass(frozen=True)
class InputMap:
    """Validated sources and derivation rules of the MGH COVID-19 cohort."""

    files: Mapping[str, str]
    clinical: Mapping[str, str]
    npx: Mapping[str, object]
    assays: Mapping[str, object]
    age_band_midpoints: Mapping[int, float]
    age_band_labels: Mapping[int, str]
    windows: tuple[Window, ...]
    censor_day: int
    death_acuity: int
    expected_absent_sha256: Mapping[str, str]


@dataclass(frozen=True)
class MghCohort:
    """Clock-input table and the ledger of patients left out of it."""

    clock_inputs: pd.DataFrame
    exclusions: pd.DataFrame


def _keys(mapping: object, required: set[str], context: str) -> dict:
    if not isinstance(mapping, dict):
        raise ValueError(f"{context} must be a mapping")
    missing = sorted(required - set(mapping))
    unknown = sorted(set(mapping) - required)
    if missing or unknown:
        raise ValueError(f"{context}: missing keys {missing}, unknown keys {unknown}")
    return mapping


def _int_keyed(value: object, kind: type | tuple[type, ...], context: str) -> dict[int, Any]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{context} must be a nonempty mapping")
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for key, item in value.items():
        if not isinstance(key, int) or isinstance(item, bool) or not isinstance(item, kinds):
            names = " or ".join(each.__name__ for each in kinds)
            raise ValueError(f"{context} must map integer codes to {names} values")
    return dict(value)


def load_input_map(path: Path = INPUT_MAP_PATH) -> InputMap:
    """Load and validate the MGH COVID-19 input map.

    Raises:
        ValueError: If a key is missing or unknown, a value is malformed, the band
            codes of the midpoints and labels differ, or an expected-absent hash is
            not a 64-hex SHA-256.
    """
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    root = _keys(
        document,
        {
            "schema_version",
            "files",
            "clinical",
            "npx",
            "assays",
            "duplicate_assay_rule",
            "age_band_midpoints",
            "age_band_labels",
            "windows",
            "censor_day",
            "death_acuity",
            "expected_absent_sha256",
        },
        str(path),
    )
    if root["schema_version"] != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    if root["duplicate_assay_rule"] != "mean_npx":
        raise ValueError(f"{path}: duplicate_assay_rule must be mean_npx")
    files = _keys(root["files"], {"clinical", "npx", "assays"}, "files")
    clinical = _keys(
        root["clinical"],
        {"sheet", "id_column", "covid_column", "age_band_column", "acuity_max_column"},
        "clinical",
    )
    npx = _keys(root["npx"], {"sheet", "id_column", "day_column", "sample_day"}, "npx")
    assays = _keys(
        root["assays"],
        {"sheet", "header_row", "olink_id_column", "symbol_column", "uniprot_column"},
        "assays",
    )
    if not isinstance(assays["header_row"], int) or isinstance(assays["header_row"], bool):
        raise ValueError("assays.header_row must be an integer")
    midpoints = _int_keyed(root["age_band_midpoints"], (int, float), "age_band_midpoints")
    labels = _int_keyed(root["age_band_labels"], str, "age_band_labels")
    if set(midpoints) != set(labels):
        raise ValueError("age_band_midpoints and age_band_labels must declare the same bands")
    raw_windows = root["windows"]
    if not isinstance(raw_windows, list) or not raw_windows:
        raise ValueError("windows must be a nonempty list")
    windows = tuple(
        Window(**_keys(item, {"acuity_column", "end_day"}, "windows entry")) for item in raw_windows
    )
    end_days = [window.end_day for window in windows]
    if end_days != sorted(set(end_days)) or end_days[-1] != root["censor_day"]:
        raise ValueError("window end days must increase and finish at censor_day")
    absent = root["expected_absent_sha256"]
    if not isinstance(absent, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and _SHA256.fullmatch(value)
        for key, value in absent.items()
    ):
        raise ValueError("expected_absent_sha256 must map clock ids to 64-hex SHA-256 strings")
    return InputMap(
        files=files,
        clinical=clinical,
        npx=npx,
        assays=assays,
        age_band_midpoints=midpoints,
        age_band_labels=labels,
        windows=windows,
        censor_day=int(root["censor_day"]),
        death_acuity=int(root["death_acuity"]),
        expected_absent_sha256=absent,
    )


def load_aliases(path: Path = ALIASES_PATH) -> pd.DataFrame:
    """Read the symbol alias table (``uniprot``, ``old_symbol``, ``symbol``)."""
    aliases = pd.read_csv(path, dtype=str)
    if list(aliases.columns) != list(ALIAS_COLUMNS):
        raise ValueError(f"{path}: columns must be {list(ALIAS_COLUMNS)}")
    if aliases.isna().any(axis=None) or aliases["uniprot"].duplicated().any():
        raise ValueError(f"{path}: aliases must be complete with a unique uniprot per row")
    return aliases


def _sample_ids(values: pd.Series, context: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise")
    if numeric.isna().any() or (numeric % 1 != 0).any() or (numeric < 0).any():
        raise ValueError(f"{context}: Public ID must be a nonnegative integer")
    return numeric.astype(int).map("{:03d}".format)


def _label_subjects(labels: pd.Series, days: pd.Series) -> pd.Series:
    """Return zero-padded subject IDs from Olink sample labels such as ``1_D0`` or ``12_D7.1``.

    Raises:
        ValueError: If a label does not match the pattern or its day disagrees with
            the Day column.
    """
    subjects = []
    for label, day in zip(labels, days, strict=True):
        match = _SAMPLE_LABEL.fullmatch(label) if isinstance(label, str) else None
        if match is None:
            raise ValueError(f"malformed Olink sample label {label!r}")
        recorded = f"{day:g}" if isinstance(day, Real) else str(day)
        if match.group(2) != recorded:
            raise ValueError(f"Olink sample {label!r} disagrees with Day {day!r}")
        subjects.append(f"{int(match.group(1)):03d}")
    return pd.Series(subjects, index=labels.index)


def _outcomes(clinical: pd.DataFrame, input_map: InputMap) -> pd.DataFrame:
    """Derive event and time from the acuity windows and reject impossible acuity histories."""
    spec = input_map.clinical
    columns = [window.acuity_column for window in input_map.windows]
    acuity = clinical[columns].apply(pd.to_numeric, errors="raise")
    if acuity.isna().any(axis=None):
        bad = clinical.loc[acuity.isna().any(axis=1), "sampleID"].tolist()
        raise ValueError(f"missing acuity in a window for patients {bad}")
    dead = acuity.to_numpy() == input_map.death_acuity
    first = np.where(dead.any(axis=1), dead.argmax(axis=1), -1)
    for row, start in enumerate(first):
        if start >= 0 and not dead[row, start:].all():
            raise ValueError(
                f"patient {clinical['sampleID'].iloc[row]}: acuity "
                f"{input_map.death_acuity} is followed by a different acuity"
            )
    maximum = pd.to_numeric(clinical[spec["acuity_max_column"]], errors="raise")
    disagree = dead.any(axis=1) != (maximum.to_numpy() == input_map.death_acuity)
    if disagree.any():
        raise ValueError(
            f"{spec['acuity_max_column']} disagrees with the window acuities for patients "
            f"{clinical.loc[disagree, 'sampleID'].tolist()}"
        )
    end_days = np.array([window.end_day for window in input_map.windows])
    event = (first >= 0).astype(int)
    time = np.where(first >= 0, end_days[np.maximum(first, 0)], input_map.censor_day)
    return pd.DataFrame({"event": event, "time": time.astype(int)}, index=clinical.index)


def _symbols(assays: pd.DataFrame, input_map: InputMap, aliases: pd.DataFrame) -> pd.Series:
    """Map each Olink ID to its assay symbol, applying the HGNC renames matched by UniProt."""
    spec = input_map.assays
    symbol_column = str(spec["symbol_column"])
    table = assays[[spec["olink_id_column"], symbol_column, spec["uniprot_column"]]].copy()
    table.columns = pd.Index(["olink_id", "symbol", "uniprot"])
    if table["olink_id"].duplicated().any() or table.isna().any(axis=None):
        raise ValueError("assay table must give every OlinkID one symbol and UniProt")
    renamed = table.merge(aliases, on="uniprot", how="inner", suffixes=("", "_alias"))
    unmatched = sorted(set(aliases["uniprot"]) - set(renamed["uniprot"]))
    if unmatched:
        raise ValueError(f"alias UniProt accessions not among the assays: {unmatched}")
    wrong = renamed[renamed["symbol"] != renamed["old_symbol"]]
    if len(wrong):
        raise ValueError(
            f"alias old_symbol differs from the assay symbol for {wrong['uniprot'].tolist()}"
        )
    mapping = dict(zip(renamed["olink_id"], renamed["symbol_alias"], strict=True))
    table["symbol"] = [
        mapping.get(oid, sym) for oid, sym in zip(table["olink_id"], table["symbol"], strict=True)
    ]
    return table.set_index("olink_id")["symbol"]


def build_cohort(manifest: Path, input_map: Path, aliases: Path) -> MghCohort:
    """Build the day-0 clock-input table and exclusions from manifest-verified files.

    Raises:
        ValueError: If a raw file fails verification, a patient's acuity history is
            impossible, a day-0 sample has no clinical row, or a patient has two
            day-0 samples.
    """
    spec = load_input_map(input_map)
    clinical_path, npx_path, assays_path = verified_inputs(
        manifest, [spec.files["clinical"], spec.files["npx"], spec.files["assays"]]
    )
    alias_table = load_aliases(aliases)
    windows = [window.acuity_column for window in spec.windows]
    columns = [
        spec.clinical["id_column"],
        spec.clinical["covid_column"],
        spec.clinical["age_band_column"],
        spec.clinical["acuity_max_column"],
        *windows,
    ]
    clinical = pd.read_excel(clinical_path, sheet_name=spec.clinical["sheet"], usecols=columns)
    clinical.insert(0, "sampleID", _sample_ids(clinical[spec.clinical["id_column"]], "clinical"))
    if clinical["sampleID"].duplicated().any():
        raise ValueError("clinical metadata repeats a Public ID")
    npx = pd.read_excel(npx_path, sheet_name=str(spec.npx["sheet"]))
    days = npx[str(spec.npx["day_column"])]
    subjects = _label_subjects(npx[str(spec.npx["id_column"])], days)
    day0 = npx[pd.to_numeric(days, errors="coerce") == spec.npx["sample_day"]].copy()
    day0.insert(0, "sampleID", subjects[day0.index])
    if day0["sampleID"].duplicated().any():
        raise ValueError("a patient has more than one day-0 Olink sample")
    unknown = sorted(set(day0["sampleID"]) - set(clinical["sampleID"]))
    if unknown:
        raise ValueError(f"day-0 Olink samples without clinical metadata: {unknown}")

    kept = clinical[clinical["sampleID"].isin(day0["sampleID"])].reset_index(drop=True)
    left_out = clinical.loc[~clinical["sampleID"].isin(day0["sampleID"]), "sampleID"]
    exclusions = pd.DataFrame({"sampleID": left_out.to_numpy(), "reason": NO_DAY0_REASON})
    exclusions = exclusions.sort_values("sampleID", ignore_index=True)

    bands = pd.to_numeric(kept[spec.clinical["age_band_column"]], errors="raise")
    if not bands.isin(list(spec.age_band_midpoints)).all():
        raise ValueError(f"Age cat must be one of {sorted(spec.age_band_midpoints)}")
    bands = bands.astype(int)
    outcome = _outcomes(kept, spec)
    identity = pd.DataFrame(
        {
            "sampleID": kept["sampleID"],
            "age": bands.map(spec.age_band_midpoints).astype(float),
            "age_band": bands.map(spec.age_band_labels),
            "time": outcome["time"],
            "event": outcome["event"],
            "covid": pd.to_numeric(kept[spec.clinical["covid_column"]], errors="raise").astype(int),
        }
    )

    assay_table = pd.read_excel(
        assays_path,
        sheet_name=str(spec.assays["sheet"]),
        header=cast(int, spec.assays["header_row"]),
    )
    symbols = _symbols(assay_table, spec, alias_table)
    olink_ids = [column for column in day0.columns if column in symbols.index]
    stray = [c for c in day0.columns if c not in olink_ids and c not in ("sampleID",)]
    stray = [c for c in stray if c not in (spec.npx["id_column"], spec.npx["day_column"])]
    if stray or set(olink_ids) != set(symbols.index):
        raise ValueError("Olink NPX columns and assay table OlinkIDs differ")
    values = day0.set_index("sampleID")[olink_ids].astype(float)
    values.columns = pd.Index([symbols[oid] for oid in olink_ids])
    proteins = values.T.groupby(level=0).mean().T
    proteins = proteins.reindex(index=kept["sampleID"])[sorted(proteins.columns)]
    proteins = proteins.reset_index(drop=True)
    return MghCohort(
        clock_inputs=pd.concat([identity.reset_index(drop=True), proteins], axis=1),
        exclusions=exclusions,
    )


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a table to Parquet and check that reading it back gives the same table."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=False, compression="zstd")
    payload = buffer.getvalue()
    reopened = pd.read_parquet(io.BytesIO(payload), engine="pyarrow")
    try:
        pd.testing.assert_frame_equal(reopened, frame, check_dtype=True)
    except AssertionError as error:
        raise ValueError(f"clock-input Parquet round trip changed the table: {error}") from None
    return payload


def write_cohort(cohort: MghCohort, clock_inputs: Path, exclusions: Path) -> None:
    """Publish the clock-input Parquet and the exclusions CSV in one transaction."""
    frame = cohort.clock_inputs
    if list(frame.columns[: len(IDENTITY_COLUMNS)]) != list(IDENTITY_COLUMNS):
        raise ValueError(f"clock inputs must start with {list(IDENTITY_COLUMNS)}")
    if frame["sampleID"].duplicated().any():
        raise ValueError("clock inputs repeat a sampleID")
    publish_bytes(
        {
            resolved_destination(clock_inputs): _parquet_bytes(frame),
            resolved_destination(exclusions): dataframe_csv_bytes(
                cohort.exclusions,
                index=False,
                expected_columns=EXCLUSION_COLUMNS,
                unique_keys=("sampleID",),
            ),
        }
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Build the MGH COVID-19 cohort's clock inputs from manifest-verified raw files."""
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-map", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--clock-inputs", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        cohort = build_cohort(args.manifest, args.input_map, args.aliases)
        args.clock_inputs.parent.mkdir(parents=True, exist_ok=True)
        args.exclusions.parent.mkdir(parents=True, exist_ok=True)
        write_cohort(cohort, args.clock_inputs, args.exclusions)
        frame = cohort.clock_inputs
        logger.info(
            "MGH_COVID19: {} patients, {} deaths, {} proteins; {} excluded",
            len(frame),
            int(frame["event"].sum()),
            frame.shape[1] - len(IDENTITY_COLUMNS),
            len(cohort.exclusions),
        )


if __name__ == "__main__":
    main()
