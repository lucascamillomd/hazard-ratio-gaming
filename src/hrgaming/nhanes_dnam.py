"""NHANES 1999-2002 whole-blood DNA-methylation clock cohort (NHANES_DNAM).

The cohort's clock scores are NCHS's precomputed values from the public-use file
``dnmepi.sas7bdat``, and the pipeline never scores them with pyaging. The clocks and
their source columns come from the ``precomputed`` section of the clock contract
(``config/analysis/pyaging.yaml``). The cohort's own files come from
``config/schemas/nhanes_dnam_inputs.yaml`` (:func:`load_input_map`). The Linked
Mortality File layout and its time, event, and linkage fields come from the NHANES
map (:func:`hrgaming.nhanes.load_input_map`), so both NHANES builders read the LMF
the same way.

A participant enters the analysis table when every declared clock score is
present, its SEQN is in the cycle's DEMO file, it is eligible for mortality linkage
(LMF ELIGSTAT 1), and it is followed for more than zero months. ``time`` is
PERMTH_EXM, or PERMTH_INT when only PERMTH_EXM is missing (``time_origin``
``interview``), and ``event`` is all-cause MORTSTAT. :func:`attrition_by_age_band`
counts each step, and :func:`missingness_by_step` counts every source variable's
missing values at each step, so every exclusion is recorded. The analysis is
unweighted, and the build reads the subsample weight WTDN4YR only for the
missingness ledger.

Run as ``python -m hrgaming.nhanes_dnam``; the Snakemake rule
``build_nhanes_dnam_cohort`` calls it.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from hrgaming.acquisition import verified_inputs
from hrgaming.configuration import PyagingConfig, _load_yaml_root, load_analysis
from hrgaming.data_contracts import load_dataset_schema
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.nhanes import ATTRITION_COLUMNS, Survival, read_lmf, read_xpt
from hrgaming.nhanes import load_input_map as load_nhanes_input_map
from hrgaming.paths import ROOT
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.score_contracts import TIME_ORIGIN_COLUMNS, TIME_ORIGINS

DATASET = "NHANES_DNAM"
LMF_ELIGIBILITY_CODES = MappingProxyType(
    {
        1.0: "eligible for mortality linkage",
        2.0: "under age 18, not available for public release",
        3.0: "ineligible for mortality linkage",
    }
)
"""ELIGSTAT codes of the NCHS public-use Linked Mortality File. Validation rejects others."""
INPUT_MAP_PATH = ROOT / "config/schemas/nhanes_dnam_inputs.yaml"
SCHEMA_PATH = ROOT / "config/schemas/NHANES_DNAM.schema.yaml"
"""Registry schema that fixes the analysis table's columns and requires all four scores."""
# Respondent identity, covariates, and outcome, then the clock scores.
IDENTITY_COLUMNS: tuple[str, ...] = ("sampleID", "wave_year", "age", "female", "time", "event")
# Each step but the last keeps the participants remaining after it. The last line,
# follow_up_from_interview, is not an exclusion: it counts the final participants
# (positive_follow_up) whose time counts from the interview.
ATTRITION_STEPS: tuple[str, ...] = (
    "source_rows",
    "clocks_present",
    "demographics_linked",
    "mortality_linked",
    "follow_up_present",
    "positive_follow_up",
    "follow_up_from_interview",
)
MISSINGNESS_COLUMNS: tuple[str, ...] = (
    "dataset",
    "step",
    "variable",
    "n_rows",
    "n_missing",
    "n_missing_zero_weight",
)
# The age band of a participant whose SEQN is in no DEMO file.
UNLINKED_AGE_BAND = "unlinked"
# DEMO RIAGENDR: 1 male, 2 female.
_SEX_TO_FEMALE: Mapping[int, int] = MappingProxyType({1: 0, 2: 1})
_LMF_ID = "SEQN"


@dataclass(frozen=True)
class InputMap:
    """The validated NHANES_DNAM source map (``config/schemas/nhanes_dnam_inputs.yaml``)."""

    source_file: str
    identifier: str
    weight: str
    age_variable: str
    sex_variable: str
    demographics: Mapping[int, str]
    mortality_files: Mapping[int, str]
    attrition_age_bands: tuple[int, ...]

    @property
    def wave_years(self) -> tuple[int, ...]:
        """Return the cycles in declared order."""
        return tuple(self.demographics)

    def raw_files(self) -> tuple[str, ...]:
        """Return every raw file the build reads, relative to ``data/raw/NHANES_DNAM``."""
        return (
            self.source_file,
            *(f"{stem}.xpt" for stem in self.demographics.values()),
            *self.mortality_files.values(),
        )


def _keys(mapping: object, required: set[str], context: str) -> dict:
    if not isinstance(mapping, dict) or set(mapping) != required:
        raise ValueError(f"{context} must be a mapping with exactly the keys {sorted(required)}")
    return mapping


def _string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _waves(value: object, context: str) -> dict[int, str]:
    if (
        not isinstance(value, dict)
        or not value
        or any(type(year) is not int for year in value)
        or list(value) != sorted(value)
    ):
        raise ValueError(f"{context} must map increasing integer cycle years to file names")
    return {year: _string(name, f"{context}.{year}") for year, name in value.items()}


def load_input_map(path: Path = INPUT_MAP_PATH) -> InputMap:
    """Load and validate the NHANES_DNAM source map.

    Raises:
        ValueError: If a key is missing or unknown, a name is empty, the DEMO and
            mortality files do not name the same cycles, or the age bands are not
            increasing integers.
    """
    document = _load_yaml_root(Path(path))
    root = _keys(
        document,
        {"schema_version", "source", "demographics", "mortality_files", "attrition_age_bands"},
        str(path),
    )
    if root["schema_version"] != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    source = _keys(root["source"], {"file", "identifier", "weight"}, "source")
    demographics = _keys(
        root["demographics"], {"age_variable", "sex_variable", "files"}, "demographics"
    )
    demo_files = _waves(demographics["files"], "demographics.files")
    mortality_files = _waves(root["mortality_files"], "mortality_files")
    if list(demo_files) != list(mortality_files):
        raise ValueError("demographics.files and mortality_files must name the same cycles")
    bands = root["attrition_age_bands"]
    if (
        not isinstance(bands, list)
        or not bands
        or any(type(edge) is not int for edge in bands)
        or bands != sorted(set(bands))
    ):
        raise ValueError("attrition_age_bands must be increasing integers")
    return InputMap(
        source_file=_string(source["file"], "source.file"),
        identifier=_string(source["identifier"], "source.identifier"),
        weight=_string(source["weight"], "source.weight"),
        age_variable=_string(demographics["age_variable"], "demographics.age_variable"),
        sex_variable=_string(demographics["sex_variable"], "demographics.sex_variable"),
        demographics=MappingProxyType(demo_files),
        mortality_files=MappingProxyType(mortality_files),
        attrition_age_bands=tuple(bands),
    )


def clock_columns(pyaging: PyagingConfig) -> Mapping[str, str]:
    """Return each NHANES_DNAM clock id mapped to its dnmepi column, in clock order.

    Raises:
        ValueError: If the clock contract declares no precomputed NHANES_DNAM scores.
    """
    if DATASET not in pyaging.precomputed:
        raise ValueError(f"the clock contract declares no precomputed {DATASET} scores")
    return pyaging.precomputed[DATASET].columns


def read_dnam(path: Path, input_map: InputMap, columns: Sequence[str]) -> pd.DataFrame:
    """Read ``dnmepi.sas7bdat`` with pandas and check its identifier and weight.

    Returns:
        pd.DataFrame: ``SEQN`` (int64), the weight, and ``columns`` as floats, in
        file order.

    Raises:
        ValueError: If a needed column is absent, SEQN is missing, non-integral, or
            repeated, or a weight is missing, infinite, or negative.
    """
    frame = pd.read_sas(path, format="sas7bdat")
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{path}: not a SAS data set")
    needed = [input_map.identifier, input_map.weight, *columns]
    missing = sorted(set(needed) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")
    seqn = frame[input_map.identifier].to_numpy(dtype=float)
    if np.isnan(seqn).any() or not np.equal(seqn, np.round(seqn)).all():
        raise ValueError(f"{path}: {input_map.identifier} must be integral and present")
    result = pd.DataFrame({_LMF_ID: seqn.astype("int64")})
    if result[_LMF_ID].duplicated().any():
        raise ValueError(f"{path}: duplicate {input_map.identifier}")
    weight = frame[input_map.weight].to_numpy(dtype=float)
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(f"{path}: {input_map.weight} must be finite and non-negative")
    result[input_map.weight] = weight
    for column in columns:
        result[column] = frame[column].to_numpy(dtype=float)
    return result


def read_demographics(directory: Path, input_map: InputMap) -> Mapping[int, pd.DataFrame]:
    """Read each cycle's DEMO file (:func:`hrgaming.nhanes.read_xpt`), indexed by SEQN.

    Returns:
        Mapping[int, pd.DataFrame]: One frame per cycle holding the age and sex variables.
    """
    columns = [input_map.age_variable, input_map.sex_variable]
    frames = {}
    for wave, stem in input_map.demographics.items():
        demo = read_xpt(Path(directory) / f"{stem}.xpt").set_index(_LMF_ID)
        missing = sorted(set(columns) - set(demo.columns))
        if missing:
            raise ValueError(f"{stem}.xpt lacks {missing}")
        frames[wave] = demo.loc[:, columns]
    return MappingProxyType(frames)


def read_mortality(directory: Path, input_map: InputMap, survival: Survival) -> pd.DataFrame:
    """Read each cycle's Linked Mortality File (:func:`hrgaming.nhanes.read_lmf`).

    Returns:
        pd.DataFrame: ``wave_year`` followed by the LMF layout fields.
    """
    frames = []
    for wave, name in input_map.mortality_files.items():
        frame = read_lmf(Path(directory) / name, survival.layout)
        frame.insert(0, "wave_year", wave)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _mortality(mortality: pd.DataFrame, survival: Survival) -> pd.DataFrame:
    """Return ``wave_year, SEQN, linkage, event, time, interview_time`` after checking codes."""
    roles = {
        "linkage": survival.linkage_column,
        "event": survival.event_column,
        "time": survival.time_column,
        "interview_time": survival.interview_time_column,
    }
    missing = sorted({"wave_year", _LMF_ID, *roles.values()} - set(mortality.columns))
    if missing:
        raise ValueError(f"{DATASET}: mortality records lack {missing}")
    frame = pd.DataFrame(
        {
            "wave_year": mortality["wave_year"].astype("int64"),
            _LMF_ID: mortality[_LMF_ID].astype("int64"),
            **{role: mortality[column].astype("float64") for role, column in roles.items()},
        }
    )
    if frame.duplicated(["wave_year", _LMF_ID]).any():
        raise ValueError(f"{DATASET}: duplicate SEQN in the Linked Mortality Files")
    if not frame["event"].dropna().isin([0.0, 1.0]).all():
        raise ValueError(f"{DATASET}: {survival.event_column} must be 0, 1, or missing")
    if not frame["linkage"].isin(list(LMF_ELIGIBILITY_CODES)).all():
        raise ValueError(
            f"{DATASET}: {survival.linkage_column} must be one of the declared codes "
            f"{sorted(LMF_ELIGIBILITY_CODES)}"
        )
    linked = frame["linkage"].eq(survival.linked_code)
    if frame.loc[linked, "event"].isna().any():
        raise ValueError(f"{DATASET}: a linkage-eligible record has no {survival.event_column}")
    for role in ("time", "interview_time"):
        if frame[role].lt(0).any():
            raise ValueError(f"{DATASET}: {roles[role]} must not be negative")
    return frame


def _female(values: pd.Series) -> pd.Series:
    """Map DEMO RIAGENDR (1 male, 2 female) to ``female`` (0 male, 1 female); NaN stays NaN."""
    observed = values.dropna()
    if not observed.isin(list(_SEX_TO_FEMALE)).all():
        raise ValueError(f"{DATASET}: DEMO sex must be 1 (male) or 2 (female)")
    return values.map(lambda code: np.nan if pd.isna(code) else float(_SEX_TO_FEMALE[int(code)]))


def candidates(
    dnam: pd.DataFrame,
    demographics: Mapping[int, pd.DataFrame],
    mortality: pd.DataFrame,
    input_map: InputMap,
    survival: Survival,
    columns: Mapping[str, str],
) -> pd.DataFrame:
    """Return every dnmepi row with its cycle, demographics, outcome, and step flags.

    Args:
        dnam: :func:`read_dnam` output.
        demographics: :func:`read_demographics` output.
        mortality: :func:`read_mortality` output.
        input_map: The cohort's source map.
        survival: The NHANES map's Linked Mortality File fields.
        columns: Clock id to dnmepi column (:func:`clock_columns`).

    Returns:
        pd.DataFrame: One row per dnmepi row in file order, with the clock ids as
        score columns, ``wave_year`` (missing when no DEMO file holds the SEQN),
        ``age``, ``female``, the LMF roles, ``time_origin``, and one Boolean column
        per :data:`ATTRITION_STEPS` entry.

    Raises:
        ValueError: If a SEQN is in two DEMO files, demographic codes are undeclared,
            or a participant reaching the mortality step has no LMF record.
    """
    frame = dnam.rename(columns={column: clock for clock, column in columns.items()})
    seqn = frame[_LMF_ID]
    frame["wave_year"] = pd.array([pd.NA] * len(frame), dtype="Int64")
    frame["age"] = np.nan
    frame["sex"] = np.nan
    for wave, demo in demographics.items():
        in_wave = seqn.isin(demo.index).to_numpy()
        if frame.loc[in_wave, "wave_year"].notna().any():
            raise ValueError(f"{DATASET}: a SEQN is in more than one DEMO file")
        matched = demo.loc[seqn[in_wave].to_numpy()]
        frame.loc[in_wave, "wave_year"] = wave
        frame.loc[in_wave, "age"] = matched[input_map.age_variable].to_numpy(dtype=float)
        frame.loc[in_wave, "sex"] = matched[input_map.sex_variable].to_numpy(dtype=float)
    frame["female"] = _female(frame["sex"])
    outcome = _mortality(mortality, survival).assign(lmf_record=True)
    outcome["wave_year"] = outcome["wave_year"].astype("Int64")
    frame = frame.merge(outcome, on=["wave_year", _LMF_ID], how="left", validate="one_to_one")
    frame["lmf_record"] = frame["lmf_record"].astype("boolean").fillna(False).astype(bool)

    frame["source_rows"] = True
    scores = frame.loc[:, list(columns)].to_numpy(dtype=float)
    if np.isinf(scores).any():
        raise ValueError(f"{DATASET}: a clock score is infinite; scores must be finite or missing")
    frame["clocks_present"] = frame.loc[:, list(columns)].notna().all(axis=1)
    frame["demographics_linked"] = frame["clocks_present"] & frame["wave_year"].notna().to_numpy(
        dtype=bool
    )
    unrecorded = frame["demographics_linked"] & ~frame["lmf_record"]
    if unrecorded.any():
        raise ValueError(
            f"{DATASET}: SEQN {frame.loc[unrecorded, _LMF_ID].tolist()[:5]} have no record "
            "in the Linked Mortality Files"
        )
    frame["mortality_linked"] = frame["demographics_linked"] & frame["linkage"].eq(
        survival.linked_code
    )
    # Follow-up counts from the examination; without an examination time it counts
    # from the household interview, as for NHANES IV.
    frame["examination_time"] = frame["time"]
    from_interview = frame["time"].isna() & frame["interview_time"].notna()
    frame["time_origin"] = np.where(
        from_interview, TIME_ORIGINS[1], np.where(frame["time"].notna(), TIME_ORIGINS[0], "")
    )
    frame["time"] = frame["time"].where(~from_interview, frame["interview_time"])
    frame["follow_up_present"] = frame["mortality_linked"] & frame["time"].notna()
    frame["positive_follow_up"] = frame["follow_up_present"] & frame["time"].gt(0)
    frame["follow_up_from_interview"] = frame["positive_follow_up"] & from_interview
    return frame


def _whole(values: pd.Series, name: str) -> pd.Series:
    numeric = values.to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.round(numeric)).all():
        raise ValueError(f"{DATASET}: {name} must be whole numbers for every participant")
    return pd.Series(numeric.astype("int64"), index=values.index)


def build_cohort(
    frame: pd.DataFrame, columns: Mapping[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the analysis table and its follow-up origins from :func:`candidates` rows.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: :data:`IDENTITY_COLUMNS` then the clock
        scores, one row per retained participant sorted by ``wave_year`` and SEQN,
        and the matching ``sampleID, time_origin`` table.

    Raises:
        ValueError: If age, sex, time, or event is not a whole number, or a
            follow-up origin is outside :data:`hrgaming.score_contracts.TIME_ORIGINS`.
    """
    eligible = frame.loc[frame["positive_follow_up"]]
    order = np.lexsort(
        (eligible[_LMF_ID].to_numpy(), eligible["wave_year"].to_numpy(dtype="int64"))
    )
    eligible = eligible.iloc[order].reset_index(drop=True)
    wave = eligible["wave_year"].astype("int64")
    sample_id = wave.astype(str) + "_" + eligible[_LMF_ID].astype(str)
    table = pd.DataFrame(
        {
            "sampleID": sample_id,
            "wave_year": wave,
            "age": _whole(eligible["age"], "age"),
            "female": _whole(eligible["female"], "female"),
            "time": _whole(eligible["time"], "time"),
            "event": _whole(eligible["event"], "event"),
            **{clock: eligible[clock].astype(float) for clock in columns},
        }
    )
    origins = pd.DataFrame(
        {"sampleID": sample_id, "time_origin": eligible["time_origin"].astype(str)}
    )
    unknown = sorted(set(origins["time_origin"]) - set(TIME_ORIGINS))
    if unknown:
        raise ValueError(f"{DATASET}: time_origin outside {list(TIME_ORIGINS)}: {unknown}")
    return table, origins


def _age_band(age: pd.Series, edges: Sequence[int]) -> pd.Series:
    labels = [f"<{edges[0]}"]
    labels += [f"{low}-{high - 1}" for low, high in pairwise(edges)]
    labels.append(f"{edges[-1]}+")
    bins = [-math.inf, *edges, math.inf]
    banded = pd.cut(age, bins=bins, right=False, labels=labels)
    return pd.Series(banded.astype(str), index=age.index).where(age.notna(), UNLINKED_AGE_BAND)


def age_band_labels(edges: Sequence[int]) -> tuple[str, ...]:
    """Return every age band of the attrition ledger, the unlinked band last."""
    labels = [f"<{edges[0]}"]
    labels += [f"{low}-{high - 1}" for low, high in pairwise(edges)]
    labels.append(f"{edges[-1]}+")
    return (*labels, UNLINKED_AGE_BAND)


def attrition_by_age_band(frame: pd.DataFrame, input_map: InputMap) -> pd.DataFrame:
    """Count participants and deaths remaining after each step, by age band.

    Returns:
        pd.DataFrame: :data:`hrgaming.nhanes.ATTRITION_COLUMNS`, one row per step
        and age band (every band, including empty ones and ``unlinked`` for a SEQN
        in no DEMO file). ``events`` counts all-cause deaths (LMF MORTSTAT 1).
    """
    bands = _age_band(frame["age"], input_map.attrition_age_bands)
    death = frame["event"].eq(1)
    rows = []
    for step in ATTRITION_STEPS:
        kept = frame[step]
        for band in age_band_labels(input_map.attrition_age_bands):
            in_band = kept & bands.eq(band)
            rows.append((DATASET, step, band, int(in_band.sum()), int((in_band & death).sum())))
    return pd.DataFrame(rows, columns=pd.Index(ATTRITION_COLUMNS))


def missingness_by_step(
    frame: pd.DataFrame, input_map: InputMap, survival: Survival, columns: Mapping[str, str]
) -> pd.DataFrame:
    """Count each source variable's missing values among the participants of each step.

    The variables are the dnmepi clock columns, the DEMO age and sex, and the LMF
    linkage, event, examination-time, and interview-time fields; a value is
    missing when the source holds none or the participant has no record there.
    ``n_missing_zero_weight`` counts the missing values whose dnmepi weight is 0
    (an eligible participant without DNA-methylation data).

    Returns:
        pd.DataFrame: :data:`MISSINGNESS_COLUMNS`, one row per exclusion step and
        variable.
    """
    variables = {
        **{column: frame[clock] for clock, column in columns.items()},
        input_map.age_variable: frame["age"],
        input_map.sex_variable: frame["sex"],
        survival.linkage_column: frame["linkage"],
        survival.event_column: frame["event"],
        survival.time_column: frame["examination_time"],
        survival.interview_time_column: frame["interview_time"],
    }
    zero_weight = frame[input_map.weight].eq(0)
    rows = []
    for step in ATTRITION_STEPS[:-1]:
        kept = frame[step]
        for name, values in variables.items():
            missing = kept & values.isna()
            rows.append(
                (
                    DATASET,
                    step,
                    name,
                    int(kept.sum()),
                    int(missing.sum()),
                    int((missing & zero_weight).sum()),
                )
            )
    return pd.DataFrame(rows, columns=pd.Index(MISSINGNESS_COLUMNS))


def _has_schema_dtype(column: pd.Series, primitive_type: str) -> bool:
    """Return whether a column's dtype is exactly the schema's type.

    ``integer`` needs a dense NumPy integer dtype, ``number`` a dense real floating dtype, and
    ``string`` text values; a Boolean, complex or object column never passes as a number.
    """
    dtype = column.dtype
    # Sparse and pandas extension dtypes are not np.dtype instances, so they never pass.
    dense = isinstance(dtype, np.dtype)
    if primitive_type == "integer":
        return dense and dtype.kind in "iu"
    if primitive_type == "number":
        return dense and dtype.kind == "f"
    if primitive_type == "string":
        return bool(column.map(lambda value: isinstance(value, str)).all())
    return False


def write_cohort(
    table: pd.DataFrame,
    origins: pd.DataFrame,
    attrition: pd.DataFrame,
    missingness: pd.DataFrame,
    destinations: Mapping[str, Path],
) -> None:
    """Publish the table, follow-up origins, attrition, and missingness in one transaction.

    Args:
        table: :func:`build_cohort` analysis table.
        origins: :func:`build_cohort` follow-up origins, in the table's row order.
        attrition: :func:`attrition_by_age_band` ledger.
        missingness: :func:`missingness_by_step` ledger.
        destinations: Paths keyed ``table``, ``time_origin``, ``attrition``, and
            ``missingness``.

    Raises:
        ValueError: If the table's leading columns differ from
            :data:`IDENTITY_COLUMNS` or the origins do not follow its rows.
    """
    fields = load_dataset_schema(SCHEMA_PATH).fields
    declared = [field.name for field in fields]
    if list(table.columns) != declared:
        raise ValueError(
            f"the {DATASET} table must hold exactly its registry schema's columns {declared}"
        )
    for field in fields:
        if not _has_schema_dtype(table[field.name], field.primitive_type):
            raise ValueError(
                f"{DATASET} column {field.name} must have the schema's {field.primitive_type} "
                f"dtype, not {table[field.name].dtype}"
            )
    scores = table.loc[:, declared[len(IDENTITY_COLUMNS) :]].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"every {DATASET} row must hold all of its declared clock scores")
    if not table["sampleID"].equals(origins["sampleID"]):
        raise ValueError(f"the {DATASET} follow-up origins must follow the table's rows")
    publish_bytes(
        {
            resolved_destination(destinations["table"]): dataframe_csv_bytes(
                table, index=False, expected_columns=tuple(table.columns), unique_keys=("sampleID",)
            ),
            resolved_destination(destinations["time_origin"]): dataframe_csv_bytes(
                origins,
                index=False,
                expected_columns=TIME_ORIGIN_COLUMNS,
                unique_keys=("sampleID",),
            ),
            resolved_destination(destinations["attrition"]): dataframe_csv_bytes(
                attrition,
                index=False,
                expected_columns=ATTRITION_COLUMNS,
                unique_keys=("dataset", "step", "age_band"),
            ),
            resolved_destination(destinations["missingness"]): dataframe_csv_bytes(
                missingness,
                index=False,
                expected_columns=MISSINGNESS_COLUMNS,
                unique_keys=("dataset", "step", "variable"),
            ),
        }
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Build the NHANES_DNAM analysis table from manifest-verified raw files."""
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-map", type=Path, required=True)
    parser.add_argument("--lmf-map", type=Path, required=True, help="NHANES map (survival)")
    parser.add_argument("--analysis", type=Path, required=True)
    for role in ("table", "time-origin", "attrition", "missingness"):
        parser.add_argument(f"--{role}", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        input_map = load_input_map(args.input_map)
        survival = load_nhanes_input_map(args.lmf_map).survival
        columns = clock_columns(load_analysis(args.analysis).pyaging)
        source, *_ = verified_inputs(args.manifest, input_map.raw_files())
        raw = args.manifest.parent
        dnam = read_dnam(source, input_map, tuple(columns.values()))
        frame = candidates(
            dnam,
            read_demographics(raw, input_map),
            read_mortality(raw, input_map, survival),
            input_map,
            survival,
            columns,
        )
        table, origins = build_cohort(frame, columns)
        attrition = attrition_by_age_band(frame, input_map)
        missingness = missingness_by_step(frame, input_map, survival, columns)
        destinations = {
            "table": args.table,
            "time_origin": args.time_origin,
            "attrition": args.attrition,
            "missingness": args.missingness,
        }
        for path in destinations.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        write_cohort(table, origins, attrition, missingness, destinations)
        for step in ATTRITION_STEPS:
            logger.info("{} {}: {} participants", DATASET, step, int(frame[step].sum()))
        logger.info(
            "{}: {} participants, {} deaths, ages {}-{}, {} timed from the interview; {}",
            DATASET,
            len(table),
            int(table["event"].sum()),
            int(table["age"].min()),
            int(table["age"].max()),
            int(origins["time_origin"].eq(TIME_ORIGINS[1]).sum()),
            survival.release,
        )


if __name__ == "__main__":
    main()
