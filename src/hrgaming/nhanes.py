"""NHANES III and IV clock-input tables for pyaging.

Each cohort table has one row per eligible respondent with ``sampleID``
(``{wave_year}_{SEQN}``), ``wave_year``, ``age``, ``female``, ``time`` (months),
``event`` (0/1), ``time_origin`` (``examination`` or ``interview``, not a clock
feature), and every pyaging clinical feature its clocks consume, named by
the pyaging feature name and in pyaging 0.5.7 registry units. Missing values stay
missing, and pyaging fills them when it scores the table.

The map ``config/schemas/nhanes_linage2_inputs.yaml`` (:func:`load_input_map`)
declares every source and its unit factor once. BioAge's ``NHANES3`` and
``NHANES4`` tables (read with ``pyreadr``) supply identifiers, age, sex, and the
PhenoAge, KDM, and HD inputs; CDC NHANES 1999-2010 XPT files supply the
LinAge2-only inputs. ``time`` and ``event`` are all-cause mortality from the NCHS
public-use Linked Mortality Files (:func:`read_lmf`, at the fixed-width positions
the map declares), joined on SEQN within each wave. The module reads no BioAge
mortality column. ``time`` is PERMTH_EXM, or PERMTH_INT when only
PERMTH_EXM is missing. A respondent is eligible when aged at least
``minimum_age``, examined, eligible for mortality linkage, and followed for more
than zero months; :func:`attrition_by_age_band` counts each step.

Run as ``python -m hrgaming.nhanes``; the Snakemake rule ``build_nhanes_cohort``
calls it.
"""

from __future__ import annotations

import argparse
import importlib
import io
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
import pandas as pd
import yaml

from hrgaming.acquisition import verified_inputs
from hrgaming.analysis_frames import cohort_clocks
from hrgaming.configuration import PyagingConfig, load_analysis
from hrgaming.io import dataframe_csv_bytes, publish_bytes, resolved_destination
from hrgaming.paths import ROOT
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.score_contracts import TIME_ORIGINS

NHANES_DATASETS: tuple[str, ...] = ("NHANES_III", "NHANES_IV")
INPUT_MAP_PATH = ROOT / "config/schemas/nhanes_linage2_inputs.yaml"
# Respondent identity, covariates, and outcome; never clock features. ``time_origin``
# says whether ``time`` counts from the examination or, failing that, the interview.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "sampleID",
    "wave_year",
    "age",
    "female",
    "time",
    "event",
    "time_origin",
)
# Each step but the last keeps the respondents remaining after it. The last line,
# follow_up_from_interview, is not an exclusion: it counts the final respondents
# (positive_follow_up) whose time counts from the interview.
ATTRITION_STEPS: tuple[str, ...] = (
    "source_waves",
    "minimum_age",
    "examined",
    "mortality_linked",
    "examination_follow_up",
    "positive_follow_up",
    "follow_up_from_interview",
)
ATTRITION_COLUMNS: tuple[str, ...] = ("dataset", "step", "age_band", "n", "events")

# BioAge's own identifier and survey-year columns.
_BIOAGE_SAMPLE_ID = "sampleID"
_BIOAGE_YEAR = "year"

# The respondent identifier NCHS publishes in every NHANES Linked Mortality File.
_LMF_ID = "SEQN"

# pandas reads an XPT zero as an IBM-float underflow (about 5.4e-79); read_xpt sets
# values below this tolerance to exactly zero.
_XPT_ZERO_TOLERANCE = 1e-70

# BioAge ``gender``: 1 male, 2 female; pyaging ``female``: 1 female, 0 male.
BIOAGE_GENDER_TO_FEMALE: Mapping[int, float] = MappingProxyType({1: 0.0, 2: 1.0})


def female_from_gender(values: pd.Series) -> pd.Series:
    """Map BioAge ``gender`` (1 male, 2 female) to pyaging ``female`` (1 female, 0 male)."""
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    if numeric.isna().any() or not numeric.isin(list(BIOAGE_GENDER_TO_FEMALE)).all():
        raise ValueError("BioAge gender must be 1 (male) or 2 (female) for every respondent")
    return numeric.map(lambda code: BIOAGE_GENDER_TO_FEMALE[int(code)])


def cdc_blood_pressure_average(readings: pd.DataFrame) -> pd.Series:
    """Average repeated blood-pressure readings as CDC computes BPXSAR and BPXDAR.

    When a respondent has more than one reading, the function drops the first
    available one and averages the rest, excluding zeros. The average is 0 when
    every remaining reading is 0, and missing when the respondent has no reading.

    Args:
        readings: Readings in measurement order (for example ``BPXDI1`` to ``BPXDI4``).
    """
    values = readings.to_numpy(dtype=float)
    available = ~np.isnan(values)
    count = available.sum(axis=1)
    kept = available.copy()
    several = np.flatnonzero(count > 1)
    kept[several, np.argmax(available[several], axis=1)] = False
    positive = kept & (np.nan_to_num(values) > 0)
    total = np.where(positive, values, 0.0).sum(axis=1)
    positives = positive.sum(axis=1)
    average = np.where(positives > 0, total / np.maximum(positives, 1), 0.0)
    return pd.Series(np.where(count > 0, average, np.nan), index=readings.index)


_RECODES: Mapping[str, Callable[[pd.Series], pd.Series]] = MappingProxyType(
    {"bioage_gender": female_from_gender}
)
_DERIVATIONS: Mapping[str, Callable[[pd.DataFrame], pd.Series]] = MappingProxyType(
    {"cdc_blood_pressure_average": cdc_blood_pressure_average}
)


@dataclass(frozen=True)
class BioAgeSource:
    """One BioAge column, multiplied by ``factor`` after an optional named recode."""

    column: str
    factor: float
    recode: str | None


@dataclass(frozen=True)
class XptSource:
    """One cycle's XPT variable, or a named derivation from several variables."""

    file: str
    factor: float
    variable: str | None
    variables: tuple[str, ...]
    derive: str | None

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the XPT variables this source reads."""
        return (self.variable,) if self.variable is not None else self.variables


@dataclass(frozen=True)
class FeatureSource:
    """Where one pyaging feature comes from: a BioAge column or per-cycle XPT files."""

    unit: str
    bioage: BioAgeSource | None
    cycles: Mapping[int, XptSource | None]
    description: str | None

    @property
    def has_source(self) -> bool:
        """Return whether any cohort can read this feature."""
        return self.bioage is not None or any(source is not None for source in self.cycles.values())


@dataclass(frozen=True)
class Examination:
    """The examination rule, read from a BioAge examination-file column or a DEMO status code."""

    record_column: str | None
    variable: str | None
    examined_code: int | None
    age_variable: str | None
    sex_variable: str | None
    files: Mapping[int, str]


@dataclass(frozen=True)
class CohortSpec:
    """One NHANES cohort's BioAge table, waves, examination rule, and absent features."""

    bioage_table: str
    bioage_file: str
    wave_years: tuple[int, ...]
    examination: Examination
    absent: tuple[str, ...]

    @property
    def reads_xpt(self) -> bool:
        """Return whether this cohort's examination status comes from CDC files."""
        return self.examination.record_column is None


@dataclass(frozen=True)
class Survival:
    """All-cause mortality from the NCHS public-use Linked Mortality Files.

    ``layout`` maps each LMF field to its 1-based inclusive columns; ``files``
    names each cohort's LMF file per wave year. The time, interview-time, event,
    and linkage columns are LMF fields. The cohort builder uses the interview time
    only when the examination time is missing.
    """

    release: str
    layout_source: str
    layout: Mapping[str, tuple[int, int]]
    files: Mapping[str, Mapping[int, str]]
    time_column: str
    interview_time_column: str
    event_column: str
    linkage_column: str
    linked_code: int


@dataclass(frozen=True)
class InputMap:
    """The validated NHANES clock-input map."""

    pyaging_revision: str
    bioage_repository: str
    bioage_commit: str
    survival: Survival
    cohorts: Mapping[str, CohortSpec]
    minimum_age: int
    attrition_age_bands: tuple[int, ...]
    clock_features: Mapping[str, tuple[str, ...]]
    features: Mapping[str, FeatureSource]

    def xpt_files(self, dataset: str, features: Sequence[str]) -> tuple[str, ...]:
        """Return the XPT file stems ``dataset`` reads for ``features``, sorted."""
        spec = self.cohorts[dataset]
        if not spec.reads_xpt:
            return ()
        files = set(spec.examination.files.values())
        for name in features:
            for source in self.features[name].cycles.values():
                if source is not None:
                    files.add(source.file)
        return tuple(sorted(files))


def _keys(mapping: object, required: set[str], optional: set[str], context: str) -> dict:
    if not isinstance(mapping, dict):
        raise ValueError(f"{context} must be a mapping")
    missing = sorted(required - set(mapping))
    unknown = sorted(set(mapping) - required - optional)
    if missing or unknown:
        raise ValueError(f"{context}: missing keys {missing}, unknown keys {unknown}")
    return mapping


def _string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _factor(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} factor must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{context} factor must be finite and positive")
    return float(value)


def _recode(value: object, factor: float, context: str) -> str | None:
    if value is None:
        return None
    if value not in _RECODES:
        raise ValueError(f"{context}: unknown recode {value!r}")
    if factor != 1.0:
        raise ValueError(f"{context}: a recoded source must have factor 1.0")
    return str(value)


def _names(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{context} must be a list of names")
    if len(set(value)) != len(value):
        raise ValueError(f"{context} repeats a name")
    return tuple(value)


def _xpt_source(value: object, context: str) -> XptSource | None:
    if value is None:
        return None
    entry = _keys(value, {"file", "factor"}, {"variable", "variables", "derive"}, context)
    factor = _factor(entry["factor"], context)
    derive = entry.get("derive")
    if derive is None:
        if "variables" in entry or "variable" not in entry:
            raise ValueError(f"{context}: a plain source names exactly one variable")
        variable, variables = _string(entry["variable"], context), ()
    else:
        if derive not in _DERIVATIONS or "variable" in entry or "variables" not in entry:
            raise ValueError(f"{context}: a derived source names a known derive and its variables")
        variable, variables = None, _names(entry["variables"], context)
    return XptSource(
        file=_string(entry["file"], context),
        factor=factor,
        variable=variable,
        variables=variables,
        derive=derive,
    )


def _feature(name: str, value: object, wave_years: tuple[int, ...]) -> FeatureSource:
    context = f"feature {name}"
    entry = _keys(value, {"unit"}, {"bioage", "cycles", "description"}, context)
    if ("bioage" in entry) == ("cycles" in entry):
        raise ValueError(f"{context} must declare exactly one of bioage or cycles")
    bioage = None
    cycles: dict[int, XptSource | None] = {}
    if "bioage" in entry:
        source = _keys(entry["bioage"], {"column", "factor"}, {"recode"}, context)
        factor = _factor(source["factor"], context)
        bioage = BioAgeSource(
            _string(source["column"], context),
            factor,
            _recode(source.get("recode"), factor, context),
        )
    else:
        if not isinstance(entry["cycles"], dict) or tuple(entry["cycles"]) != wave_years:
            raise ValueError(f"{context} must list every cycle {list(wave_years)} in order")
        cycles = {
            year: _xpt_source(source, f"{context} cycle {year}")
            for year, source in entry["cycles"].items()
        }
    description = entry.get("description")
    return FeatureSource(
        unit=_string(entry["unit"], context),
        bioage=bioage,
        cycles=MappingProxyType(cycles),
        description=None if description is None else _string(description, context),
    )


def _examination(value: object, wave_years: tuple[int, ...], context: str) -> Examination:
    if isinstance(value, dict) and set(value) == {"record_column"}:
        return Examination(
            _string(value["record_column"], context), None, None, None, None, MappingProxyType({})
        )
    entry = _keys(
        value,
        {"variable", "examined_code", "age_variable", "sex_variable", "files"},
        set(),
        context,
    )
    files = entry["files"]
    if not isinstance(files, dict) or tuple(files) != wave_years:
        raise ValueError(f"{context} files must list every cycle {list(wave_years)} in order")
    if isinstance(entry["examined_code"], bool) or not isinstance(entry["examined_code"], int):
        raise ValueError(f"{context} examined_code must be an integer")
    return Examination(
        record_column=None,
        variable=_string(entry["variable"], context),
        examined_code=entry["examined_code"],
        age_variable=_string(entry["age_variable"], context),
        sex_variable=_string(entry["sex_variable"], context),
        files=MappingProxyType({year: _string(stem, context) for year, stem in files.items()}),
    )


def _lmf_layout(value: object) -> Mapping[str, tuple[int, int]]:
    if not isinstance(value, dict) or not value:
        raise ValueError("survival.layout must map LMF fields to [start, end] columns")
    layout: dict[str, tuple[int, int]] = {}
    for name, span in value.items():
        context = f"survival.layout.{name}"
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(column) is not int for column in span)
            or not 1 <= span[0] <= span[1]
        ):
            raise ValueError(f"{context} must be [start, end] with 1 <= start <= end")
        layout[_string(name, context)] = (span[0], span[1])
    spans = sorted(layout.values())
    if any(low[1] >= high[0] for low, high in pairwise(spans)):
        raise ValueError("survival.layout fields overlap")
    return MappingProxyType(layout)


def _survival(value: object, cohorts: Mapping[str, CohortSpec]) -> Survival:
    survival = _keys(
        value,
        {
            "release",
            "layout_source",
            "layout",
            "files",
            "time",
            "interview_time",
            "event",
            "linkage",
        },
        set(),
        "survival",
    )
    time = _keys(survival["time"], {"column", "unit", "description"}, set(), "survival.time")
    interview = _keys(
        survival["interview_time"], {"column", "description"}, set(), "survival.interview_time"
    )
    event = _keys(survival["event"], {"column", "description"}, set(), "survival.event")
    linkage = _keys(survival["linkage"], {"column", "linked_code"}, set(), "survival.linkage")
    if time["unit"] != "months":
        raise ValueError("survival time must be in months")
    if type(linkage["linked_code"]) is not int:
        raise ValueError("survival linkage linked_code must be an integer")
    layout = _lmf_layout(survival["layout"])
    columns = {
        "time": _string(time["column"], "survival.time"),
        "interview_time": _string(interview["column"], "survival.interview_time"),
        "event": _string(event["column"], "survival.event"),
        "linkage": _string(linkage["column"], "survival.linkage"),
    }
    unlaid = sorted({_LMF_ID, *columns.values()} - set(layout))
    if unlaid:
        raise ValueError(f"survival.layout lacks the LMF fields {unlaid}")
    if len(set(columns.values())) != len(columns):
        raise ValueError("survival time, interview_time, event, and linkage name distinct fields")
    documents = _keys(survival["files"], set(cohorts), set(), "survival.files")
    files: dict[str, Mapping[int, str]] = {}
    for dataset, spec in cohorts.items():
        context = f"survival.files.{dataset}"
        entry = documents[dataset]
        if not isinstance(entry, dict) or tuple(entry) != spec.wave_years:
            raise ValueError(f"{context} must list every wave {list(spec.wave_years)} in order")
        files[dataset] = MappingProxyType(
            {year: _string(name, context) for year, name in entry.items()}
        )
    names = [name for waves in files.values() for name in waves.values()]
    if len(set(names)) != len(names):
        raise ValueError("survival.files names one file for two waves")
    return Survival(
        release=_string(survival["release"], "survival.release"),
        layout_source=_string(survival["layout_source"], "survival.layout_source"),
        layout=layout,
        files=MappingProxyType(files),
        time_column=columns["time"],
        interview_time_column=columns["interview_time"],
        event_column=columns["event"],
        linkage_column=columns["linkage"],
        linked_code=linkage["linked_code"],
    )


def load_input_map(path: Path = INPUT_MAP_PATH) -> InputMap:
    """Load and validate the NHANES clock-input map.

    Raises:
        ValueError: If a key is missing or unknown, a source is malformed, a
            feature lacks a source without being listed absent, or a feature
            listed absent has a source.
    """
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    root = _keys(
        document,
        {
            "schema_version",
            "pyaging_revision",
            "bioage",
            "survival",
            "cohorts",
            "minimum_age",
            "attrition_age_bands",
            "clock_features",
            "features",
        },
        set(),
        str(path),
    )
    if root["schema_version"] != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    bioage = _keys(root["bioage"], {"repository", "commit"}, set(), "bioage")

    cohort_documents = _keys(root["cohorts"], set(NHANES_DATASETS), set(), "cohorts")
    cohorts: dict[str, CohortSpec] = {}
    for dataset, value in cohort_documents.items():
        entry = _keys(
            value,
            {"bioage_table", "bioage_file", "wave_years", "examination", "absent"},
            set(),
            dataset,
        )
        waves = entry["wave_years"]
        if not isinstance(waves, list) or not waves or any(type(year) is not int for year in waves):
            raise ValueError(f"{dataset} wave_years must be a list of integers")
        wave_years = tuple(waves)
        cohorts[dataset] = CohortSpec(
            bioage_table=_string(entry["bioage_table"], dataset),
            bioage_file=_string(entry["bioage_file"], dataset),
            wave_years=wave_years,
            examination=_examination(entry["examination"], wave_years, f"{dataset} examination"),
            absent=_names(entry["absent"], f"{dataset} absent"),
        )
    xpt_cohorts = [spec for spec in cohorts.values() if spec.reads_xpt]
    if len(xpt_cohorts) != 1:
        raise ValueError("exactly one cohort reads CDC XPT files")
    xpt_cohort = xpt_cohorts[0]

    if not isinstance(root["clock_features"], dict) or not root["clock_features"]:
        raise ValueError("clock_features must map pyaging clock names to feature lists")
    clock_features = {
        _string(clock, "clock_features"): _names(features, f"clock_features.{clock}")
        for clock, features in root["clock_features"].items()
    }
    consumed = {name for features in clock_features.values() for name in features}
    feature_documents = root["features"]
    if not isinstance(feature_documents, dict) or set(feature_documents) != consumed:
        raise ValueError("features must have exactly one entry per clock feature")
    features = {
        name: _feature(name, value, xpt_cohort.wave_years)
        for name, value in feature_documents.items()
    }
    for name in ("age", "female"):
        if features[name].bioage is None:
            raise ValueError(f"feature {name} must come from the BioAge table")
    for dataset, spec in cohorts.items():
        unknown = sorted(set(spec.absent) - consumed)
        sourced = [name for name in spec.absent if name in consumed and features[name].has_source]
        if unknown or sourced:
            raise ValueError(
                f"{dataset} lists features absent that are not clock inputs {unknown} "
                f"or that have a source {sourced}"
            )
    unsourced = sorted(
        name
        for name, source in features.items()
        if not source.has_source and name not in xpt_cohort.absent
    )
    if unsourced:
        raise ValueError(f"features without any source must be listed absent: {unsourced}")

    bands = root["attrition_age_bands"]
    if (
        not isinstance(bands, list)
        or not bands
        or any(type(edge) is not int for edge in bands)
        or bands != sorted(set(bands))
    ):
        raise ValueError("attrition_age_bands must be increasing integers")
    if type(root["minimum_age"]) is not int:
        raise ValueError("minimum_age must be an integer")
    return InputMap(
        pyaging_revision=_string(root["pyaging_revision"], "pyaging_revision"),
        bioage_repository=_string(bioage["repository"], "bioage.repository"),
        bioage_commit=_string(bioage["commit"], "bioage.commit"),
        survival=_survival(root["survival"], cohorts),
        cohorts=MappingProxyType(cohorts),
        minimum_age=root["minimum_age"],
        attrition_age_bands=tuple(bands),
        clock_features=MappingProxyType(clock_features),
        features=MappingProxyType(features),
    )


def cohort_features(
    dataset: str, pyaging: PyagingConfig, input_map: InputMap
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the present and absent pyaging features that ``dataset``'s clocks consume.

    Features follow the clocks' declared order, each once. A feature is absent
    only when the map lists it absent for the cohort.

    Raises:
        ValueError: If the map's pyaging revision differs from the clock
            contract's, a clock has no declared feature list, an input of a clock
            without pyaging reference values (``no_reference_clocks``) is absent,
            or a present feature has no source this cohort can read.
    """
    if input_map.pyaging_revision != pyaging.revision:
        raise ValueError(
            f"input map lists pyaging {input_map.pyaging_revision} features, "
            f"but the clock contract pins {pyaging.revision}"
        )
    spec = input_map.cohorts[dataset]
    consumed: list[str] = []
    for clock in cohort_clocks(pyaging)[dataset]:
        name = pyaging.model_name(clock)
        if name not in input_map.clock_features:
            raise ValueError(f"{dataset}: no feature list for pyaging clock {name!r}")
        absent = sorted(set(input_map.clock_features[name]) & set(spec.absent))
        if clock in pyaging.no_reference_clocks and absent:
            raise ValueError(
                f"{dataset}: {clock} has no pyaging reference values, so its inputs "
                f"{absent} cannot be absent"
            )
        consumed.extend(
            feature for feature in input_map.clock_features[name] if feature not in consumed
        )
    present = tuple(name for name in consumed if name not in spec.absent)
    for name in present:
        source = input_map.features[name]
        if source.bioage is None and not spec.reads_xpt:
            raise ValueError(f"{dataset}: feature {name} needs CDC XPT files this cohort lacks")
    return present, tuple(name for name in consumed if name in spec.absent)


def read_bioage_table(rda: Path, name: Literal["NHANES3", "NHANES4"]) -> pd.DataFrame:
    """Read one BioAge data frame from its ``.rda`` file with ``pyreadr``.

    Raises:
        ValueError: If the file does not hold a data frame called ``name``.
    """
    # importlib loads pyreadr because it ships only with the scoring extra, which the CI
    # type-check environment does not install.
    pyreadr = importlib.import_module("pyreadr")

    objects = pyreadr.read_r(str(rda))
    if name not in objects:
        raise ValueError(f"{rda} holds {sorted(objects)}, not {name}")
    return objects[name]


def read_xpt(path: Path) -> pd.DataFrame:
    """Read a CDC transport file keyed by an integer ``SEQN``.

    Raises:
        ValueError: If ``SEQN`` is absent, missing, non-integral, or duplicated.
    """
    frame = pd.read_sas(path, format="xport")
    if not isinstance(frame, pd.DataFrame) or "SEQN" not in frame.columns:
        raise ValueError(f"{path}: transport file has no SEQN column")
    seqn = frame["SEQN"].to_numpy(dtype=float)
    if np.isnan(seqn).any() or not np.equal(seqn, np.round(seqn)).all():
        raise ValueError(f"{path}: SEQN must be integral and present")
    frame["SEQN"] = seqn.astype("int64")
    if frame["SEQN"].duplicated().any():
        raise ValueError(
            f"{path}: duplicate SEQN {sorted(frame.loc[frame.SEQN.duplicated(), 'SEQN'])[:5]}"
        )
    for column in frame.columns.drop("SEQN"):
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].mask(frame[column].abs() < _XPT_ZERO_TOLERANCE, 0.0)
    return frame


def read_lmf(path: Path, layout: Mapping[str, tuple[int, int]]) -> pd.DataFrame:
    """Read an NCHS public-use Linked Mortality File at its published positions.

    Args:
        path: A ``*_MORT_2019_PUBLIC.dat`` fixed-width ASCII file.
        layout: Each field's 1-based inclusive columns (``survival.layout``).

    Returns:
        pd.DataFrame: One nullable-integer column per layout field, in layout
        order, one row per record; a blank or ``.`` field is missing.

    Raises:
        ValueError: If a record is longer than the layout or has a character
            outside every declared field (the published layout differs), a field
            is not a non-negative integer, or ``SEQN`` is missing or duplicated.
    """
    lines = Path(path).read_bytes().decode("ascii").splitlines()
    if not lines:
        raise ValueError(f"{path}: Linked Mortality File has no records")
    width = max(end for _, end in layout.values())
    declared = np.zeros(width, dtype=bool)
    for start, end in layout.values():
        declared[start - 1 : end] = True
    filler = np.flatnonzero(~declared)
    values: dict[str, list[int | None]] = {name: [] for name in layout}
    for number, line in enumerate(lines, start=1):
        outside = len(line) > width or any(
            line[column] != " " for column in filler if column < len(line)
        )
        if outside:
            raise ValueError(
                f"{path} line {number}: characters outside the published layout; "
                "the file does not follow the declared LMF positions"
            )
        record = line.ljust(width)
        for name, (start, end) in layout.items():
            field = record[start - 1 : end].strip()
            if field in {"", "."}:
                values[name].append(None)
            elif field.isdigit():
                values[name].append(int(field))
            else:
                raise ValueError(f"{path} line {number}: {name} {field!r} is not an integer")
    frame = pd.DataFrame({name: pd.array(column, dtype="Int64") for name, column in values.items()})
    seqn = frame[_LMF_ID]
    if seqn.isna().any():
        raise ValueError(f"{path}: every record needs a {_LMF_ID}")
    if seqn.duplicated().any():
        raise ValueError(f"{path}: duplicate SEQN {sorted(seqn[seqn.duplicated()])[:5]}")
    return frame


def read_mortality(dataset: str, directory: Path, input_map: InputMap) -> pd.DataFrame:
    """Read ``dataset``'s Linked Mortality Files, one per wave, from ``directory``.

    Returns:
        pd.DataFrame: ``wave_year`` followed by the :func:`read_lmf` columns.
    """
    survival = input_map.survival
    frames = []
    for wave, name in survival.files[dataset].items():
        frame = read_lmf(Path(directory) / name, survival.layout)
        frame.insert(0, "wave_year", wave)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _mortality(dataset: str, mortality: pd.DataFrame, input_map: InputMap) -> pd.DataFrame:
    """Return ``wave_year, SEQN, linkage, event, time, interview_time`` after checking the codes."""
    survival = input_map.survival
    roles = ("linkage", "event", "time", "interview_time")
    columns = [
        survival.linkage_column,
        survival.event_column,
        survival.time_column,
        survival.interview_time_column,
    ]
    missing = sorted({"wave_year", _LMF_ID, *columns} - set(mortality.columns))
    if missing:
        raise ValueError(f"{dataset}: mortality records lack {missing}")
    if not mortality["wave_year"].isin(input_map.cohorts[dataset].wave_years).all():
        raise ValueError(f"{dataset}: mortality records outside the cohort's waves")
    frame = pd.DataFrame(
        {
            "wave_year": mortality["wave_year"].astype("int64"),
            "SEQN": mortality[_LMF_ID].astype("int64"),
            **{
                role: mortality[column].astype("float64")
                for role, column in zip(roles, columns, strict=True)
            },
        }
    )
    repeated = frame.duplicated(["wave_year", "SEQN"])
    if repeated.any():
        raise ValueError(f"{dataset}: duplicate SEQN {frame.loc[repeated, 'SEQN'].tolist()[:5]}")
    linked = frame["linkage"].eq(survival.linked_code)
    if not frame["event"].dropna().isin([0.0, 1.0]).all():
        raise ValueError(f"{dataset}: {survival.event_column} must be 0, 1, or missing")
    if frame.loc[linked, "event"].isna().any():
        raise ValueError(f"{dataset}: a linkage-eligible record has no {survival.event_column}")
    for role, column in (
        ("time", survival.time_column),
        ("interview_time", survival.interview_time_column),
    ):
        if frame[role].lt(0).any():
            raise ValueError(f"{dataset}: {column} must not be negative")
    return frame


class _XptCache:
    """Cache XPT files so that a build reads each file once."""

    def __init__(self, directory: Path | None) -> None:
        self._directory = directory
        self._frames: dict[str, pd.DataFrame] = {}

    def __call__(self, stem: str, columns: Sequence[str]) -> pd.DataFrame:
        if self._directory is None:
            raise ValueError(f"{stem}.xpt is needed but no XPT directory was given")
        if stem not in self._frames:
            self._frames[stem] = read_xpt(self._directory / f"{stem}.xpt").set_index("SEQN")
        frame = self._frames[stem]
        missing = sorted(set(columns) - set(frame.columns))
        if missing:
            raise ValueError(f"{stem}.xpt lacks {missing}")
        return frame.loc[:, list(columns)]


def _numeric(frame: pd.DataFrame, column: str, context: str) -> pd.Series:
    if column not in frame.columns:
        raise ValueError(f"{context}: BioAge table lacks column {column!r}")
    return pd.to_numeric(frame[column], errors="raise").astype(float)


def _bioage_source(input_map: InputMap, name: str) -> BioAgeSource:
    source = input_map.features[name].bioage
    if source is None:
        raise ValueError(f"feature {name} must come from the BioAge table")
    return source


def _candidates(
    dataset: str,
    bioage: pd.DataFrame,
    mortality: pd.DataFrame,
    xpt: _XptCache,
    input_map: InputMap,
) -> pd.DataFrame:
    """Return the cohort's in-wave rows with identity, LMF outcome, and step flags."""
    spec = input_map.cohorts[dataset]
    survival = input_map.survival
    year = _numeric(bioage, _BIOAGE_YEAR, dataset)
    in_waves = year.isin(spec.wave_years).to_numpy()
    rows = bioage.loc[in_waves]
    # Parse identifiers only for in-wave rows. BioAge writes SEQN 100000 from the 2017
    # cycle as "1e+05", which would fail the "<year>_<SEQN>" check.
    sample_ids = rows[_BIOAGE_SAMPLE_ID].astype(str)
    if sample_ids.duplicated().any():
        repeated = sorted(sample_ids[sample_ids.duplicated()])[:5]
        raise ValueError(f"{dataset}: duplicate BioAge {_BIOAGE_SAMPLE_ID} {repeated}")
    parts = sample_ids.str.extract(r"^(\d{4})_(\d+)$")
    if parts.isna().any().any() or not np.array_equal(parts[0].astype(float), year[in_waves]):
        raise ValueError(f"{dataset}: BioAge {_BIOAGE_SAMPLE_ID} must be '<year>_<SEQN>'")
    frame = pd.DataFrame(
        {
            "SEQN": parts[1].astype("int64"),
            "wave_year": year[in_waves].astype("int64"),
            "age": _numeric(rows, _bioage_source(input_map, "age").column, dataset),
            "gender": _numeric(rows, _bioage_source(input_map, "female").column, dataset),
        }
    )
    frame["sampleID"] = frame["wave_year"].astype(str) + "_" + frame["SEQN"].astype(str)
    frame["bioage_row"] = np.flatnonzero(in_waves)
    outcome = _mortality(dataset, mortality, input_map).assign(lmf_record=True)
    frame = frame.merge(outcome, on=["wave_year", "SEQN"], how="left", validate="one_to_one")
    frame["lmf_record"] = frame["lmf_record"].astype("boolean").fillna(False).astype(bool)

    exam = spec.examination
    if exam.record_column is not None:
        examined = _numeric(rows, exam.record_column, dataset).notna()
    else:
        if exam.variable is None or exam.age_variable is None or exam.sex_variable is None:
            raise ValueError(f"{dataset}: examination needs a DEMO status, age, and sex variable")
        columns = [exam.variable, exam.age_variable, exam.sex_variable]
        examined = pd.Series(False, index=frame.index)
        for wave, stem in exam.files.items():
            in_wave = frame["wave_year"].eq(wave)
            demo = xpt(stem, columns)
            seqn = frame.loc[in_wave, "SEQN"]
            unmatched = sorted(set(seqn) - set(demo.index))
            if unmatched:
                raise ValueError(f"{dataset} {wave}: SEQN {unmatched[:5]} are not in {stem}.xpt")
            matched = demo.loc[seqn.to_numpy()]
            for variable, column in ((exam.age_variable, "age"), (exam.sex_variable, "gender")):
                differs = ~np.isclose(
                    matched[variable].to_numpy(), frame.loc[in_wave, column].to_numpy()
                )
                if differs.any():
                    raise ValueError(
                        f"{dataset} {wave}: BioAge {column} differs from {stem} {variable} "
                        f"for SEQN {seqn[differs].tolist()[:5]}"
                    )
            examined.loc[in_wave] = matched[exam.variable].eq(exam.examined_code).to_numpy()

    frame["source_waves"] = True
    frame["minimum_age"] = frame["age"].ge(input_map.minimum_age)
    frame["examined"] = frame["minimum_age"] & examined.to_numpy()
    unrecorded = frame["examined"] & ~frame["lmf_record"]
    if unrecorded.any():
        raise ValueError(
            f"{dataset}: examined respondents {frame.loc[unrecorded, 'sampleID'].tolist()[:5]} "
            f"have no record in the Linked Mortality Files"
        )
    frame["mortality_linked"] = frame["examined"] & frame["linkage"].eq(survival.linked_code)
    # Follow-up counts from the examination; without an examination time it counts
    # from the household interview, which usually precedes the examination.
    from_interview = frame["time"].isna() & frame["interview_time"].notna()
    frame["time_origin"] = np.where(
        from_interview, TIME_ORIGINS[1], np.where(frame["time"].notna(), TIME_ORIGINS[0], "")
    )
    frame["time"] = frame["time"].where(~from_interview, frame["interview_time"])
    # Despite its name, ``examination_follow_up`` means a follow-up time is present
    # (from the examination or, failing that, the interview).
    frame["examination_follow_up"] = frame["mortality_linked"] & frame["time"].notna()
    frame["positive_follow_up"] = frame["examination_follow_up"] & frame["time"].gt(0)
    frame["follow_up_from_interview"] = frame["positive_follow_up"] & from_interview
    return frame.reset_index(drop=True)


def _apply(values: pd.Series, factor: float, recode: str | None) -> pd.Series:
    if recode is not None:
        values = _RECODES[recode](values)
    return values.astype(float) * factor


def _bioage_feature(rows: pd.DataFrame, source: BioAgeSource, context: str) -> pd.Series:
    return _apply(_numeric(rows, source.column, context), source.factor, source.recode)


def _xpt_feature(
    eligible: pd.DataFrame, cycles: Mapping[int, XptSource | None], xpt: _XptCache
) -> pd.Series:
    values = pd.Series(np.nan, index=eligible.index, dtype=float)
    for wave, source in cycles.items():
        in_wave = eligible["wave_year"].eq(wave)
        if source is None or not in_wave.any():
            continue
        table = xpt(source.file, source.columns).reindex(eligible.loc[in_wave, "SEQN"].to_numpy())
        raw = (
            _DERIVATIONS[source.derive](table)
            if source.derive is not None
            else table[source.variable].astype(float)
        )
        values.loc[in_wave] = (raw.astype(float) * source.factor).to_numpy()
    return values


def build_cohort(
    dataset: Literal["NHANES_III", "NHANES_IV"],
    bioage: pd.DataFrame,
    xpt_dir: Path | None,
    *,
    mortality: pd.DataFrame,
    pyaging: PyagingConfig,
    input_map: InputMap | None = None,
) -> pd.DataFrame:
    """Build one cohort's clock-input table.

    Args:
        dataset: ``NHANES_III`` or ``NHANES_IV``.
        bioage: The cohort's BioAge table (:func:`read_bioage_table`).
        xpt_dir: Directory holding the cohort's CDC XPT files, or ``None`` for a
            cohort that reads none.
        mortality: The cohort's Linked Mortality File records
            (:func:`read_mortality`); ``time`` is its PERMTH_EXM, or PERMTH_INT
            when PERMTH_EXM is missing (``time_origin`` ``interview``), and
            ``event`` its all-cause MORTSTAT.
        pyaging: Clock contract naming each cohort's clocks.
        input_map: The input map; ``None`` loads the tracked map.

    Returns:
        pd.DataFrame: :data:`IDENTITY_COLUMNS` then the present clinical
        features, one row per eligible respondent, sorted by ``wave_year`` and
        SEQN. ``wave_year``, ``time``, and ``event`` are integers,
        ``time_origin`` is ``examination`` or ``interview``; features are floats
        with missing values left missing.

    Raises:
        ValueError: If a respondent is duplicated, a code is undeclared, a BioAge
            age or sex disagrees with the CDC DEMO file, an examined respondent has
            no Linked Mortality File record, or a source cannot be read.
    """
    input_map = load_input_map() if input_map is None else input_map
    present, _ = cohort_features(dataset, pyaging, input_map)
    xpt = _XptCache(xpt_dir)
    candidates = _candidates(dataset, bioage, mortality, xpt, input_map)
    keep = candidates["positive_follow_up"].to_numpy()
    eligible = candidates.loc[keep].reset_index(drop=True)
    rows = bioage.iloc[eligible["bioage_row"].to_numpy()].reset_index(drop=True)

    table = pd.DataFrame(
        {
            "sampleID": eligible["sampleID"].astype(str),
            "wave_year": eligible["wave_year"].astype("int64"),
            "time": eligible["time"].astype("int64"),
            "event": eligible["event"].astype("int64"),
            "time_origin": eligible["time_origin"].astype(str),
        }
    )
    if not np.array_equal(table["time"], eligible["time"]):
        raise ValueError(f"{dataset}: follow-up months must be whole numbers")
    for name in ("age", "female", *present):
        if name in table.columns:
            continue
        source = input_map.features[name]
        if source.bioage is not None:
            table[name] = _bioage_feature(rows, source.bioage, f"{dataset} {name}").to_numpy()
        else:
            table[name] = _xpt_feature(eligible, source.cycles, xpt).to_numpy()
    clinical = [name for name in present if name not in {"age", "female"}]
    table = table.loc[:, [*IDENTITY_COLUMNS, *clinical]]
    unknown_origins = sorted(set(table["time_origin"]) - set(TIME_ORIGINS))
    if unknown_origins:
        raise ValueError(f"{dataset}: time_origin outside {list(TIME_ORIGINS)}: {unknown_origins}")
    order = np.lexsort((eligible["SEQN"].to_numpy(), eligible["wave_year"].to_numpy()))
    return table.iloc[order].reset_index(drop=True)


def _age_band(age: pd.Series, edges: Sequence[int]) -> pd.Series:
    labels = [f"<{edges[0]}"]
    labels += [f"{low}-{high - 1}" for low, high in pairwise(edges)]
    labels.append(f"{edges[-1]}+")
    bins = [-np.inf, *edges, np.inf]
    return pd.Series(pd.cut(age, bins=bins, right=False, labels=labels), index=age.index)


def attrition_by_age_band(
    dataset: Literal["NHANES_III", "NHANES_IV"],
    bioage: pd.DataFrame,
    xpt_dir: Path | None,
    *,
    mortality: pd.DataFrame,
    input_map: InputMap | None = None,
) -> pd.DataFrame:
    """Count respondents and deaths remaining after each eligibility step, by age band.

    Returns:
        pd.DataFrame: :data:`ATTRITION_COLUMNS`, one row per step and age band
        (every band, including empty ones). ``events`` counts all-cause deaths
        (LMF MORTSTAT 1) among the remaining respondents. The last step,
        ``follow_up_from_interview``, counts the final respondents whose time
        counts from the interview (:data:`ATTRITION_STEPS`).
    """
    input_map = load_input_map() if input_map is None else input_map
    candidates = _candidates(dataset, bioage, mortality, _XptCache(xpt_dir), input_map)
    bands = _age_band(candidates["age"], input_map.attrition_age_bands)
    death = candidates["event"].eq(1)
    rows = []
    for step in ATTRITION_STEPS:
        kept = candidates[step]
        for band in bands.cat.categories:
            in_band = kept & bands.eq(band)
            rows.append(
                (dataset, step, str(band), int(in_band.sum()), int((in_band & death).sum()))
            )
    return pd.DataFrame(rows, columns=pd.Index(ATTRITION_COLUMNS))


def clock_inputs_parquet_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a clock-input table to Parquet and check that it reads back unchanged."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=False, compression="zstd")
    payload = buffer.getvalue()
    reopened = pd.read_parquet(io.BytesIO(payload), engine="pyarrow")
    try:
        pd.testing.assert_frame_equal(reopened, frame, check_dtype=True)
    except AssertionError as error:
        raise ValueError(f"clock-input Parquet round trip changed the table: {error}") from None
    return payload


def write_cohort(
    frame: pd.DataFrame, attrition: pd.DataFrame, output: Path, attrition_path: Path
) -> None:
    """Publish the clock-input Parquet and its attrition CSV in one transaction."""
    if list(frame.columns[: len(IDENTITY_COLUMNS)]) != list(IDENTITY_COLUMNS):
        raise ValueError(f"clock inputs must start with {list(IDENTITY_COLUMNS)}")
    if frame["sampleID"].duplicated().any():
        raise ValueError("clock inputs repeat a sampleID")
    publish_bytes(
        {
            resolved_destination(output): clock_inputs_parquet_bytes(frame),
            resolved_destination(attrition_path): dataframe_csv_bytes(
                attrition,
                index=False,
                expected_columns=ATTRITION_COLUMNS,
                unique_keys=("dataset", "step", "age_band"),
            ),
        }
    )


def _summary(frame: pd.DataFrame) -> dict[int, tuple[int, int]]:
    """Return respondents and deaths per wave year."""
    by_wave = frame.groupby("wave_year")["event"].agg(["size", "sum"])
    return {
        int(wave): (int(size), int(deaths))
        for wave, size, deaths in zip(
            by_wave.index.astype(int), by_wave["size"], by_wave["sum"], strict=True
        )
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Build one NHANES cohort's clock inputs from manifest-verified raw files."""
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=NHANES_DATASETS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-map", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attrition", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        input_map = load_input_map(args.input_map)
        pyaging = load_analysis(args.analysis).pyaging
        spec = input_map.cohorts[args.dataset]
        present, absent = cohort_features(args.dataset, pyaging, input_map)
        names = [
            spec.bioage_file,
            *input_map.survival.files[args.dataset].values(),
            *(f"{stem}.xpt" for stem in input_map.xpt_files(args.dataset, present)),
        ]
        rda, *_ = verified_inputs(args.manifest, names)
        xpt_dir = args.manifest.parent if spec.reads_xpt else None
        dataset = cast(Literal["NHANES_III", "NHANES_IV"], args.dataset)
        table = cast(Literal["NHANES3", "NHANES4"], spec.bioage_table)
        bioage = read_bioage_table(rda, table)
        mortality = read_mortality(dataset, args.manifest.parent, input_map)
        frame = build_cohort(
            dataset, bioage, xpt_dir, mortality=mortality, pyaging=pyaging, input_map=input_map
        )
        attrition = attrition_by_age_band(
            dataset, bioage, xpt_dir, mortality=mortality, input_map=input_map
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.attrition.parent.mkdir(parents=True, exist_ok=True)
        write_cohort(frame, attrition, args.output, args.attrition)
        logger.info(
            "{}: {} respondents, {} deaths; per wave (n, deaths) {}",
            args.dataset,
            len(frame),
            int(frame["event"].sum()),
            _summary(frame),
        )
        logger.info(
            "{}: all-cause mortality from the {}; median follow-up {} months; "
            "{} respondents timed from the interview",
            args.dataset,
            input_map.survival.release,
            float(frame["time"].median()),
            int(frame["time_origin"].eq(TIME_ORIGINS[1]).sum()),
        )
        logger.info("{}: absent features: {}", args.dataset, list(absent))
        logger.info(
            "{}: BioAge {} at {}; {} raw files verified",
            args.dataset,
            input_map.bioage_repository,
            input_map.bioage_commit,
            len(names),
        )


if __name__ == "__main__":
    main()
