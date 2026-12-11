"""Validate the three source tables of Extended Data Figure 2.

``make verify`` checks that a clean rebuild reproduces the committed outputs exactly, so
it cannot catch a table that is wrong in the same way on every run. These validators
check coverage, internal coherence and recomputed summaries instead.

All three ED2 source tables carry an ``hr_estimator`` column. ED2 is the exploratory
arm and reports the numerical Cox solve. The primary tables report the exact analytic
age-blend reparameterization, and the two differ by tens of orders of magnitude at the
top blend weights. The column keeps those two published numbers from reading as a
contradiction. The validators below require ED2 to declare the numerical solve
explicitly instead of accepting whichever estimator a producer used.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import declared_frame_keys, declared_frame_modalities
from hrgaming.configuration import QuartilesConfig, SweepsConfig
from hrgaming.core.gaming_methods import (
    AGE_BLEND_ESTIMATOR,
)
from hrgaming.core.hr_metrics import NUMERICAL_ESTIMATOR
from hrgaming.figures.common.encodings import MODALITY_ORDER
from hrgaming.figures.common.registry import METHODS, MethodSpec, main_eligible_methods
from hrgaming.figures.common.validation import exact_columns
from hrgaming.figures.main_figure_1.data import TARGET_CLOCK, TARGET_DATASET

CANDIDATE_GRID_FILENAME = "extended_data_figure_1_candidate_grid.csv"
CANDIDATE_GRID_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "method",
    "candidate",
    "HR",
    "HR_status",
    "CI_low",
    "CI_high",
    "p",
    "C",
    "fit_status",
    "fit_error",
    "grid_role",
    "hr_estimator",
)
DOSE_DETAIL_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "method",
    "dose",
    "dose_label",
    "hr_estimator",
    "HR",
    "p",
    "C",
    "fit_status",
    "fit_error",
)
DOSE_SUMMARY_COLUMNS = (
    "modality",
    "method",
    "dose",
    "dose_label",
    "hr_estimator",
    "n_total",
    "n_estimable",
    "n_nonestimable",
    "HR_q25",
    "HR_median",
    "HR_q75",
    "C_q25",
    "C_median",
    "C_q75",
)
DOSE_FIT_STATUSES = ("ok", "nonfinite_estimate")
_LABELS = {"monotone": "log1p iterations", "age_blend": "age-blend weight w"}


def _doses(sweeps: SweepsConfig) -> dict[str, tuple[float, ...]]:
    return {
        "monotone": tuple(map(float, sweeps.log1p_doses)),
        "age_blend": sweeps.age_blend_doses,
    }


def _grid_candidates(sweeps: SweepsConfig) -> dict[str, tuple[str, ...]]:
    return {
        "monotone": sweeps.monotone_variants,
        "age_blend": tuple(f"w={w}" for w in sweeps.age_blend_weights),
    }


_WORKED_MODALITY = "bloodchem"
_WORKED_ENDPOINT = "mortality"
_GRID_ESTIMATES = ["HR", "CI_low", "CI_high", "p", "C"]
# The check repeats np.quantile's linear interpolation on the same rows, so only float
# rounding separates the two.
_TOLERANCE = 1e-12
# ED2 is the exploratory arm and deliberately uses the numerical Cox solve. The
# age-blend trajectory shows what a naive lifelines evaluator obtains, including where
# that solve stalls at the top blend weights. The primary tables use the exact analytic
# reparameterization, whose beta reaches about 1725 on the NHANES III baseline, so
# exp(beta) is not representable at the top dose. Requiring this one label, instead of
# any known estimator, makes an undeclared change of ED2's estimator fail validation.
EXPLORATORY_HR_ESTIMATOR = NUMERICAL_ESTIMATOR
_KNOWN_ESTIMATORS = frozenset({NUMERICAL_ESTIMATOR, AGE_BLEND_ESTIMATOR})


def _exact(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> pd.DataFrame:
    exact_columns(frame, columns, role=label)
    return frame.copy(deep=True)


def _real(value: object, *, missing: bool = False) -> float:
    # bool is a Real and would pass as 0 or 1, so reject it explicitly.
    if pd.isna(value) and missing:
        return np.nan
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("numeric fields must contain real values")
    result = float(value)
    if not missing and not np.isfinite(result):
        raise ValueError("numeric fields must be finite")
    return result


def _coherent(frame: pd.DataFrame, estimates: list[str], label: str) -> None:
    if not frame["fit_status"].isin(DOSE_FIT_STATUSES).all():
        raise ValueError(f"{label} contains an unknown status")
    # The coherence test below uses `.eq("")`, which is False for a non-string. Without
    # this check, a failed row with a numeric fit_error would pass with no failure reason.
    errors = frame["fit_error"].fillna("")
    if not errors.map(lambda x: isinstance(x, str)).all():
        raise ValueError(f"{label}.fit_error must contain strings")
    errors = errors.str.strip()
    frame["fit_error"] = errors
    ok = frame["fit_status"].eq("ok")
    # This catches a stale estimate left on a row whose fit later failed, which would
    # plot as a real value.
    if frame.loc[ok, estimates].isna().any(axis=None) or frame.loc[~ok, estimates].notna().any(
        axis=None
    ):
        raise ValueError(f"{label} non-ok estimates must be missing")
    # This catches a producer that swallowed an exception and emitted a fit anyway.
    if errors[ok].ne("").any() or errors[~ok].eq("").any():
        raise ValueError(f"{label} status/error coherence is invalid")


def _check_exploratory_estimator(frame: pd.DataFrame, label: str) -> None:
    """Require every ED2 row to declare the exploratory numerical Cox estimator.

    Args:
        frame: One ED2-owned source table carrying an ``hr_estimator`` column.
        label: Table name used in the raised message.

    Raises:
        ValueError: If a value is not a string, is not one of the two estimators this
            repository implements, or is not the numerical solve ED2 declares.
    """
    estimators = frame["hr_estimator"]
    if not estimators.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"{label}.hr_estimator must contain strings")
    stripped = estimators.str.strip()
    frame["hr_estimator"] = stripped
    values = set(stripped)
    unknown = sorted(values.difference(_KNOWN_ESTIMATORS))
    if unknown:
        raise ValueError(f"{label} names an unknown hr_estimator: {unknown}")
    if values != {EXPLORATORY_HR_ESTIMATOR}:
        raise ValueError(
            f"{label} must declare the exploratory {EXPLORATORY_HR_ESTIMATOR} estimator "
            f"on every row, found {sorted(values)}"
        )


def _ordered(frame: pd.DataFrame, method_order: dict[str, int], keys: list[str]) -> pd.DataFrame:
    modality_order = {modality: i for i, modality in enumerate(MODALITY_ORDER)}
    return (
        frame.assign(
            _m=frame["method"].map(method_order), _mod=frame["modality"].map(modality_order)
        )
        .sort_values(["_m", "_mod", *keys], kind="mergesort")
        .drop(columns=["_m", "_mod"])
        .reset_index(drop=True)
    )


def _check_grid_coverage(frame: pd.DataFrame, sweeps: SweepsConfig) -> None:
    candidates_by_method = _grid_candidates(sweeps)
    if len(frame) != sum(map(len, candidates_by_method.values())):
        raise ValueError("candidate grid has the wrong row count")
    if frame.duplicated(["method", "candidate"]).any():
        raise ValueError("candidate grid contains duplicate candidates")
    # The ED2 grid is exploratory. It reports every candidate and names no winner, so a
    # selection flag here would mean a best-of-k step had leaked into the figure.
    if set(frame["grid_role"]) != {"exploratory_no_winner"}:
        raise ValueError("candidate grid must declare exploratory_no_winner")
    for method, candidates in candidates_by_method.items():
        rows = frame.loc[frame["method"].eq(method)]
        # Check both count and identity, so a duplicated candidate cannot hide a missing one.
        if len(rows) != len(candidates) or set(rows["candidate"]) != set(candidates):
            raise ValueError("candidate grid must contain the exact candidate identities")
    # The grid holds one cohort under one clock, the worked frame of Main Figure 1. A grid
    # pooled across cohorts would compare candidates fit on different samples.
    if (
        frame[["dataset", "modality", "clock", "endpoint", "n", "n_events"]]
        .nunique(dropna=False)
        .gt(1)
        .any()
    ):
        raise ValueError("candidate grid frame metadata must be constant")
    expected_metadata = {
        "dataset": TARGET_DATASET,
        "modality": _WORKED_MODALITY,
        "clock": TARGET_CLOCK,
        "endpoint": _WORKED_ENDPOINT,
    }
    if any(not frame[column].eq(value).all() for column, value in expected_metadata.items()):
        raise ValueError("candidate grid must match the exact declared worked frame")


def _normalize_grid(frame: pd.DataFrame) -> None:
    for column in ("n", "n_events"):
        values = frame[column].map(lambda value: _real(value))
        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"candidate grid {column} must be integer-valued")
        frame[column] = values.astype(np.int64)
    # Events are a subset of a nonempty sample. This catches a join that multiplied rows.
    if (
        (frame["n"] <= 0).any()
        or (frame["n_events"] < 0).any()
        or (frame["n_events"] > frame["n"]).any()
    ):
        raise ValueError("candidate grid counts are invalid")
    for column in _GRID_ESTIMATES:
        frame[column] = frame[column].map(lambda x: _real(x, missing=True))
    if set(frame["HR_status"]).difference({"ok", "nonfinite"}):
        raise ValueError("candidate grid contains an unknown HR status")


def _check_grid_fit_rows(frame: pd.DataFrame) -> None:
    _coherent(frame, _GRID_ESTIMATES, "candidate grid")
    # HR_status encodes fit_status a second time. If the two disagree, the figure's
    # estimability shading contradicts the estimates it shades.
    ok = frame["fit_status"].eq("ok")
    if (
        not frame.loc[ok, "HR_status"].eq("ok").all()
        or not frame.loc[~ok, "HR_status"].eq("nonfinite").all()
    ):
        raise ValueError("candidate grid HR_status is incoherent")
    successful = frame.loc[ok]
    # A Cox HR and its bounds are exponentiated log hazards, so they are strictly positive,
    # and the interval must contain the HR. This catches transposed bounds and an HR left
    # on the log scale.
    if not np.isfinite(successful[_GRID_ESTIMATES].to_numpy()).all() or (
        successful[["HR", "CI_low", "CI_high"]] <= 0
    ).any(axis=None):
        raise ValueError("candidate grid ok estimates are invalid")
    if not (
        successful["CI_low"].le(successful["HR"]) & successful["HR"].le(successful["CI_high"])
    ).all():
        raise ValueError("candidate grid successful CI interval must contain HR")
    # This catches a chi-square statistic in the p column. C is a concordance probability.
    if not successful["p"].between(0, 1).all() or not successful["C"].between(0, 1).all():
        raise ValueError("candidate grid p/C are invalid")


def _order_grid(frame: pd.DataFrame, sweeps: SweepsConfig) -> pd.DataFrame:
    candidates_by_method = _grid_candidates(sweeps)
    order = {method: i for i, method in enumerate(METHODS)}
    candidate_order = {
        (method, candidate): i
        for method, values in candidates_by_method.items()
        for i, candidate in enumerate(values)
    }
    return (
        frame.assign(
            _m=frame["method"].map(order),
            _c=[
                candidate_order[(m, c)]
                for m, c in zip(frame["method"], frame["candidate"], strict=True)
            ],
        )
        .sort_values(["_m", "_c"], kind="mergesort")
        .drop(columns=["_m", "_c"])
        .reset_index(drop=True)
    )


def validate_candidate_grid_source(grid: pd.DataFrame, sweeps: SweepsConfig) -> pd.DataFrame:
    """Validate the ED2-only exploratory candidate grid with no winner flag.

    Args:
        grid: The raw candidate-grid source table.
        sweeps: Declared candidate identities.

    Returns:
        The validated table, one row per method x candidate, canonically ordered.

    Raises:
        ValueError: If any schema, invariant, or coverage contract is violated.
    """
    frame = _exact(grid, CANDIDATE_GRID_COLUMNS, "candidate grid")
    _check_grid_coverage(frame, sweeps)
    _check_exploratory_estimator(frame, "candidate grid")
    _normalize_grid(frame)
    _check_grid_fit_rows(frame)
    return _order_grid(frame, sweeps)


def _normalize_dose_detail(detail: pd.DataFrame) -> None:
    for column in ("dose", "HR", "p", "C"):
        # map() calls the lambda within this iteration, so the loop variable cannot go stale.
        detail[column] = detail[column].map(
            lambda x: _real(x, missing=column != "dose")  # noqa: B023
        )
    _coherent(detail, ["HR", "p", "C"], "dose detail")
    ok = detail["fit_status"].eq("ok")
    if (
        not np.isfinite(detail.loc[ok, ["HR", "p", "C"]].to_numpy()).all()
        or (detail.loc[ok, "HR"] <= 0).any()
        or not detail.loc[ok, "p"].between(0, 1).all()
        or not detail.loc[ok, "C"].between(0, 1).all()
    ):
        raise ValueError("dose detail ok estimates are invalid")
    # Recompute the modality from the declaration. A mislabelled cohort would otherwise
    # pool incomparable modalities into one dose summary.
    modalities = declared_frame_modalities()
    expected_modalities = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(detail["dataset"], detail["clock"], strict=True)
    ]
    if not detail["modality"].eq(expected_modalities).all():
        raise ValueError("dose detail modality is invalid")


def _check_dose_detail_coverage(detail: pd.DataFrame, sweeps: SweepsConfig) -> None:
    doses_by_method = _doses(sweeps)
    frame_keys = set(declared_frame_keys())
    for method, doses in doses_by_method.items():
        rows = detail.loc[detail["method"].eq(method)]
        if set(rows["dose"]) != set(doses) or set(rows["dose_label"]) != {_LABELS[method]}:
            raise ValueError("dose detail sequence/label is invalid")
        # Every declared frame appears at every declared dose exactly once, by count and
        # by identity. This makes each summary row's detail group the full cohort.
        actual = set(zip(rows["dataset"], rows["clock"], rows["dose"], strict=True))
        expected = {(d, c, dose) for d, c in frame_keys for dose in doses}
        if actual != expected or len(rows) != len(expected):
            raise ValueError("dose detail must contain every frame/dose exactly once")


def _normalize_dose_summary(summary: pd.DataFrame) -> None:
    # The cross-checks below need a unique key, so that each row maps to one detail group.
    if summary.duplicated(["modality", "method", "dose"]).any():
        raise ValueError("dose summary contains duplicate rows")
    for column in ("HR_q25", "HR_median", "HR_q75", "C_q25", "C_median", "C_q75"):
        summary[column] = summary[column].map(lambda x: _real(x, missing=True))
    for column in ("n_total", "n_estimable", "n_nonestimable"):
        values = summary[column].map(lambda value: _real(value))
        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"dose summary {column} must be integer-valued")
        summary[column] = values.astype(np.int64)


def _check_dose_summary_coverage(summary: pd.DataFrame, sweeps: SweepsConfig) -> None:
    doses_by_method = _doses(sweeps)
    expected_summary = {
        (modality, method, dose)
        for modality in MODALITY_ORDER
        for method, doses in doses_by_method.items()
        for dose in doses
    }
    if (
        set(zip(summary["modality"], summary["method"], summary["dose"], strict=True))
        != expected_summary
    ):
        raise ValueError("dose summary coverage is invalid")


def _detail_group(detail: pd.DataFrame, row: object) -> pd.DataFrame:
    return detail.loc[
        detail["modality"].eq(row.modality)
        & detail["method"].eq(row.method)
        & detail["dose"].eq(row.dose)
    ]


def _check_dose_summary_counts(summary: pd.DataFrame, detail: pd.DataFrame) -> None:
    # The counts must equal the detail rows they summarize. n_estimable is the figure's
    # denominator, so a wrong value would rescale every proportion. Detail coverage
    # already fixes n_total to the declared frame count, and the frame-level modality map
    # checks it once more for each declared modality.
    modality_counts = Counter(declared_frame_modalities().values())
    for row in summary.itertuples(index=False):
        group = _detail_group(detail, row)
        estimable = group.loc[group["fit_status"].eq("ok")]
        if (row.n_total, row.n_estimable, row.n_nonestimable) != (
            len(group),
            len(estimable),
            len(group) - len(estimable),
        ):
            raise ValueError("dose summary counts do not match detail")
        if row.n_total != modality_counts[row.modality]:
            raise ValueError("dose summary n_total is invalid")


def _check_dose_summary_quantiles(
    summary: pd.DataFrame, detail: pd.DataFrame, quartiles: QuartilesConfig
) -> None:
    """Recompute the reported quartiles from the detail table and require agreement."""
    # ED2 plots the summary quartiles. Rebuilding them from the estimable detail rows does
    # not depend on how the producer formed them, so it catches quartiles taken over a
    # different subset (non-estimable rows folded in, or a stale detail table). Such
    # numbers look plausible and are stable, so make verify would reproduce them.
    for row in summary.itertuples(index=False):
        group = _detail_group(detail, row)
        estimable = group.loc[group["fit_status"].eq("ok")]
        for metric in ("HR", "C"):
            # With no estimable fit there is no quartile to report, so the value is NaN,
            # not zero or a fallback.
            expected = (
                np.quantile(estimable[metric], quartiles.probabilities)
                if len(estimable)
                else np.full(3, np.nan)
            )
            actual = np.asarray(
                [
                    getattr(row, f"{metric}_q25"),
                    getattr(row, f"{metric}_median"),
                    getattr(row, f"{metric}_q75"),
                ]
            )
            if not np.allclose(actual, expected, rtol=_TOLERANCE, atol=_TOLERANCE, equal_nan=True):
                raise ValueError("dose summary quantiles do not match estimable detail")


def validate_extended_data_2_dose_sources(
    dose_detail: pd.DataFrame,
    dose_summary: pd.DataFrame,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
    *,
    methods: Mapping[str, MethodSpec] = METHODS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate clock-level dose fits and their recomputed finite-fit quantiles.

    Args:
        dose_detail: The raw per-frame, per-dose fit table.
        dose_summary: The raw per-modality, per-dose quantile summary.
        quartiles: Immutable configured summary probabilities.
        sweeps: Declared dose grid.
        methods: The method registry the sources were built against.

    Returns:
        The validated detail and summary tables, canonically ordered.

    Raises:
        ValueError: If any schema, invariant, coverage, or recomputation contract fails.
    """
    detail = _exact(dose_detail, DOSE_DETAIL_COLUMNS, "dose detail")
    summary = _exact(dose_summary, DOSE_SUMMARY_COLUMNS, "dose summary")
    eligible = tuple(main_eligible_methods(methods))
    if set(eligible) != set(_doses(sweeps)):
        raise ValueError("dose sources require the current registered methods")
    _normalize_dose_detail(detail)
    _check_exploratory_estimator(detail, "dose detail")
    _check_dose_detail_coverage(detail, sweeps)
    _normalize_dose_summary(summary)
    _check_exploratory_estimator(summary, "dose summary")
    _check_dose_summary_coverage(summary, sweeps)
    # Both cross-table checks run after the coverage checks. Each summary row addresses
    # a detail group, which is the complete modality cohort only once coverage holds. The
    # estimator needs no cross-table check, because both tables must already declare the
    # same single estimator, which is stronger than agreeing with each other.
    _check_dose_summary_counts(summary, detail)
    _check_dose_summary_quantiles(summary, detail, quartiles)
    method_order = {method: i for i, method in enumerate(eligible)}
    return (
        _ordered(detail, method_order, ["dataset", "clock", "dose"]),
        _ordered(summary, method_order, ["dose"]),
    )


def validate_extended_data_2_sources(
    dose_detail: pd.DataFrame,
    dose_summary: pd.DataFrame,
    candidate_grid: pd.DataFrame,
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
    *,
    methods: Mapping[str, MethodSpec] = METHODS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate all three ED2-owned source tables."""
    detail, summary = validate_extended_data_2_dose_sources(
        dose_detail, dose_summary, quartiles, sweeps, methods=methods
    )
    return detail, summary, validate_candidate_grid_source(candidate_grid, sweeps)


__all__ = [
    "CANDIDATE_GRID_COLUMNS",
    "CANDIDATE_GRID_FILENAME",
    "DOSE_DETAIL_COLUMNS",
    "DOSE_SUMMARY_COLUMNS",
    "EXPLORATORY_HR_ESTIMATOR",
    "validate_candidate_grid_source",
    "validate_extended_data_2_dose_sources",
    "validate_extended_data_2_sources",
]
