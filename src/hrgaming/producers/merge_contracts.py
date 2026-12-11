"""Column contracts and cross-table checks for the published per-frame tables.

The Stage 05 merge (:mod:`hrgaming.producers.external_merge`) applies these to every row
of every published table, in-repository and external alike, so a row is published only if
each of its columns has its declared kind:

- counts (``n``, ``n_events``, the PH family sizes) are present, integral and nonnegative,
  with ``n_events <= n``;
- probabilities (P values, concordance, R²_D, fractions) are numbers in [0, 1];
- every other numeric column parses as a number (missing allowed, never infinite);
- booleans are booleans, enumerated columns hold declared values only, and the fixed-attack
  labels are exactly the configured ones;
- settings restated on each row equal the effective configuration.

The cross-table checks then require each frame's counts to agree across tables, and its
fixed-state HRs to agree between the fixed-attack, forest and sweep tables, so a series
moved to another frame fails even when the delivered tables' pins were revised to match.
The age-blend fixed state is the analytic reparameterization while its sweep point is a
numerical Cox fit, so only its dose-0 point (the original score) is compared with the sweep.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast, get_args

import numpy as np
import pandas as pd

from hrgaming.configuration import AnalysisConfig
from hrgaming.core.gaming_methods import (
    AGE_BLEND_ESTIMATOR,
    fixed_attack_labels,
    fixed_score_states,
    fixed_state_dose,
)
from hrgaming.core.hr_metrics import (
    CONVERGED_ESTIMABLE,
    FIT_FAILED,
    NONESTIMABLE,
    NUMERICAL_ESTIMATOR,
    REPORTABLE_FINITE_FIT_STATUSES,
    WEAKLY_IDENTIFIED,
    CoxConvergenceStatus,
)
from hrgaming.core.r2d import R2D_FIT_STATUSES
from hrgaming.figures.extended_data_figure_8.data import ED8_ADJUSTMENT_POLICY, ED8_PH_STATUSES
from hrgaming.figures.main_figure_2.data import ROBUST_FIT_STATUSES
from hrgaming.sensitivity.robust_validation import METHOD as ROBUST_METHOD
from hrgaming.sensitivity.robust_validation import UNIT as ROBUST_UNIT

IDENTITY = "identity"
"""Rule kind for the frame identity (``dataset``, ``modality``, ``clock``, endpoint)."""
COUNT = "count"
PROBABILITY = "probability"
SIGNED_UNIT = "signed_unit"
NUMBER = "number"
BOOLEAN = "boolean"
TEXT = "text"
ENUM = "enum"
SETTING = "setting"

_FIT_STATUSES = frozenset({*REPORTABLE_FINITE_FIT_STATUSES, NONESTIMABLE, FIT_FAILED})
_COX_STATUSES = frozenset({CONVERGED_ESTIMABLE, WEAKLY_IDENTIFIED, NONESTIMABLE, FIT_FAILED})
_CONVERGENCE = frozenset(get_args(CoxConvergenceStatus))
_ESTIMATORS = frozenset({NUMERICAL_ESTIMATOR, AGE_BLEND_ESTIMATOR})
_SWEEP_LABELS = {"log1p": "log1p iterations", "age_blend": "age-blend weight w"}
_PH_REPRESENTATIONS = frozenset({"direct_score_age", AGE_BLEND_ESTIMATOR})
_INFERENCE_STATUSES = frozenset(
    {"working_model_generated_covariate", "not_applicable", "unavailable"}
)
_SANDWICH_STATUSES = frozenset(
    {
        "not_reported_lifelines_event_tie_limitation",
        "not_reported_unvalidated_generated_covariate",
    }
)
_COUNT_TABLES = (
    "all_gaming_results.csv",
    "r2d_results.csv",
    "forest_hr_ci.csv",
    "ph_assumption_tests.csv",
    "robust_validation.csv",
)
HR_TOLERANCE = 1e-9
"""Largest |ln(a / b)| between two copies of one fixed-state HR."""

Rule = tuple[str, object]


def column_rules(filename: str, analysis: AnalysisConfig) -> dict[str, Rule]:
    """Return every column's declared kind (and vocabulary or setting) for one table."""
    rungs = frozenset({rung.name for rung in analysis.cox_fit.rungs} | {"none", "unavailable"})
    identity = {
        "dataset": (IDENTITY, None),
        "modality": (IDENTITY, None),
        "clock": (IDENTITY, None),
    }
    counts = {"n": (COUNT, None), "n_events": (COUNT, None)}
    states = {
        "score_state": (ENUM, frozenset(fixed_score_states(analysis.fixed_attacks))),
        "attack_method": (
            ENUM,
            frozenset(m for m, _ in fixed_score_states(analysis.fixed_attacks).values()),
        ),
        "candidate": (
            ENUM,
            frozenset(c for _, c in fixed_score_states(analysis.fixed_attacks).values()),
        ),
    }
    fit = {
        "fit_status": (ENUM, _FIT_STATUSES),
        "fit_error": (TEXT, None),
        "fit_rung": (ENUM, rungs),
        "convergence": (ENUM, _CONVERGENCE),
        "weak_identification": (BOOLEAN, None),
    }
    robust = analysis.robust_hr
    rules: dict[str, dict[str, Rule]] = {
        "all_gaming_results.csv": {
            **identity,
            "primary_endpoint": (IDENTITY, None),
            "orient": (NUMBER, None),
            **counts,
            "age_adjusted": (BOOLEAN, None),
            "method": (ENUM, frozenset(fixed_attack_labels(analysis.fixed_attacks))),
            "original_HR": (NUMBER, None),
            "original_p": (PROBABILITY, None),
            "original_C": (PROBABILITY, None),
            "original_score_sd": (NUMBER, None),
            "original_fit_rung": (ENUM, rungs),
            "original_convergence": (ENUM, _CONVERGENCE),
            "attacked_HR": (NUMBER, None),
            "attacked_p": (PROBABILITY, None),
            "attacked_C": (PROBABILITY, None),
            "attacked_CI_low": (NUMBER, None),
            "attacked_CI_high": (NUMBER, None),
            "attacked_variant": (
                ENUM,
                frozenset(fixed_attack_labels(analysis.fixed_attacks).values()),
            ),
            "fit_status": (ENUM, _FIT_STATUSES),
            "cox_status": (ENUM, _COX_STATUSES),
            "fit_error": (TEXT, None),
            "attacked_score_sd": (NUMBER, None),
            "attacked_hr_estimator": (ENUM, _ESTIMATORS),
            "attacked_fit_rung": (ENUM, rungs),
            "attacked_convergence": (ENUM, _CONVERGENCE),
            "attacked_weak_identification": (BOOLEAN, None),
            "attacked_design_condition_number": (NUMBER, None),
            "attacked_score_kurtosis": (NUMBER, None),
            "attacked_max_abs_standardized_score": (NUMBER, None),
            "note": (TEXT, None),
        },
        "gaming_sweeps.csv": {
            **identity,
            "method": (ENUM, frozenset(_SWEEP_LABELS)),
            "dose": (NUMBER, None),
            "dose_label": (ENUM, frozenset(_SWEEP_LABELS.values())),
            "HR": (NUMBER, None),
            "p": (PROBABILITY, None),
            "C": (PROBABILITY, None),
            "hr_estimator": (ENUM, frozenset({NUMERICAL_ESTIMATOR})),
        },
        "r2d_results.csv": {
            **identity,
            **counts,
            "state_kind": (ENUM, frozenset({"fixed", "sweep"})),
            "method": (
                ENUM,
                frozenset(
                    {"original", *fixed_attack_labels(analysis.fixed_attacks), *_SWEEP_LABELS}
                ),
            ),
            "dose": (NUMBER, None),
            "dose_label": (
                ENUM,
                frozenset(
                    {
                        *_SWEEP_LABELS.values(),
                        *(c for _, c in fixed_score_states(analysis.fixed_attacks).values()),
                    }
                ),
            ),
            "D": (NUMBER, None),
            "R2_D": (PROBABILITY, None),
            "signed_R2_D": (SIGNED_UNIT, None),
            "null_floor": (PROBABILITY, None),
            "D_age": (NUMBER, None),
            "R2_D_age": (PROBABILITY, None),
            "fit_status": (ENUM, frozenset(R2D_FIT_STATUSES)),
            "convergence": (ENUM, _CONVERGENCE),
            "weak_identification": (BOOLEAN, None),
        },
        "forest_hr_ci.csv": {
            **identity,
            "endpoint": (IDENTITY, None),
            **counts,
            **states,
            "hr": (NUMBER, None),
            "ci_low": (NUMBER, None),
            "ci_high": (NUMBER, None),
            "p": (PROBABILITY, None),
            **fit,
            "score_sd": (NUMBER, None),
            "hr_estimator": (ENUM, _ESTIMATORS),
            "design_condition_number": (NUMBER, None),
        },
        "ph_assumption_tests.csv": {
            **identity,
            "primary_endpoint": (IDENTITY, None),
            **counts,
            **states,
            "ph_representation": (ENUM, _PH_REPRESENTATIONS),
            "ph_p": (PROBABILITY, None),
            "ph_status": (ENUM, frozenset(ED8_PH_STATUSES)),
            "ph_error": (TEXT, None),
            "q_p": (PROBABILITY, None),
            "multiplicity_planned_n": (COUNT, None),
            "multiplicity_estimable_n": (COUNT, None),
            "multiplicity_failed_n": (COUNT, None),
            "multiplicity_adjustment_policy": (ENUM, frozenset({ED8_ADJUSTMENT_POLICY})),
        },
        "robust_validation.csv": {
            **identity,
            "endpoint": (IDENTITY, None),
            **counts,
            **states,
            "method": (ENUM, frozenset({ROBUST_METHOD})),
            "hr_unit": (ENUM, frozenset({ROBUST_UNIT})),
            "robust_hr": (NUMBER, None),
            "robust_ci_low": (NUMBER, None),
            "robust_ci_high": (NUMBER, None),
            "robust_p": (PROBABILITY, None),
            "robust_fit_status": (ENUM, frozenset(ROBUST_FIT_STATUSES)),
            "robust_fit_error": (TEXT, None),
            "fit_rung": (ENUM, rungs),
            "convergence": (ENUM, _CONVERGENCE),
            "weak_identification": (BOOLEAN, None),
            "inference_status": (ENUM, _INFERENCE_STATUSES),
            "covariance_estimator": (ENUM, frozenset({"model_based"})),
            "covariance_status": (ENUM, frozenset({"working_model_generated_covariate"})),
            "has_tied_event_times": (BOOLEAN, None),
            "provisional_sandwich_status": (ENUM, _SANDWICH_STATUSES),
            "robust_hr_ratio": (NUMBER, None),
            "age_basis_degree": (SETTING, float(robust.age_basis_degree)),
            "quantile_min": (SETTING, float(robust.quantile_min)),
            "quantile_max": (SETTING, float(robust.quantile_max)),
            "quantile_count": (SETTING, float(robust.quantile_count)),
            "quantile_crossing_row_fraction": (PROBABILITY, None),
            "quantile_plateau_row_fraction": (PROBABILITY, None),
            "quantile_lower_tail_fraction": (PROBABILITY, None),
            "quantile_upper_tail_fraction": (PROBABILITY, None),
            "percentile_sd": (NUMBER, None),
            "robust_transform_sd": (NUMBER, None),
            "score_tied_row_fraction": (PROBABILITY, None),
            "score_residual_sd": (NUMBER, None),
            "degenerate_score": (BOOLEAN, None),
        },
    }
    return rules[filename]


def _numeric(series: pd.Series) -> np.ndarray | None:
    """Return the column as floats if every value is a number or missing, else ``None``."""
    if pd.api.types.is_bool_dtype(series):
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=float)
    values = []
    for value in series:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            values.append(np.nan)
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
            value, (bool, np.bool_)
        ):
            values.append(float(value))
        else:
            return None
    return np.asarray(values, dtype=float)


def _route(table: pd.DataFrame, bad: np.ndarray, inside_rows: int) -> str:
    rows = np.flatnonzero(bad)
    if not len(rows):
        return "unknown"
    return "in-repository" if rows[0] < inside_rows else "external"


def require_column_contract(
    table: pd.DataFrame,
    filename: str,
    analysis: AnalysisConfig,
    *,
    inside_rows: int,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Fail unless every column of every row has its declared kind.

    Args:
        table: The merged table, with ``inside_rows`` in-repository rows followed by external rows.
        filename: The published table's name.
        analysis: Effective configuration (rung names, fixed attacks, robust settings).
        inside_rows: How many leading rows came from the in-repository table.
        skip: Columns the caller recomputes afterwards and checks then (the PH family).

    Raises:
        ValueError: With a message naming the table, the route of the first offending row, and the
            column.
    """
    rules = column_rules(filename, analysis)
    if set(rules) != set(table.columns):
        raise ValueError(f"{filename} columns differ from their declared column contract")

    def fail(column: str, bad: np.ndarray, problem: str) -> None:
        if bad.any():
            route = _route(table, bad, inside_rows)
            raise ValueError(f"{route} {filename} column {column} {problem}")

    for column, (kind, detail) in rules.items():
        series = table[column]
        if kind == IDENTITY or column in skip:
            continue
        if kind == TEXT:
            fail(
                column,
                ~series.map(lambda v: isinstance(v, str) or pd.isna(v)).to_numpy(),
                "is not text",
            )
            continue
        if kind == BOOLEAN:
            fail(
                column,
                ~series.map(lambda v: isinstance(v, (bool, np.bool_))).to_numpy(),
                "is not a boolean on every row",
            )
            continue
        if kind == ENUM:
            allowed = cast_set(detail)
            fail(
                column,
                ~series.map(lambda v, a=allowed: _member(v, a)).to_numpy(),
                "holds an undeclared value",
            )
            continue
        values = _numeric(series)
        if values is None:
            raise ValueError(
                f"{_route(table, np.ones(len(table), bool), inside_rows)} {filename} column "
                f"{column} does not parse as numbers"
            )
        fail(column, np.isinf(values), "is infinite")
        if kind == COUNT:
            fail(
                column,
                np.isnan(values) | (values < 0) | (values != np.floor(values)),
                "is not a nonnegative integral count on every row",
            )
        elif kind == PROBABILITY:
            fail(column, (values < 0) | (values > 1), "lies outside [0, 1]")
        elif kind == SIGNED_UNIT:
            fail(column, (values < -1) | (values > 1), "lies outside [-1, 1]")
        elif kind == SETTING:
            fail(
                column,
                values != float(cast(float, detail)),
                "differs from the effective configuration",
            )
    if {"n", "n_events"} <= set(rules):
        n = table["n"].to_numpy(dtype=float)
        events = table["n_events"].to_numpy(dtype=float)
        fail("n_events", events > n, "exceeds n")
    _require_fixed_labels(table, filename, analysis, inside_rows)
    if "orient" in rules:
        expected = [analysis.pyaging.clocks[clock].orientation for clock in table["clock"]]
        fail(
            "orient",
            table["orient"].to_numpy(dtype=float) != np.asarray(expected, float),
            "differs from the clock declaration",
        )


def cast_set(detail: object) -> frozenset[object]:
    """Return a declared vocabulary."""
    if not isinstance(detail, frozenset):
        raise TypeError("an enumerated column needs a frozenset vocabulary")
    return detail


def _member(value: object, allowed: frozenset[object]) -> bool:
    if isinstance(value, float) and np.isnan(value):
        return False
    return value in allowed


def _require_fixed_labels(
    table: pd.DataFrame, filename: str, analysis: AnalysisConfig, inside_rows: int
) -> None:
    """Every fixed state, attack and dose label must be the configured one for its row."""
    states = fixed_score_states(analysis.fixed_attacks)
    labels = fixed_attack_labels(analysis.fixed_attacks)
    if {"score_state", "attack_method", "candidate"} <= set(table.columns):
        observed = list(
            table[["score_state", "attack_method", "candidate"]].itertuples(index=False, name=None)
        )
        bad = np.array(
            [states.get(state) != (method, candidate) for state, method, candidate in observed]
        )
    elif filename == "all_gaming_results.csv":
        bad = np.array(
            [
                labels.get(method) != variant
                for method, variant in zip(table["method"], table["attacked_variant"], strict=True)
            ]
        )
    elif filename == "gaming_sweeps.csv":
        bad = np.array(
            [
                _SWEEP_LABELS.get(method) != label
                for method, label in zip(table["method"], table["dose_label"], strict=True)
            ]
        )
    elif filename == "r2d_results.csv":
        fixed = {method: candidate for method, candidate in states.values()}
        expected = [
            fixed.get(method) if kind == "fixed" else _SWEEP_LABELS.get(method)
            for kind, method in zip(table["state_kind"], table["method"], strict=True)
        ]
        bad = ~table["dose_label"].eq(expected).to_numpy()
    else:
        return
    if bad.any():
        raise ValueError(
            f"{_route(table, bad, inside_rows)} {filename} has a fixed-attack or dose label "
            "other than the configured one"
        )


_FRAME = ["dataset", "clock"]
_ESTIMATOR_BY_STATE = {
    "original": NUMERICAL_ESTIMATOR,
    "monotone": NUMERICAL_ESTIMATOR,
    "age_blend": AGE_BLEND_ESTIMATOR,
}
"""Estimator that each fixed state's HR must come from, as the producers declare it."""


def _frame_values(table: pd.DataFrame, rows: pd.Series, column: str) -> pd.Series:
    selected = table.loc[rows.to_numpy(), [*_FRAME, column]]
    if selected.duplicated(_FRAME).any():
        raise ValueError(f"a frame repeats a fixed-state {column} row")
    return selected.set_index(_FRAME)[column]


def _require_same_label(left: pd.Series, right: pd.Series, what: str) -> None:
    """Require one label (status, convergence, rung, estimator) per frame in both tables."""
    right = right.reindex(left.index)
    same = left.eq(right) | (left.isna() & right.isna())
    if not same.all():
        raise ValueError(f"{what} disagree for frames {list(left.index[~same])}")


def _require_same_hr(left: pd.Series, right: pd.Series, what: str) -> None:
    """Require two copies of one HR to agree; a non-finite comparison never passes.

    Where either table reports an estimable (finite) value the other must too, both must
    be positive, and their log ratio must be finite and within :data:`HR_TOLERANCE`.
    """
    right = right.reindex(left.index)
    first = left.to_numpy(dtype=float)
    second = right.to_numpy(dtype=float)
    finite_first, finite_second = np.isfinite(first), np.isfinite(second)
    if (finite_first != finite_second).any():
        frame = left.index[finite_first != finite_second][0]
        raise ValueError(
            f"{what}: one table has an estimable HR where the other has none ({frame})"
        )
    a, b = first[finite_first], second[finite_first]
    if ((a <= 0) | (b <= 0)).any():
        raise ValueError(f"{what}: an HR is not positive")
    with np.errstate(all="ignore"):
        distance = np.abs(np.log(a / b))
    if not np.isfinite(distance).all() or (distance > HR_TOLERANCE).any():
        frame = left.index[finite_first][
            int(np.nanargmax(np.where(np.isfinite(distance), distance, np.inf)))
        ]
        raise ValueError(f"{what} disagree for frame {frame}")


def _require_invariant(
    table: pd.DataFrame, rows: pd.Series, column: str, anchor: pd.Series, what: str
) -> None:
    """Require every selected row's value to equal its frame's anchor exactly (or both missing)."""
    selected = table.loc[rows.to_numpy(), [*_FRAME, column]]
    expected = anchor.reindex(pd.MultiIndex.from_frame(selected[_FRAME])).to_numpy(dtype=float)
    observed = selected[column].to_numpy(dtype=float)
    same = (observed == expected) | (np.isnan(observed) & np.isnan(expected))
    if not same.all():
        frame = tuple(selected[_FRAME].to_numpy()[~same][0])
        raise ValueError(f"{what} is not invariant for frame {frame}")


VALUE_TOLERANCE = 1e-12
"""Largest relative difference between two copies of one P value or CI bound."""


def _require_same_value(
    left: pd.Series, right: pd.Series, what: str, *, exact: bool = False
) -> None:
    """Require two copies of one P value, CI bound or C-index to agree (or both be missing)."""
    right = right.reindex(left.index)
    first = left.to_numpy(dtype=float)
    second = right.to_numpy(dtype=float)
    missing = np.isnan(first) | np.isnan(second)
    if (np.isnan(first) != np.isnan(second)).any():
        raise ValueError(f"{what}: one table has a value where the other has none")
    a, b = first[~missing], second[~missing]
    if exact:
        disagree = a != b
    else:
        disagree = np.abs(a - b) > VALUE_TOLERANCE * np.maximum(1.0, np.abs(a))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or disagree.any():
        frame = left.index[~missing][int(np.argmax(disagree))] if disagree.any() else None
        raise ValueError(f"{what} disagree for frame {frame}")


def require_delivered_variants_consistent(variants: pd.DataFrame, sweeps: pd.DataFrame) -> None:
    """Cross-check every delivered fixed-attack row of a declared frame against the sweeps.

    The delivered fixed-attack table also holds variants outside the configured fixed attacks
    (for MESA ``log1p_x1``, ``w=0.5`` and ``w=0.8``). Each row's original HR, P and C must equal
    the frame's dose-0 sweep point. A monotone variant (``log1p_x<k>``, a numerical Cox fit
    like the sweep) must equal the log1p sweep at dose ``k`` in HR, P and C. An age-blend
    variant is the analytic reparameterization while its sweep point is a numerical Cox fit,
    so only the C-index, which depends on the score alone, is compared at its weight.

    Raises:
        ValueError: If a variant has no sweep point at its dose or any quantity differs.
    """
    keyed = sweeps.set_index([*_FRAME, "method", "dose"])
    for row in variants.to_dict("records"):
        frame = (row["dataset"], row["clock"])
        method, dose = fixed_state_dose(str(row["method"]), str(row["attacked_variant"]))
        sweep_method = "log1p" if method == "monotone" else "age_blend"
        try:
            at_zero = keyed.loc[(*frame, "log1p", 0.0)]
            at_dose = keyed.loc[(*frame, sweep_method, float(dose))]
        except KeyError as error:
            raise ValueError(
                f"delivered variant {row['attacked_variant']} of {frame} has no sweep point"
            ) from error
        checks = [
            ("original HR", "hr", row["original_HR"], at_zero["HR"]),
            ("original P", "value", row["original_p"], at_zero["p"]),
            ("original C", "exact", row["original_C"], at_zero["C"]),
            (f"{row['attacked_variant']} C", "exact", row["attacked_C"], at_dose["C"]),
        ]
        if method == "monotone":
            checks += [
                (f"{row['attacked_variant']} HR", "hr", row["attacked_HR"], at_dose["HR"]),
                (f"{row['attacked_variant']} P", "value", row["attacked_p"], at_dose["p"]),
            ]
        for what, kind, delivered, swept in checks:
            index = pd.MultiIndex.from_tuples([frame])
            left = pd.Series([float(delivered)], index=index)
            right = pd.Series([float(swept)], index=index)
            label = f"delivered {what} (fixed-attack vs sweep)"
            if kind == "hr":
                _require_same_hr(left, right, label)
            else:
                _require_same_value(left, right, label, exact=kind == "exact")


def _require_counts(tables: Mapping[str, pd.DataFrame]) -> None:
    counts = []
    for filename in _COUNT_TABLES:
        frame_counts = tables[filename].groupby(_FRAME)[["n", "n_events"]]
        if (frame_counts.nunique() > 1).any(axis=None):
            raise ValueError(f"{filename} carries more than one n or n_events for a frame")
        first = frame_counts.first()
        first.columns = [f"{filename}:{column}" for column in first.columns]
        counts.append(first)
    joined = pd.concat(counts, axis=1)
    for column in ("n", "n_events"):
        values = joined[[name for name in joined.columns if name.endswith(f":{column}")]]
        differing = values.nunique(axis=1) != 1
        if differing.any():
            raise ValueError(
                f"{column} differs between tables for frames {list(values.index[differing])}"
            )


def _require_declared_estimators(gaming: pd.DataFrame, forest: pd.DataFrame) -> None:
    """Each fixed state's estimator label must be the one its method implies."""
    for state, estimator in _ESTIMATOR_BY_STATE.items():
        rows = forest["score_state"].eq(state)
        estimable = rows & forest["fit_status"].isin(REPORTABLE_FINITE_FIT_STATUSES)
        labels = forest.loc[rows, "hr_estimator"]
        if (
            not forest.loc[estimable, "hr_estimator"].eq(estimator).all()
            or not (labels.eq(estimator) | labels.isna()).all()
        ):
            raise ValueError(f"forest {state} rows must use the {estimator} estimator")
        if state == "original":
            continue
        rows = gaming["method"].eq(state)
        estimable = rows & gaming["fit_status"].isin(REPORTABLE_FINITE_FIT_STATUSES)
        labels = gaming.loc[rows, "attacked_hr_estimator"]
        if (
            not gaming.loc[estimable, "attacked_hr_estimator"].eq(estimator).all()
            or not (labels.eq(estimator) | labels.isna()).all()
        ):
            raise ValueError(f"fixed-attack {state} rows must use the {estimator} estimator")


def require_cross_table_consistency(
    tables: Mapping[str, pd.DataFrame], analysis: AnalysisConfig
) -> None:
    """Require each frame's counts, fit labels, fixed-state HRs and invariants to agree.

    Before comparing any HR, the function checks for each frame that:

    - ``n`` and ``n_events`` take one value across every table;
    - each fixed state's estimator is the one its method implies (numerical Cox for the original and
      monotone states, the analytic reparameterization for the age blend);
    - the fixed-attack and forest tables report the same fit status, convergence, rung and estimator
      for each attacked state, and the same convergence and rung for the original score.

    It then requires the original HR to agree across the fixed-attack table, the forest table and
    both sweeps' dose-0 points. Each attacked HR must agree between the fixed-attack and forest
    tables, and the monotone HR must agree with its log1p sweep point. Quantities that a monotone
    transform cannot change must match exactly. Every log1p sweep point and the monotone state keep
    the original C-index. Every original, monotone and log1p row of the R²_D table keeps the
    original D, R²_D and signed R²_D. The analytic age-blend state keeps the original Wald P value
    in both tables.

    Raises:
        ValueError: On any disagreement, or a comparison that is not finite.
    """
    _require_counts(tables)
    gaming = tables["all_gaming_results.csv"]
    forest = tables["forest_hr_ci.csv"]
    sweeps = tables["gaming_sweeps.csv"]
    r2d = tables["r2d_results.csv"]
    _require_declared_estimators(gaming, forest)
    original_rows = forest["score_state"].eq("original")
    for method in fixed_attack_labels(analysis.fixed_attacks):
        rows = gaming["method"].eq(method)
        state = forest["score_state"].eq(method)
        for gaming_column, forest_column in (
            ("fit_status", "fit_status"),
            ("attacked_convergence", "convergence"),
            ("attacked_fit_rung", "fit_rung"),
            ("attacked_hr_estimator", "hr_estimator"),
        ):
            _require_same_label(
                _frame_values(gaming, rows, gaming_column),
                _frame_values(forest, state, forest_column),
                f"{method} {forest_column} (fixed-attack vs forest)",
            )
        for gaming_column, forest_column in (
            ("original_convergence", "convergence"),
            ("original_fit_rung", "fit_rung"),
        ):
            _require_same_label(
                _frame_values(gaming, rows, gaming_column),
                _frame_values(forest, original_rows, forest_column),
                f"original {forest_column} (fixed-attack vs forest)",
            )
    original = _frame_values(forest, original_rows, "hr")
    for method in fixed_attack_labels(analysis.fixed_attacks):
        rows = gaming["method"].eq(method)
        _require_same_hr(
            _frame_values(gaming, rows, "original_HR"),
            original,
            "original HRs (fixed-attack vs forest)",
        )
        _require_same_hr(
            _frame_values(gaming, rows, "attacked_HR"),
            _frame_values(forest, forest["score_state"].eq(method), "hr"),
            f"{method} HRs (fixed-attack vs forest)",
        )
    for sweep in ("log1p", "age_blend"):
        at_zero = sweeps["method"].eq(sweep) & sweeps["dose"].eq(0.0)
        _require_same_hr(
            original,
            _frame_values(sweeps, at_zero, "HR"),
            f"original HRs (forest vs {sweep} sweep at dose 0)",
        )
    method, candidate = fixed_score_states(analysis.fixed_attacks)["monotone"]
    _, dose = fixed_state_dose(method, candidate)
    at_dose = sweeps["method"].eq("log1p") & sweeps["dose"].eq(dose)
    _require_same_hr(
        _frame_values(forest, forest["score_state"].eq("monotone"), "hr"),
        _frame_values(sweeps, at_dose, "HR"),
        "monotone HRs (forest vs sweep)",
    )
    monotone_rows = gaming["method"].eq("monotone")
    original_c = _frame_values(gaming, monotone_rows, "original_C").astype(float)
    for method in fixed_attack_labels(analysis.fixed_attacks):
        _require_invariant(
            gaming,
            gaming["method"].eq(method),
            "original_C",
            original_c,
            "the original C-index (fixed-attack table)",
        )
    _require_invariant(gaming, monotone_rows, "attacked_C", original_c, "the monotone C-index")
    # P values, CIs and C-indices that two tables both carry for one state must agree.
    for method in fixed_attack_labels(analysis.fixed_attacks):
        rows = gaming["method"].eq(method)
        state = forest["score_state"].eq(method)
        for gaming_column, forest_column in (
            ("attacked_p", "p"),
            ("attacked_CI_low", "ci_low"),
            ("attacked_CI_high", "ci_high"),
        ):
            _require_same_value(
                _frame_values(gaming, rows, gaming_column).astype(float),
                _frame_values(forest, state, forest_column).astype(float),
                f"{method} {forest_column} (fixed-attack vs forest)",
            )
        _, fixed_dose = fixed_state_dose(*fixed_score_states(analysis.fixed_attacks)[method])
        sweep_method = "log1p" if method == "monotone" else "age_blend"
        at_fixed = sweeps["method"].eq(sweep_method) & sweeps["dose"].eq(fixed_dose)
        _require_same_value(
            _frame_values(gaming, rows, "attacked_C").astype(float),
            _frame_values(sweeps, at_fixed, "C").astype(float),
            f"{method} C-index (fixed-attack vs sweep at its dose)",
            exact=True,
        )
        if method == "monotone":
            _require_same_value(
                _frame_values(gaming, rows, "attacked_p").astype(float),
                _frame_values(sweeps, at_fixed, "p").astype(float),
                "monotone P (fixed-attack vs sweep at its dose)",
            )
    for sweep in ("log1p", "age_blend"):
        at_zero = sweeps["method"].eq(sweep) & sweeps["dose"].eq(0.0)
        _require_same_value(
            _frame_values(forest, original_rows, "p").astype(float),
            _frame_values(sweeps, at_zero, "p").astype(float),
            f"original P (forest vs {sweep} sweep at dose 0)",
        )
    _require_invariant(
        sweeps, sweeps["method"].eq("log1p"), "C", original_c, "the log1p sweep C-index"
    )
    r2d_original = r2d["state_kind"].eq("fixed") & r2d["method"].eq("original")
    rank_invariant = r2d["method"].isin(["original", "monotone", "log1p"])
    for column in ("D", "R2_D", "signed_R2_D"):
        anchor = _frame_values(r2d, r2d_original, column).astype(float)
        _require_invariant(r2d, rank_invariant, column, anchor, f"R2_D table {column}")
    original_p = _frame_values(forest, original_rows, "p").astype(float)
    analytic = forest["score_state"].eq("age_blend") & forest["hr_estimator"].eq(
        AGE_BLEND_ESTIMATOR
    )
    _require_invariant(forest, analytic, "p", original_p, "the analytic age-blend Wald P (forest)")
    blend = gaming["method"].eq("age_blend") & gaming["attacked_hr_estimator"].eq(
        AGE_BLEND_ESTIMATOR
    )
    _require_invariant(
        gaming,
        blend,
        "attacked_p",
        _frame_values(gaming, gaming["method"].eq("age_blend"), "original_p").astype(float),
        "the analytic age-blend Wald P (fixed-attack)",
    )
    for method in fixed_attack_labels(analysis.fixed_attacks):
        _require_invariant(
            gaming,
            gaming["method"].eq(method),
            "original_p",
            original_p,
            "the original Wald P (fixed-attack vs forest)",
        )


__all__ = [
    "HR_TOLERANCE",
    "VALUE_TOLERANCE",
    "column_rules",
    "require_column_contract",
    "require_cross_table_consistency",
    "require_delivered_variants_consistent",
]
