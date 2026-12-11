"""Validation and matrix projection for the long fixed-state PH source.

These checks run whenever a panel is rendered, independently of ``make verify``, which
compares reproduced outputs and would reproduce a deterministic error unchanged.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
    declared_scope,
)
from hrgaming.frame_grid import table_fixed_states

ED8_STATE_ORDER = ("original", "monotone", "age_blend")


def ed8_planned_family_n() -> int:
    """Return the size of the planned PH test family, declared frames times fixed states.

    ``config/analysis/scope.yaml`` sets the frame count. It includes the external frames,
    whose raw PH P values join the single Benjamini-Hochberg family.
    """
    return declared_scope().expected_frames * len(ED8_STATE_ORDER)


ED8_ADJUSTMENT_POLICY = "planned_family_failed_p_equals_1_q_not_displayed"
ED8_PH_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "ph_p",
    "ph_status",
    "ph_error",
    "q_p",
    "multiplicity_planned_n",
    "multiplicity_estimable_n",
    "multiplicity_failed_n",
    "multiplicity_adjustment_policy",
)
ED8_PH_STATUSES = ("ok", "not_identifiable", "fit_failed", "invalid_result")
# The recomputation below passes the same p values through the same statsmodels routine,
# so the two agree up to floating-point summation order.
_BH_TOLERANCE = 1e-14


def _probability(value: object, name: str) -> float:
    # bool is a Real and would pass as 0 or 1, so reject it explicitly.
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain probabilities or missing values")
    number = float(value)
    # This catches a chi-square statistic in a p column, which would read as significance.
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must contain probabilities in [0, 1]")
    return number


def _integer_columns(
    frame: pd.DataFrame, columns: tuple[str, ...], *, nonnegative: bool = False
) -> None:
    """Coerce integer-valued columns in place, rejecting bools and non-integers."""
    qualifier = "nonnegative " if nonnegative else ""
    for column in columns:
        values = []
        for value in frame[column]:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
                or float(value) != np.floor(float(value))
                or (nonnegative and float(value) < 0)
            ):
                raise ValueError(f"{column} must contain {qualifier}integers")
            values.append(int(value))
        frame[column] = values


def _check_schema(source: pd.DataFrame) -> None:
    if not isinstance(source, pd.DataFrame) or tuple(source.columns) != ED8_PH_COLUMNS:
        raise ValueError("PH source columns must match the exact long schema")


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame["ph_status"].isin(ED8_PH_STATUSES).all():
        raise ValueError("PH source contains an unknown status")
    # This catches a row relabelled into the wrong experimental arm, and a producer that
    # adds a best-of-k selection step.
    table_fixed_states(
        frame,
        method_column="attack_method",
        message="PH source must use exact fixed state candidates",
    )
    # Recompute modality and endpoint from the declaration. This catches a mislabelled
    # cohort, which would pool incomparable endpoints into one BH family.
    modalities, endpoints = declared_frame_modalities(), declared_dataset_endpoints()
    expected_modalities = [
        modalities[(dataset, clock)]
        for dataset, clock in zip(frame["dataset"], frame["clock"], strict=True)
    ]
    if (
        not frame["modality"].eq(expected_modalities).all()
        or not frame["endpoint"].eq(frame["dataset"].map(endpoints)).all()
    ):
        raise ValueError("PH source frame metadata is invalid")
    _integer_columns(frame, ("n", "n_events"))
    # Events are a subset of a nonempty sample. This catches a join that multiplied rows.
    if (
        (frame["n"] <= 0).any()
        or (frame["n_events"] < 0).any()
        or (frame["n_events"] > frame["n"]).any()
    ):
        raise ValueError("PH source counts are invalid")
    frame["ph_p"] = frame["ph_p"].map(lambda x: _probability(x, "ph_p"))
    frame["q_p"] = frame["q_p"].map(lambda x: _probability(x, "q_p"))
    # The coherence test in _check_fit_rows is `.eq("")`, which is False for a non-string.
    # Without this check, a non-ok row carrying a numeric "reason" would pass with no valid
    # failure reason.
    errors = frame["ph_error"].fillna("")
    if not errors.map(lambda x: isinstance(x, str)).all():
        raise ValueError("ph_error must contain strings")
    frame["ph_error"] = errors.str.strip()
    _integer_columns(
        frame,
        ("multiplicity_planned_n", "multiplicity_estimable_n", "multiplicity_failed_n"),
        nonnegative=True,
    )
    if (
        frame["multiplicity_adjustment_policy"].isna().any()
        or not frame["multiplicity_adjustment_policy"]
        .map(lambda value: isinstance(value, str))
        .all()
    ):
        raise ValueError("multiplicity adjustment policy must contain nonmissing strings")
    return frame


def _check_fit_rows(frame: pd.DataFrame) -> None:
    ok = frame["ph_status"].eq("ok")
    # This catches a stale p or q left on a row whose test failed, which would plot as real.
    if frame.loc[ok, ["ph_p", "q_p"]].isna().any(axis=None) or frame.loc[
        ~ok, ["ph_p", "q_p"]
    ].notna().any(axis=None):
        raise ValueError("PH p/q/status/error coherence is invalid")
    # This catches a producer that swallowed an exception and emitted a test anyway.
    if frame.loc[ok, "ph_error"].ne("").any() or frame.loc[~ok, "ph_error"].eq("").any():
        raise ValueError("PH p/q/status/error coherence is invalid")


def _check_coverage(frame: pd.DataFrame, keys: tuple[tuple[str, str], ...]) -> None:
    # Coverage is checked against the declared frame keys, not a hardcoded total. Full
    # coverage implies the row count (declared frames times three states), so an expanded
    # declaration passes instead of failing.
    if frame.duplicated(["dataset", "clock", "score_state"]).any():
        raise ValueError("PH source contains duplicate state rows")
    actual = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    if set(actual) != set(keys):
        raise ValueError("PH source must contain every canonical frame")
    for _, rows in frame.groupby(["dataset", "clock"]):
        # Check both count and identity, so a duplicated state cannot mask a missing one.
        if len(rows) != 3 or set(rows["score_state"]) != set(ED8_STATE_ORDER):
            raise ValueError("PH source must contain exactly three states per frame")
        # Within one cohort and clock, n and endpoint cannot vary. This catches a bad merge key.
        if any(
            rows[c].nunique(dropna=False) != 1 for c in ("modality", "endpoint", "n", "n_events")
        ):
            raise ValueError("PH frame metadata must be consistent")
    for dataset in ("TCGA-SKCM", "TCGA-NORMAL"):
        expected_clocks = {clock for cohort, clock in keys if cohort == dataset}
        tcga = frame.loc[frame["dataset"].eq(dataset)]
        if set(tcga["clock"]) != expected_clocks or any(
            tcga[column].nunique(dropna=False) != 1 for column in ("n", "n_events")
        ):
            raise ValueError(f"{dataset} PH frames must share one patient and event count")


def _check_bh_family(frame: pd.DataFrame, keys: tuple[tuple[str, str], ...]) -> None:
    """Recompute the whole Benjamini-Hochberg q-value family and compare it with the source."""
    # This is the main check. The ED8 q values must form one BH family over every frame and
    # state jointly. The function rebuilds them from ph_p with multipletests, independently
    # of how calculate_ph_tests.py formed them. It catches an adjustment run per score state
    # (three declared-frame families), per modality, or with the wrong method. Each of these
    # gives smaller q values, and so more "significant" PH violations, and each is
    # deterministic, so make verify would reproduce the error unchanged.
    #
    # A planned test that failed enters the BH adjustment with p = 1, while its raw p and
    # displayed q stay missing. The denominator therefore does not depend on which fits
    # converged, and a failure is not presented as null evidence.
    planned_n = len(keys) * len(ED8_STATE_ORDER)
    if len(frame) != planned_n:
        raise ValueError(f"PH planned family declaration must contain exactly {planned_n} tests")
    finite = frame["ph_p"].notna().to_numpy()
    expected_q = np.full(planned_n, np.nan)
    adjusted = multipletests(frame["ph_p"].fillna(1.0), method="fdr_bh")[1]
    expected_q[finite] = adjusted[finite]
    if not np.allclose(frame["q_p"], expected_q, rtol=0, atol=_BH_TOLERANCE, equal_nan=True):
        raise ValueError("q values must equal one BH adjustment family")
    estimable_n = int(finite.sum())
    failed_n = planned_n - estimable_n
    expected_audit = {
        "multiplicity_planned_n": planned_n,
        "multiplicity_estimable_n": estimable_n,
        "multiplicity_failed_n": failed_n,
        "multiplicity_adjustment_policy": ED8_ADJUSTMENT_POLICY,
    }
    for column, expected in expected_audit.items():
        if not frame[column].eq(expected).all():
            raise ValueError(f"{column} must match the complete planned PH family")
    if (
        not frame["multiplicity_planned_n"]
        .eq(frame["multiplicity_estimable_n"] + frame["multiplicity_failed_n"])
        .all()
    ):
        raise ValueError("PH multiplicity audit counts are internally inconsistent")


def _order_ph(frame: pd.DataFrame) -> pd.DataFrame:
    key_order = {key: i for i, key in enumerate(declared_frame_keys())}
    actual = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    state_order = {state: i for i, state in enumerate(ED8_STATE_ORDER)}
    return (
        frame.assign(_f=[key_order[k] for k in actual], _s=frame["score_state"].map(state_order))
        .sort_values(["_f", "_s"], kind="mergesort")
        .drop(columns=["_f", "_s"])
        .reset_index(drop=True)
        .loc[:, ED8_PH_COLUMNS]
    )


def validate_ph_source(
    source: pd.DataFrame, *, frame_keys: tuple[tuple[str, str], ...] | None = None
) -> pd.DataFrame:
    """Return a validated copy of the PH family in canonical order.

    Args:
        source: The raw long fixed-state PH source table.
        frame_keys: Frames of the BH family. The default is the publication inventory. The
            stage 04 PH producer passes only its in-repository frames.

    Returns:
        The validated table, with one row per declared frame and score state.

    Raises:
        ValueError: If any schema, invariant, coverage, or BH contract is violated.
    """
    keys = declared_frame_keys() if frame_keys is None else tuple(frame_keys)
    if frame_keys is None and len(keys) * len(ED8_STATE_ORDER) != ed8_planned_family_n():
        raise ValueError("PH planned family differs from the declared scope")
    _check_schema(source)
    frame = _normalize(source.copy(deep=True))
    _check_fit_rows(frame)
    _check_coverage(frame, keys)
    # This runs after _check_fit_rows. The planned family always has every row, but the
    # displayed q mask is coherent only once p and q presence agree with ph_status.
    _check_bh_family(frame, keys)
    return _order_ph(frame)


def ph_matrices(source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pivot validated long PH rows into state-column p, q, and status matrices."""
    frame = validate_ph_source(source)
    index = ["dataset", "modality", "clock", "endpoint", "n", "n_events"]
    canonical_index = pd.MultiIndex.from_frame(frame[index].drop_duplicates())

    def matrix(value: str) -> pd.DataFrame:
        return (
            frame.pivot(index=index, columns="score_state", values=value)
            .reindex(canonical_index)
            .reindex(columns=ED8_STATE_ORDER)
            .reset_index()
        )

    return matrix("ph_p"), matrix("q_p"), matrix("ph_status")


__all__ = [
    "ED8_ADJUSTMENT_POLICY",
    "ED8_PH_COLUMNS",
    "ED8_PH_STATUSES",
    "ED8_STATE_ORDER",
    "ed8_planned_family_n",
    "ph_matrices",
    "validate_ph_source",
]
