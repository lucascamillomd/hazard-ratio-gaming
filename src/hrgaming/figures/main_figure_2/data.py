"""Validators for the fixed-effect and conditional-percentile Figure 2 sources.

These checks run when a panel is rendered and are independent of ``make verify``.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.configuration import RobustHrConfig, load_analysis
from hrgaming.core.hr_metrics import (
    CONVERGED,
    NOT_CONVERGED,
    WEAKLY_IDENTIFIED,
    reportable_finite_estimate_mask,
)
from hrgaming.figures.common.registry import METHODS, MethodSpec, main_eligible_methods
from hrgaming.frame_grid import FIXED_STATE_METHODS, table_fixed_candidates, table_fixed_states

EFFECTS_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "method",
    "candidate",
    "original_HR",
    "original_p",
    "original_C",
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
    "fit_status",
    "fit_error",
    "log10_hr_ratio",
    "delta_c",
)
ORIGINAL_CONVERGENCE_COLUMN = "original_convergence"
"""Convergence of the original-score Standard fit, one fit per analysis frame."""
EFFECTS_SOURCE_COLUMNS = (*EFFECTS_COLUMNS, ORIGINAL_CONVERGENCE_COLUMN)
"""Stage 06 effects schema, the effect columns plus the original-score fit status.

The two joint-hack HR-ratio assets project to :data:`EFFECTS_COLUMNS`; only the
standard-versus-robust panel carries the status of its original-score fits.
"""
ORIGINAL_CONVERGENCE_VALUES = (CONVERGED, NOT_CONVERGED)
"""Convergence states of a reportable original fit. A nonestimable fit has no finite HR."""
from hrgaming.sensitivity.robust_validation import (
    METHOD as _ROBUST_METHOD,
)
from hrgaming.sensitivity.robust_validation import (
    ROBUST_VALIDATION_COLUMNS as ROBUST_COLUMNS,
)
from hrgaming.sensitivity.robust_validation import (
    UNIT as _ROBUST_UNIT,
)

PRIMARY_FIT_STATUSES = ("ok", WEAKLY_IDENTIFIED, "fit_failed", "nonestimable", "nonfinite")
ROBUST_FIT_STATUSES = (
    "ok",
    WEAKLY_IDENTIFIED,
    "invalid_analysis_frame",
    "not_identifiable",
    "no_within_age_variation",
    "constant_score",
    "fit_failed",
    "nonfinite_estimate",
    "invalid_result",
)
# Cohort facts that every row from one analysis frame must share.
_FRAME_METADATA = ("modality", "endpoint", "n", "n_events")
_BASELINE = ("original_HR", "original_p", "original_C")
_ATTACKED = (
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
    "log10_hr_ratio",
    "delta_c",
)
_ROBUST_ESTIMATES = ("robust_hr", "robust_ci_low", "robust_ci_high", "robust_p")
_ROBUST_DIAGNOSTICS = (
    "age_basis_degree",
    "quantile_min",
    "quantile_max",
    "quantile_count",
    "quantile_crossing_row_fraction",
    "quantile_plateau_row_fraction",
    "quantile_lower_tail_fraction",
    "quantile_upper_tail_fraction",
    "percentile_sd",
    "robust_transform_sd",
    "score_tied_row_fraction",
    "score_residual_sd",
)
_DERIVED_TOLERANCE = 1e-12


def _copy_exact(
    frame: pd.DataFrame, columns: tuple[str, ...], label: str, *alternatives: tuple[str, ...]
) -> pd.DataFrame:
    # Without this guard, a non-DataFrame input fails later with an unrelated AttributeError.
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{label} must be a DataFrame")
    if tuple(frame.columns) not in (columns, *alternatives):
        raise ValueError(f"{label} must have exact columns {list(columns)}")
    return frame.copy(deep=True)


def _integer(series: pd.Series, name: str) -> pd.Series:
    values = []
    for value in series:
        # bool is a Real and would silently pass as 0/1; reject it explicitly.
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be integer-valued")
        number = float(value)
        if not np.isfinite(number) or number != np.floor(number):
            raise ValueError(f"{name} must be integer-valued")
        values.append(int(number))
    return pd.Series(values, index=series.index, dtype=np.int64)


def _number(series: pd.Series, name: str, *, missing: bool = False) -> pd.Series:
    values = []
    for value in series:
        if pd.isna(value) and missing:
            values.append(np.nan)
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be numeric")
        else:
            number = float(value)
            if not np.isfinite(number):
                raise ValueError(f"{name} must be finite")
            values.append(number)
    return pd.Series(values, index=series.index, dtype=float)


def _counts_and_scope(frame: pd.DataFrame, label: str) -> None:
    frame["n"] = _integer(frame["n"], f"{label}.n")
    frame["n_events"] = _integer(frame["n_events"], f"{label}.n_events")
    # Events are a subset of a nonempty sample. This check catches a join that multiplied rows.
    if (
        (frame["n"] <= 0).any()
        or (frame["n_events"] < 0).any()
        or (frame["n_events"] > frame["n"]).any()
    ):
        raise ValueError(f"{label} counts are invalid")
    # The modality and endpoint are recomputed from the declaration. This catches a
    # mislabelled cohort, which would pool incomparable endpoints without any error.
    modalities, endpoints = declared_frame_modalities(), declared_dataset_endpoints()
    observed_keys = list(zip(frame["dataset"], frame["clock"], strict=True))
    if any(key not in modalities for key in observed_keys):
        raise ValueError(f"{label} must use declared frame keys")
    expected_modalities = [modalities[(dataset, clock)] for dataset, clock in observed_keys]
    if (
        not frame["modality"].eq(expected_modalities).all()
        or not frame["endpoint"].eq(frame["dataset"].map(endpoints)).all()
    ):
        raise ValueError(f"{label} must use the canonical frame inventory")


def _require_frame_constants(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    """Require metadata to be identical across rows from one analysis frame."""
    grouped = frame.groupby(["dataset", "clock"], sort=False)
    for column in columns:
        if grouped[column].nunique(dropna=False).gt(1).any():
            raise ValueError(f"{label} has inconsistent frame-level {column}")


def _coherence(
    frame: pd.DataFrame,
    status: str,
    error: str,
    estimates: list[str],
    allowed: tuple[str, ...],
    label: str,
) -> np.ndarray:
    if not frame[status].isin(allowed).all():
        raise ValueError(f"{label} contains an unknown status")
    # This string check is required. `.str.strip()` turns a number into NaN, and the
    # coherence test below uses `.eq("")`, which is False for NaN. Without the check, a
    # non-ok row with a numeric "reason" would pass with no failure reason at all.
    errors = frame[error].fillna("")
    if not errors.map(lambda x: isinstance(x, str)).all():
        raise ValueError(f"{label}.{error} must contain strings")
    errors = errors.str.strip()
    frame[error] = errors
    ok = reportable_finite_estimate_mask(frame[status]).to_numpy()
    # This catches a stale estimate left on a row whose fit failed, which would plot as real.
    if frame.loc[ok, estimates].isna().any(axis=None) or frame.loc[~ok, estimates].notna().any(
        axis=None
    ):
        raise ValueError(f"{label} non-ok estimates must be missing")
    # This catches a producer that swallowed an exception and still wrote a fit.
    if errors[ok].ne("").any() or errors[~ok].eq("").any():
        raise ValueError(f"{label} status/error coherence is invalid")
    return ok


def _sort(frame: pd.DataFrame, state_or_method: str, order: dict[str, int]) -> pd.DataFrame:
    key_order = {key: i for i, key in enumerate(declared_frame_keys())}
    keys = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    return (
        frame.assign(_f=[key_order[k] for k in keys], _o=frame[state_or_method].map(order))
        .sort_values(["_f", "_o"], kind="mergesort")
        .drop(columns=["_f", "_o"])
        .reset_index(drop=True)
    )


def _normalize_effects(effects: pd.DataFrame) -> None:
    # The two method rows are two attacks on one cohort's scores, so the cohort facts
    # cannot differ between them. This check catches a bad merge key.
    _require_frame_constants(effects, _FRAME_METADATA, "effects source")
    _counts_and_scope(effects, "effects source")
    for column in (*_BASELINE, *_ATTACKED):
        effects[column] = _number(effects[column], column, missing=column in _ATTACKED)


def _check_effects_coverage(effects: pd.DataFrame, method_keys: tuple[str, ...]) -> None:
    # The check requires every eligible method on every declared frame, with no duplicate,
    # rather than a row total. Full coverage implies the correct row count.
    if effects.duplicated(["dataset", "clock", "method"]).any():
        raise ValueError("effects source contains duplicate frame/method rows")
    coverage = effects.groupby(["dataset", "clock"])["method"].agg(set)
    if (
        len(coverage) != len(declared_frame_keys())
        or not coverage.map(lambda x: x == set(method_keys)).all()
    ):
        raise ValueError("effects source must contain every method per frame")
    # This catches a producer that put back a best-of-k selection step. Each method must
    # keep the one candidate that Stage 06 takes from the fixed-attack configuration.
    table_fixed_candidates(
        effects, method_column="method", message="effects source must use exact fixed candidates"
    )


def _check_effects_baseline(effects: pd.DataFrame) -> None:
    # The baseline is the unattacked fit, so unlike an attack it may never be missing.
    # Its HR is an exponentiated log-hazard and must be positive.
    baseline = list(_BASELINE)
    if not np.isfinite(effects[baseline].to_numpy()).all() or (effects["original_HR"] <= 0).any():
        raise ValueError("original-score estimates must be finite and positive")
    if (
        not effects["original_p"].between(0, 1).all()
        or not effects["original_C"].between(0, 1).all()
    ):
        raise ValueError("original-score p/C must be in [0, 1]")
    # The original-score fit belongs to the frame, not to the attack, so both method rows
    # must report the same unattacked fit. This makes the frame's original HR a fixed
    # denominator. An original fit recomputed per method would measure log10_hr_ratio
    # against a moving reference while every row stayed self-consistent.
    _require_frame_constants(effects, _BASELINE, "effects source")


def _check_effects_fit_rows(effects: pd.DataFrame) -> pd.DataFrame:
    ok = _coherence(
        effects, "fit_status", "fit_error", list(_ATTACKED), PRIMARY_FIT_STATUSES, "effects source"
    )
    ok_frame = effects.loc[ok]
    if not np.isfinite(ok_frame[list(_ATTACKED)].to_numpy()).all() or (
        ok_frame[["attacked_HR", "attacked_CI_low", "attacked_CI_high"]] <= 0
    ).any(axis=None):
        raise ValueError("ok attack estimates must be finite and positive")
    # This catches transposed CI bounds.
    if not (
        ok_frame["attacked_CI_low"].le(ok_frame["attacked_HR"])
        & ok_frame["attacked_HR"].le(ok_frame["attacked_CI_high"])
    ).all():
        raise ValueError("attack intervals must contain HR")
    # This catches a chi-square statistic in the p column, which would read as significance.
    if (
        not ok_frame["attacked_p"].between(0, 1).all()
        or not ok_frame["attacked_C"].between(0, 1).all()
    ):
        raise ValueError("attack p/C must be in [0, 1]")
    return ok_frame


def _check_log10_hr_ratio(ok_frame: pd.DataFrame) -> None:
    """Recompute the log10 HR ratio independently and compare it with the stored column."""
    # This is the panel's main effect size. The check rebuilds it as a difference of logs,
    # independently of calculate_figure_source_data.py. A raw difference of HRs differs
    # from it on every real row (by more than 1.0 across the committed table) and is just
    # as deterministic, so `make verify` would reproduce that error exactly and never flag it.
    expected_log = np.log10(ok_frame["attacked_HR"]) - np.log10(ok_frame["original_HR"])
    if not np.allclose(
        ok_frame["log10_hr_ratio"], expected_log, rtol=_DERIVED_TOLERANCE, atol=_DERIVED_TOLERANCE
    ):
        raise ValueError("log10_hr_ratio must be derived from HRs")


def _check_delta_c(ok_frame: pd.DataFrame) -> None:
    """Recompute the concordance change independently and compare it with ``delta_c``."""
    # The panel's second axis is the discrimination the attack cost. It is recomputed
    # rather than trusted for the same reason as the fold change.
    if not np.allclose(
        ok_frame["delta_c"],
        ok_frame["attacked_C"] - ok_frame["original_C"],
        rtol=_DERIVED_TOLERANCE,
        atol=_DERIVED_TOLERANCE,
    ):
        raise ValueError("delta_c must be derived from C")


def _check_original_convergence(effects: pd.DataFrame) -> None:
    """Require one known original-fit status per frame when the source carries it."""
    if ORIGINAL_CONVERGENCE_COLUMN not in effects.columns:
        return
    if not effects[ORIGINAL_CONVERGENCE_COLUMN].isin(ORIGINAL_CONVERGENCE_VALUES).all():
        raise ValueError(
            f"effects source {ORIGINAL_CONVERGENCE_COLUMN} must be one of "
            f"{list(ORIGINAL_CONVERGENCE_VALUES)}"
        )
    # Each frame has one original fit, so both attack rows must report the same status, as
    # they report the same original HR.
    if effects.groupby(["dataset", "clock"])[ORIGINAL_CONVERGENCE_COLUMN].nunique().gt(1).any():
        raise ValueError(
            f"effects source has inconsistent frame-level {ORIGINAL_CONVERGENCE_COLUMN}"
        )


def validate_effects_source(
    frame: pd.DataFrame, *, methods: Mapping[str, MethodSpec] | None = None
) -> pd.DataFrame:
    """Return the canonically ordered fixed-effect table.

    Args:
        frame: The raw effects source table. Its columns must be exactly
            :data:`EFFECTS_SOURCE_COLUMNS`, as Stage 06 writes them, or
            :data:`EFFECTS_COLUMNS`, which lacks the original-score status.
        methods: The method catalog to validate against; defaults to the registry.

    Returns:
        The validated table, one prespecified attack per method and canonical frame.

    Raises:
        ValueError: If any schema, coverage, geometry, or derived-quantity contract is
            violated.
    """
    effects = _copy_exact(frame, EFFECTS_COLUMNS, "effects source", EFFECTS_SOURCE_COLUMNS)
    method_keys = tuple(main_eligible_methods(METHODS if methods is None else methods))
    _normalize_effects(effects)
    _check_effects_coverage(effects, method_keys)
    _check_effects_baseline(effects)
    _check_original_convergence(effects)
    # These checks must run after _check_effects_baseline. Both recomputations below use
    # original_HR and original_C as the frame's fixed reference, which is well defined
    # only once the baseline is finite, in range and constant across the frame.
    ok_frame = _check_effects_fit_rows(effects)
    _check_log10_hr_ratio(ok_frame)
    _check_delta_c(ok_frame)
    return _sort(effects, "method", {key: i for i, key in enumerate(method_keys)})


def _normalize_robust(robust: pd.DataFrame) -> None:
    # The three states are transforms of one cohort's scores, so the cohort facts cannot
    # vary between them. This check catches a bad merge key.
    _require_frame_constants(robust, _FRAME_METADATA, "robust source")
    _counts_and_scope(robust, "robust source")
    for column in _ROBUST_ESTIMATES:
        robust[column] = _number(robust[column], column, missing=True)
    robust["robust_hr_ratio"] = _number(robust["robust_hr_ratio"], "robust_hr_ratio", missing=True)
    for column in _ROBUST_DIAGNOSTICS:
        robust[column] = _number(robust[column], column)


def _check_robust_states(robust: pd.DataFrame) -> None:
    if (
        not robust["method"].eq(_ROBUST_METHOD).all()
        or not robust["hr_unit"].eq(_ROBUST_UNIT).all()
    ):
        raise ValueError("robust method or HR unit is invalid")
    # This catches rows relabelled into the wrong arm, which would compare an attack with
    # itself. It also catches a producer that put back a best-of-k selection step.
    table_fixed_states(
        robust,
        method_column="attack_method",
        message="robust source must use exact fixed states/candidates",
    )
    if robust.duplicated(["dataset", "clock", "score_state"]).any():
        raise ValueError("robust source contains duplicate state rows")
    # The check covers both the count and the identity of the states, so a duplicated
    # state cannot hide a missing one. It also makes each frame's original the unique
    # denominator of the ratio below.
    for _, rows in robust.groupby(["dataset", "clock"]):
        if len(rows) != 3 or set(rows["score_state"]) != set(FIXED_STATE_METHODS):
            raise ValueError("robust source must contain three fixed states per frame")


def _check_robust_fit_rows(robust: pd.DataFrame, config: RobustHrConfig) -> None:
    ok = _coherence(
        robust,
        "robust_fit_status",
        "robust_fit_error",
        list(_ROBUST_ESTIMATES),
        ROBUST_FIT_STATUSES,
        "robust source",
    )
    success = robust.loc[ok]
    # A Cox HR and its bounds are exponentiated log-hazards and must be positive.
    if not np.isfinite(success[list(_ROBUST_ESTIMATES)].to_numpy()).all() or (
        success[["robust_hr", "robust_ci_low", "robust_ci_high"]] <= 0
    ).any(axis=None):
        raise ValueError("ok robust estimates must be finite and positive")
    # A chi-square in the p column would read as significance. A transposed interval would
    # plot as a bound the estimate never had.
    if (
        not success["robust_p"].between(0, 1).all()
        or not (
            success["robust_ci_low"].le(success["robust_hr"])
            & success["robust_hr"].le(success["robust_ci_high"])
        ).all()
    ):
        raise ValueError("ok robust estimates are invalid")
    if not success["robust_transform_sd"].gt(0).all():
        raise ValueError("fit-ok robust transform must vary")
    converged = robust["robust_fit_status"].eq("ok")
    warned = robust["robust_fit_status"].eq(WEAKLY_IDENTIFIED)
    if not robust.loc[converged, "convergence"].eq("converged").all():
        raise ValueError("fit-ok robust rows must have converged")
    if not robust.loc[warned, "convergence"].eq("not_converged").all():
        raise ValueError("weakly identified robust rows must disclose non-convergence")
    if not robust["weak_identification"].eq(warned).all():
        raise ValueError("robust weak-identification metadata conflicts with status")
    if (
        not robust.loc[converged | warned, "inference_status"]
        .eq("working_model_generated_covariate")
        .all()
    ):
        raise ValueError("reportable robust rows require working-model inference status")
    if (
        not robust["covariance_estimator"].eq("model_based").all()
        or not robust["covariance_status"].eq("working_model_generated_covariate").all()
    ):
        raise ValueError("robust covariance metadata is invalid")
    degenerate = robust["robust_fit_status"].eq("no_within_age_variation")
    if not robust["degenerate_score"].eq(degenerate).all():
        raise ValueError("robust degeneracy metadata conflicts with status")
    if not robust.loc[degenerate, ["percentile_sd", "robust_transform_sd"]].eq(0).all().all():
        raise ValueError("degenerate robust scores must have zero transform variation")
    if (
        not robust["age_basis_degree"].eq(config.age_basis_degree).all()
        or not robust["quantile_count"].eq(config.quantile_count).all()
    ):
        raise ValueError("conditional quantile model metadata is invalid")
    if (
        not np.isclose(robust["quantile_min"], config.quantile_min).all()
        or not np.isclose(robust["quantile_max"], config.quantile_max).all()
    ):
        raise ValueError("conditional quantile grid is invalid")
    fractions = (
        "quantile_crossing_row_fraction",
        "quantile_plateau_row_fraction",
        "quantile_lower_tail_fraction",
        "quantile_upper_tail_fraction",
        "score_tied_row_fraction",
    )
    if (
        not robust[list(fractions)].ge(0).all().all()
        or not robust[list(fractions)].le(1).all().all()
    ):
        raise ValueError("conditional quantile fractions are invalid")
    if not robust["percentile_sd"].ge(0).all() or not robust["robust_transform_sd"].ge(0).all():
        raise ValueError("conditional percentile scale is invalid")
    if not np.allclose(
        robust["robust_transform_sd"], np.sqrt(12) * robust["percentile_sd"], rtol=1e-9, atol=1e-10
    ):
        raise ValueError("conditional percentile score scale is invalid")


def _check_robust_hr_ratio(robust: pd.DataFrame) -> None:
    """Recompute robust_hr_ratio against the original fit of the same frame."""
    # This is the most important check in the module. The ratio means something only
    # against the original fit from the same (dataset, clock) frame, and the merge below
    # recovers that denominator explicitly. A merge on dataset alone would pick up a
    # neighbouring clock's original instead. On the committed table that moves a ratio by
    # about 49% while the ratio stays positive, plausible and deterministic.
    # `validate="many_to_one"` allows exactly one original per frame, so a key that fans
    # out raises an error instead of multiplying rows.
    originals = robust.loc[
        robust["score_state"].eq("original"), ["dataset", "clock", "robust_hr", "robust_fit_status"]
    ]
    merged = robust.merge(
        originals.rename(
            columns={"robust_hr": "_original", "robust_fit_status": "_original_status"}
        ),
        on=["dataset", "clock"],
        validate="many_to_one",
    )
    # Without a usable denominator, no row in the frame may carry a ratio. This catches a
    # fallback that substituted 1.0 and turned a failed fit into "no effect".
    original_available = merged["_original_status"].isin(("ok", WEAKLY_IDENTIFIED))
    if merged.loc[~original_available, "robust_hr_ratio"].notna().any():
        raise ValueError("robust HR ratios require an available original denominator")
    reportable = merged["robust_fit_status"].isin(("ok", WEAKLY_IDENTIFIED))
    success = reportable & original_available
    if merged.loc[~reportable, "robust_hr_ratio"].notna().any():
        raise ValueError("non-ok robust rows require a missing HR ratio")
    if (
        merged.loc[success, "robust_hr_ratio"].isna().any()
        or (merged.loc[success, "robust_hr_ratio"] <= 0).any()
    ):
        raise ValueError("successful robust rows require a positive HR ratio")
    # The original is its own denominator, so this identity also forces its ratio to be
    # exactly 1 without a separate rule.
    if not np.allclose(
        merged.loc[success, "robust_hr_ratio"],
        merged.loc[success, "robust_hr"] / merged.loc[success, "_original"],
        rtol=_DERIVED_TOLERANCE,
        atol=_DERIVED_TOLERANCE,
    ):
        raise ValueError("robust HR ratios must use same-frame original")


def validate_robust_source(
    frame: pd.DataFrame,
    *,
    config: RobustHrConfig | None = None,
    frame_count: int | None = None,
) -> pd.DataFrame:
    """Return the canonically ordered conditional-percentile robust table.

    Args:
        frame: The raw robust source table.
        config: Effective primary quantile settings. Defaults to the declared analysis config.
        frame_count: Frames the table must cover; defaults to the publication inventory.
            The Stage 05 producer passes its in-repository frame count.

    Returns:
        The validated table, with one row per canonical frame and fixed score state.

    Raises:
        ValueError: If any schema, coverage, geometry, or ratio contract is violated.
    """
    if config is None:
        config = load_analysis().robust_hr
    robust = _copy_exact(frame, ROBUST_COLUMNS, "robust source")
    # This row-count check is not redundant. Unlike the effects table, nothing else here
    # fixes the number of frames. _check_robust_states fixes three states per frame, so
    # the declared frame count sets the required row count.
    frames = len(declared_frame_keys()) if frame_count is None else frame_count
    expected_rows = frames * len(FIXED_STATE_METHODS)
    if len(robust) != expected_rows:
        raise ValueError(f"robust source must contain exactly {expected_rows} rows")
    _normalize_robust(robust)
    _check_robust_states(robust)
    _check_robust_fit_rows(robust, config)
    # This must run after _check_robust_states. The merge needs exactly one original per
    # frame, which holds only once every frame carries each score state exactly once.
    _check_robust_hr_ratio(robust)
    return _sort(robust, "score_state", {key: i for i, key in enumerate(FIXED_STATE_METHODS)})


__all__ = [
    "EFFECTS_COLUMNS",
    "EFFECTS_SOURCE_COLUMNS",
    "ORIGINAL_CONVERGENCE_COLUMN",
    "ORIGINAL_CONVERGENCE_VALUES",
    "PRIMARY_FIT_STATUSES",
    "ROBUST_COLUMNS",
    "ROBUST_FIT_STATUSES",
    "validate_effects_source",
    "validate_robust_source",
]
