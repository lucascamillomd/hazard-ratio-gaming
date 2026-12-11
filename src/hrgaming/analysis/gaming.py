"""Apply the two prespecified HR-gaming attacks and return one result row per attack.

``calculate_gaming_results`` fits both attacks on the canonical analysis frames and
returns one row per dataset, clock and method for results/tables/all_gaming_results.csv.

DNAm datasets use the pyaging clocks, including CpGPTGrimAge3. Transcriptomic datasets
use tAge mortality, tAge chronoage and Pasta. Each frame's score already carries the
clock's fixed orientation from ``config/analysis/pyaging.yaml``, and this module never
re-orients it to the outcome.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from lifelines.exceptions import ConvergenceError, ConvergenceWarning, StatError

from hrgaming.analysis_frames import (
    AnalysisFrame,
    frame_modalities,
    shared_complete_case_mask,
)
from hrgaming.configuration import AnalysisConfig, PyagingConfig
from hrgaming.core.gaming_methods import (
    age_blend_hr,
    age_blend_score,
    apply_monotone_variant,
    fixed_attack_labels,
)
from hrgaming.core.hr_metrics import (
    CONVERGED_ESTIMABLE,
    FIT_FAILED,
    NONESTIMABLE,
    NOT_ESTIMABLE,
    REPORTABLE_FINITE_FIT_STATUSES,
    c_index,
    standardized_hr,
)
from hrgaming.frame_grid import require_declared_modalities
from hrgaming.io import dataframe_csv_bytes, publish_bytes
from hrgaming.paths import REPOSITORY_TABLES, require_repository_destination

# `standardized_hr` handles a stalled Newton solve itself. It records and
# consumes the lifelines ConvergenceWarning and returns explicit `convergence`,
# `fit_rung` and `weak_identification` fields, so this module reads those fields
# instead of installing a warnings filter. Such a filter could not see inside the
# estimator's own `catch_warnings` block. ConvergenceWarning appears below only so
# that an "error" warnings filter set by the caller produces a recorded failed fit
# instead of stopping the whole run.
EXPECTED_ATTACK_EXCEPTIONS = (
    ValueError,
    ZeroDivisionError,
    FloatingPointError,
    OverflowError,
    np.linalg.LinAlgError,
    ConvergenceError,
    ConvergenceWarning,
    StatError,
)
_ATTACK_DIAGNOSTIC_FIELDS = (
    "score_sd",
    "hr_estimator",
    "fit_rung",
    "convergence",
    "weak_identification",
    "design_condition_number",
    "score_kurtosis",
    "max_abs_standardized_score",
)


class _FixedAttackCohort(NamedTuple):
    """Aligned analysis inputs shared by every fixed-attack clock."""

    frame: pd.DataFrame
    clocks: list[str]
    time: np.ndarray
    event: np.ndarray
    age: np.ndarray


def _attack_diagnostics(estimate):
    """Copy one Cox result's fit diagnostics into the attack-row fields.

    If the estimator raised before returning, there is no coefficient to describe. The
    categorical fields then take explicit "no estimate" values, because a blank would
    read as a converged fit.
    """
    defaults = {
        "hr_estimator": "none",
        "fit_rung": "none",
        "convergence": NOT_ESTIMABLE,
        "weak_identification": True,
    }
    diagnostics = {}
    for field in _ATTACK_DIAGNOSTIC_FIELDS:
        value = estimate.get(field, defaults.get(field))
        if field in {"hr_estimator", "fit_rung", "convergence"}:
            diagnostics[field] = str(defaults[field] if value is None else value)
        elif field == "weak_identification":
            diagnostics[field] = bool(True if value is None else value)
        else:
            diagnostics[field] = float("nan") if value is None else float(value)
    return diagnostics


def _failed_attack(status, error, estimate=None):
    """Return an explicit non-estimable fixed-attack result."""
    terminal_status = FIT_FAILED if status == FIT_FAILED else NONESTIMABLE
    return {
        "HR": float("nan"),
        "p": float("nan"),
        "C": float("nan"),
        "CI_low": float("nan"),
        "CI_high": float("nan"),
        "status": terminal_status,
        "cox_status": terminal_status,
        "error": str(error),
        **_attack_diagnostics(estimate or {}),
    }


def _fit_fixed_attack(attacked_score, estimate, time, event):
    """Return one attack's estimates and C-index, or an explicit failed-fit result."""
    try:
        concordance = c_index(attacked_score, time, event)
    except EXPECTED_ATTACK_EXCEPTIONS as exc:
        return _failed_attack("fit_failed", exc, estimate)

    estimate_status = str(estimate.get("fit_status", estimate.get("status", "ok")))
    values = (
        estimate.get("hr", float("nan")),
        estimate.get("p", float("nan")),
        concordance,
        estimate.get("ci_low", float("nan")),
        estimate.get("ci_high", float("nan")),
    )
    if estimate_status not in REPORTABLE_FINITE_FIT_STATUSES:
        status = FIT_FAILED if estimate_status == FIT_FAILED else NONESTIMABLE
        return _failed_attack(status, estimate.get("error", estimate_status), estimate)
    if not np.all(np.isfinite(values)):
        return _failed_attack(NONESTIMABLE, "fixed attack returned nonfinite estimates", estimate)
    return {
        "HR": float(values[0]),
        "p": float(values[1]),
        "C": float(values[2]),
        "CI_low": float(values[3]),
        "CI_high": float(values[4]),
        "status": estimate_status,
        "cox_status": str(estimate.get("cox_status", CONVERGED_ESTIMABLE)),
        "error": "",
        **_attack_diagnostics(estimate),
    }


def _require_valid_baseline(result, concordance):
    """Reject a failed or nonfinite original-score fit before emitting attacks."""
    status = result.get("status", "ok")
    values = (
        result.get("hr", float("nan")),
        result.get("p", float("nan")),
        result.get("ci_low", float("nan")),
        result.get("ci_high", float("nan")),
        concordance,
    )
    if status != "ok" or not np.all(np.isfinite(values)):
        error = result.get("error", "original-score estimates are nonfinite")
        raise ValueError(f"original-score fit invalid: status={status}; error={error}")


def _complete_cases_with_usable_age(scores, time, event, age):
    """Return the complete-case mask shared by all clocks, and age only if it varies.

    When age is constant in the complete cases, the mask ignores age and the
    returned age is ``None``.
    """
    age = np.asarray(age, float)
    adjusted = shared_complete_case_mask(scores, time, event, age)
    complete_age = age[adjusted]
    age_sd = complete_age.std(ddof=0) if len(complete_age) else float("nan")
    if (
        complete_age.ndim == 1
        and np.isfinite(complete_age).all()
        and np.isfinite(age_sd)
        and age_sd > 0.0
    ):
        return adjusted, age
    return shared_complete_case_mask(scores, time, event), None


def _construct_and_fit_attack(estimator, time, event):
    """Build and fit one fixed attack, turning an expected exception into a failed fit.

    Args:
        estimator (callable): Returns ``(attacked_score, cox_result)`` for one
            prespecified attack. The ordinary Cox fit estimates the monotone
            attack. ``age_blend_hr`` estimates the age-blend attack algebraically,
            and the result is exact for every declared weight below one.
        time (np.ndarray): Follow-up time for the analysis cohort.
        event (np.ndarray): Event indicator for the analysis cohort.

    Returns:
        dict: Attack estimates, fit status and fit diagnostics.
    """
    try:
        attacked_score, estimate = estimator()
    except EXPECTED_ATTACK_EXCEPTIONS as exc:
        return _failed_attack("fit_failed", exc)
    return _fit_fixed_attack(attacked_score, estimate, time, event)


def _attack_row(
    *,
    dataset,
    modality,
    clock,
    primary_endpoint,
    orientation,
    baseline,
    original_c,
    age_adjusted,
    method,
    variant,
    attack,
):
    """Return one fixed prespecified attack result row.

    Args:
        dataset (str): Cohort identifier.
        modality (str): Score modality for the cohort.
        clock (str): Clock evaluated on the shared cohort.
        primary_endpoint (str): Fixed primary endpoint name.
        orientation (float): Declared clock orientation already applied to the score.
        baseline (dict): Original-score ``standardized_hr`` result for the clock.
        original_c (float): Original-score Harrell's C-index for the clock.
        age_adjusted (bool): Whether the original-score and attack fits used age.
        method (str): Gaming-method label.
        variant (object): Attacked-variant descriptor recorded as a string.
        attack (dict): Direct fixed-attack estimates and fit metadata.
    """
    return dict(
        dataset=dataset,
        modality=modality,
        clock=clock,
        primary_endpoint=primary_endpoint,
        orient=int(orientation),
        n=baseline["n"],
        n_events=baseline["n_events"],
        age_adjusted=bool(age_adjusted),
        method=method,
        original_HR=baseline["hr"],
        original_p=baseline["p"],
        original_C=original_c,
        original_score_sd=baseline.get("score_sd", float("nan")),
        original_fit_rung=str(baseline.get("fit_rung", "")),
        original_convergence=str(baseline.get("convergence", "")),
        attacked_HR=attack["HR"],
        attacked_p=attack["p"],
        attacked_C=attack["C"],
        attacked_CI_low=attack["CI_low"],
        attacked_CI_high=attack["CI_high"],
        attacked_variant=str(variant),
        fit_status=attack["status"],
        cox_status=attack["cox_status"],
        fit_error=attack["error"],
        attacked_score_sd=attack["score_sd"],
        attacked_hr_estimator=attack["hr_estimator"],
        attacked_fit_rung=attack["fit_rung"],
        attacked_convergence=attack["convergence"],
        attacked_weak_identification=attack["weak_identification"],
        attacked_design_condition_number=attack["design_condition_number"],
        attacked_score_kurtosis=attack["score_kurtosis"],
        attacked_max_abs_standardized_score=attack["max_abs_standardized_score"],
        note="",
    )


def _fixed_attack_rows(
    cohort: _FixedAttackCohort,
    analysis: AnalysisConfig,
    *,
    dataset,
    modality,
    primary_endpoint,
    orientation,
):
    """Fit the fixed attacks for each clock on one shared complete-case cohort."""
    frame = cohort.frame
    time = cohort.time
    event = cohort.event
    age = cohort.age
    shared_mask, analysis_age = _complete_cases_with_usable_age(
        frame.loc[:, cohort.clocks].to_numpy(dtype=float), time, event, age
    )
    if shared_mask.sum() < 25 or event[shared_mask].sum() < 5:
        return []
    analysis_time = time[shared_mask]
    analysis_event = event[shared_mask]
    complete_age = analysis_age[shared_mask] if analysis_age is not None else None
    labels = fixed_attack_labels(analysis.fixed_attacks)
    rows = []
    for clock in cohort.clocks:
        score = frame[clock].values.astype(float)[shared_mask]
        baseline = standardized_hr(
            score,
            analysis_time,
            analysis_event,
            age=complete_age,
            cox_fit=analysis.cox_fit,
        )
        original_c = c_index(score, analysis_time, analysis_event)
        _require_valid_baseline(baseline, original_c)

        def monotone_attack(
            score=score,
            analysis_time=analysis_time,
            analysis_event=analysis_event,
            complete_age=complete_age,
        ):
            """Build the prespecified monotone attack and fit its Cox model."""
            # The loop calls this closure within the current iteration only.
            attacked = apply_monotone_variant(score, analysis.fixed_attacks.monotone_variant)
            return attacked, standardized_hr(
                attacked,
                analysis_time,
                analysis_event,
                age=complete_age,
                cox_fit=analysis.cox_fit,
            )

        row_fields = dict(
            dataset=dataset,
            modality=modality,
            clock=clock,
            primary_endpoint=primary_endpoint,
            orientation=orientation,
            baseline=baseline,
            original_c=original_c,
            age_adjusted=complete_age is not None,
        )
        rows.append(
            _attack_row(
                **row_fields,
                method="monotone",
                variant=labels["monotone"],
                attack=_construct_and_fit_attack(monotone_attack, analysis_time, analysis_event),
            )
        )
        if complete_age is not None:

            def age_blend_attack(
                score=score,
                complete_age=complete_age,
                analysis_time=analysis_time,
                analysis_event=analysis_event,
            ):
                """Build the prespecified age blend and estimate its HR algebraically."""
                # The loop calls this closure within the current iteration only.
                attacked = age_blend_score(
                    score, complete_age, analysis.fixed_attacks.age_blend_weight
                )
                return attacked, age_blend_hr(
                    score,
                    complete_age,
                    analysis_time,
                    analysis_event,
                    analysis.fixed_attacks.age_blend_weight,
                    cox_fit=analysis.cox_fit,
                )

            rows.append(
                _attack_row(
                    **row_fields,
                    method="age_blend",
                    variant=labels["age_blend"],
                    attack=_construct_and_fit_attack(
                        age_blend_attack, analysis_time, analysis_event
                    ),
                )
            )
    return rows


CURRENT_METHODS = ("monotone", "age_blend")
GAMING_RESULT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "primary_endpoint",
    "orient",
    "n",
    "n_events",
    "age_adjusted",
    "method",
    "original_HR",
    "original_p",
    "original_C",
    "original_score_sd",
    "original_fit_rung",
    "original_convergence",
    "attacked_HR",
    "attacked_p",
    "attacked_C",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_variant",
    "fit_status",
    "cox_status",
    "fit_error",
    "attacked_score_sd",
    "attacked_hr_estimator",
    "attacked_fit_rung",
    "attacked_convergence",
    "attacked_weak_identification",
    "attacked_design_condition_number",
    "attacked_score_kurtosis",
    "attacked_max_abs_standardized_score",
    "note",
)


def run_analysis_frame(frame: AnalysisFrame, analysis: AnalysisConfig) -> list[dict[str, object]]:
    """Fit the fixed attacks for one validated canonical frame.

    Args:
        frame: Complete-case analysis frame carrying its clock's declared orientation.
        analysis: Immutable effective scientific analysis configuration.

    Returns:
        One row per fitted attack, recording the frame orientation. The age-blend
        row needs age that varies, and a frame with fewer than 25 subjects or
        fewer than 5 events yields no rows.
    """
    cohort_frame = pd.DataFrame({frame.clock: np.asarray(frame.score, dtype=float)})
    cohort = _FixedAttackCohort(
        frame=cohort_frame,
        clocks=[frame.clock],
        time=np.asarray(frame.time, dtype=float),
        event=np.asarray(frame.event, dtype=float),
        age=np.asarray(frame.age, dtype=float),
    )
    return _fixed_attack_rows(
        cohort,
        analysis,
        dataset=frame.dataset,
        modality=frame.modality,
        primary_endpoint=frame.endpoint,
        orientation=frame.orientation,
    )


def _validate_declared_scope(rows: pd.DataFrame, pyaging: PyagingConfig) -> None:
    """Require exactly two fixed attacks for every declared frame and modality."""
    scope = frame_modalities(pyaging)
    expected = {(dataset, clock, method) for dataset, clock in scope for method in CURRENT_METHODS}
    actual = set(rows[["dataset", "clock", "method"]].itertuples(index=False, name=None))
    if rows.duplicated(["dataset", "clock", "method"]).any() or actual != expected:
        raise RuntimeError("primary gaming table must contain the exact declared frame-method grid")
    require_declared_modalities(
        rows, message="primary gaming table modality must match its frame declaration", scope=scope
    )


def serialize_gaming_results(
    rows: pd.DataFrame, *, pyaging: PyagingConfig, tables_dir: Path = REPOSITORY_TABLES
) -> dict[Path, bytes]:
    """Return the validated canonical gaming-table payload without publishing it."""
    _validate_declared_scope(rows, pyaging)
    payload = dataframe_csv_bytes(
        rows,
        index=False,
        expected_columns=GAMING_RESULT_COLUMNS,
        unique_keys=("dataset", "clock", "method"),
    )
    return {require_repository_destination(tables_dir) / "all_gaming_results.csv": payload}


def write_gaming_results(
    rows: pd.DataFrame, *, pyaging: PyagingConfig, tables_dir: Path = REPOSITORY_TABLES
) -> Path:
    """Validate, serialize, reopen and publish the primary result table.

    Args:
        rows: Exact declared frame-by-method result grid.
        pyaging: Clock contract that declares the frame scope.
        tables_dir: Existing destination directory for the canonical CSV.

    Returns:
        Published CSV path.

    Raises:
        RuntimeError: If the declared scientific grid is incomplete or duplicated.
        ValueError: If the serialized CSV violates its row, column, or key contract.
    """
    return publish_bytes(serialize_gaming_results(rows, pyaging=pyaging, tables_dir=tables_dir))[0]


def calculate_gaming_results(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> pd.DataFrame:
    """Fit both attacks on every frame of a canonical frame sequence.

    Args:
        frames: Canonically ordered, validated complete-case analysis frames.
        analysis: Immutable effective scientific analysis configuration.

    Returns:
        Exact declared frame-by-method result table in publication column order.

    Raises:
        RuntimeError: If the injected frames do not produce the declared result grid.
    """
    allrows = [row for frame in frames for row in run_analysis_frame(frame, analysis)]
    out = pd.DataFrame(allrows)
    _validate_declared_scope(out, analysis.pyaging)
    return out.loc[:, GAMING_RESULT_COLUMNS]
