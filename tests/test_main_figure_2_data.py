"""Injected tests for Main Figure 2 fixed sources."""
# ruff: noqa: D103

import numpy as np
import pandas as pd
import pytest

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.figures.main_figure_2.data import (
    EFFECTS_COLUMNS,
    EFFECTS_SOURCE_COLUMNS,
    ROBUST_COLUMNS,
    validate_effects_source,
    validate_robust_source,
)


def effects() -> pd.DataFrame:
    rows = []
    mods = declared_frame_modalities()
    ends = declared_dataset_endpoints()
    for frame_index, (dataset, clock) in enumerate(declared_frame_keys()):
        baseline_hr = 1.2 + frame_index * 0.01
        for method, candidate, fold in (
            ("monotone", "log1p_x50", 2.0),
            ("age_blend", "w=0.99", 3.0),
        ):
            hr = baseline_hr * fold
            rows.append(
                {
                    "dataset": dataset,
                    "modality": mods[(dataset, clock)],
                    "clock": clock,
                    "endpoint": ends[dataset],
                    "n": 100,
                    "n_events": 20,
                    "method": method,
                    "candidate": candidate,
                    "original_HR": baseline_hr,
                    "original_p": 0.2,
                    "original_C": 0.6,
                    "attacked_HR": hr,
                    "attacked_CI_low": hr - 0.2,
                    "attacked_CI_high": hr + 0.2,
                    "attacked_p": 0.1,
                    "attacked_C": 0.61,
                    "fit_status": "ok",
                    "fit_error": "",
                    "log10_hr_ratio": np.log10(hr) - np.log10(baseline_hr),
                    "delta_c": 0.01,
                }
            )
    return pd.DataFrame(rows, columns=EFFECTS_COLUMNS)


def robust() -> pd.DataFrame:
    """Return fixed-state robust rows whose original HR differs on every frame.

    Each frame's original is ``1.0 + 0.01 * frame_index``, so the same-frame denominator
    of ``robust_hr_ratio`` is distinct from a neighbouring frame's, a pooled one, or the
    literal 1.0, and a wrong denominator changes the ratio.
    """
    rows = []
    mods = declared_frame_modalities()
    ends = declared_dataset_endpoints()
    states = (
        ("original", "original", "identity", 1.0),
        ("monotone", "monotone", "log1p_x50", 2.0),
        ("age_blend", "age_blend", "w=0.99", 3.0),
    )
    for frame_index, (dataset, clock) in enumerate(declared_frame_keys()):
        original_hr = 1.0 + frame_index * 0.01
        for state, method, candidate, fold in states:
            hr = original_hr * fold
            rows.append(
                {
                    "dataset": dataset,
                    "modality": mods[(dataset, clock)],
                    "clock": clock,
                    "endpoint": ends[dataset],
                    "n": 100,
                    "n_events": 20,
                    "score_state": state,
                    "attack_method": method,
                    "candidate": candidate,
                    "block_rule": "2n_cuberoot",
                    "target_block_size": 12,
                    "partition_origin": "youngest_subject",
                    "tie_breaker_source": "analysis_frame_subject_id",
                    "n_age_blocks": 8,
                    "min_block_size": 12,
                    "max_block_size": 13,
                    "max_block_age_span": 5.0,
                    "split_age_tie_boundaries": 0,
                    "robust_hr": hr,
                    "robust_ci_low": hr - 0.1,
                    "robust_ci_high": hr + 0.1,
                    "robust_p": 0.1,
                    "robust_fit_status": "ok",
                    "robust_fit_error": "",
                    "covariance_estimator": "model_based",
                    "covariance_status": "working_model_generated_covariate",
                    "has_tied_event_times": False,
                    "provisional_sandwich_status": ("not_reported_unvalidated_generated_covariate"),
                    "robust_hr_ratio": fold,
                    "rank_min": -1.0,
                    "rank_max": 1.0,
                    "rank_mean": 0.0,
                    "rank_sd": 0.5,
                    "residual_sd": 0.4,
                    "residual_age_correlation": 0.0,
                    "lower_age_decile_mean": -0.5,
                    "middle_age_mean": 0.0,
                    "upper_age_decile_mean": 0.5,
                    "score_tied_row_fraction": 0.0,
                    "score_duplicate_excess_fraction": 0.0,
                    "min_unique_scores_per_block": 12,
                    "max_abs_block_mean": 0.0,
                    "min_block_second_moment": 0.25,
                    "median_block_second_moment": 0.25,
                    "max_block_second_moment": 0.25,
                    "n_degenerate_blocks": 0,
                    "robust_transform_sd": np.sqrt(12) * 0.25,
                    "method": "conditional_percentile_quadratic_age",
                    "hr_unit": "fixed_uniform_sd_reference",
                    "fit_rung": "default",
                    "convergence": "converged",
                    "weak_identification": False,
                    "inference_status": "working_model_generated_covariate",
                    "age_basis_degree": 2,
                    "quantile_min": 0.025,
                    "quantile_max": 0.975,
                    "quantile_count": 39,
                    "quantile_crossing_row_fraction": 0.0,
                    "quantile_plateau_row_fraction": 0.1,
                    "quantile_lower_tail_fraction": 0.025,
                    "quantile_upper_tail_fraction": 0.025,
                    "percentile_sd": 0.25,
                    "score_residual_sd": 1.0,
                    "degenerate_score": False,
                }
            )
    return pd.DataFrame(rows, columns=ROBUST_COLUMNS)


def test_effects_has_no_raw_fold_or_selection_and_accepts_large_finite_log_fold():
    source = effects()
    assert "hr_ratio" not in source and "selected" not in source
    result = validate_effects_source(source.sample(frac=1, random_state=1))
    assert len(result) == len(declared_frame_keys()) * 2
    source = effects()
    source.loc[0, "attacked_HR"] = 1e300
    source.loc[0, "attacked_CI_low"] = 1e299
    source.loc[0, "attacked_CI_high"] = 1e301
    source.loc[0, "log10_hr_ratio"] = np.log10(1e300) - np.log10(source.loc[0, "original_HR"])
    validate_effects_source(source)


def test_robust_fixed_states_status_error_and_duplicates():
    result = validate_robust_source(robust().sample(frac=1, random_state=2))
    assert len(result) == len(declared_frame_keys()) * 3 and "k" not in result.columns
    source = robust()
    source.loc[1, "candidate"] = "identity"
    with pytest.raises(ValueError, match="fixed"):
        validate_robust_source(source)
    source = robust()
    source.loc[
        1, ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p", "robust_hr_ratio"]
    ] = np.nan
    source.loc[1, "robust_fit_status"] = "fit_failed"
    source.loc[1, "robust_fit_error"] = "failed"
    assert validate_robust_source(source).loc[1, "robust_fit_status"] == "fit_failed"


def test_robust_source_accepts_no_within_age_variation_with_missing_estimates():
    source = robust()
    source.loc[
        1, ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p", "robust_hr_ratio"]
    ] = np.nan
    source.loc[1, "robust_fit_status"] = "no_within_age_variation"
    source.loc[1, "robust_fit_error"] = "robust transform has no within-age variation"
    source.loc[1, "degenerate_score"] = True
    source.loc[1, ["percentile_sd", "robust_transform_sd"]] = 0

    result = validate_robust_source(source)

    assert result.loc[1, "robust_fit_status"] == "no_within_age_variation"
    assert result.loc[1, ["robust_hr", "robust_ci_low", "robust_ci_high", "robust_p"]].isna().all()


def test_declared_sources_validate_and_the_denominator_is_not_constant():
    """Characterize the synthetic tables and pin their varying denominators.

    The distinct-denominator assertion guards the ratio tests below. If the originals
    collapsed onto a single value, a wrong denominator would give the same ratio and
    those tests would prove nothing.
    """
    assert len(validate_effects_source(effects())) == len(declared_frame_keys()) * 2
    result = validate_robust_source(robust())
    assert len(result) == len(declared_frame_keys()) * 3
    originals = result.loc[result.score_state.eq("original")]
    assert originals.robust_hr.nunique() == len(declared_frame_keys())
    assert not np.allclose(originals.robust_hr, 1.0)


@pytest.mark.parametrize(
    ("state", "forge"),
    [
        ("age_blend", lambda ratio: ratio * 1.5),
        # The original is its own denominator, so its ratio is exactly 1.
        ("original", lambda ratio: 1.05),
    ],
    ids=("attack-ratio-scaled", "original-ratio-not-one"),
)
def test_robust_hr_ratio_is_recomputed_against_the_same_frame_original(state, forge):
    """Reject a ratio that is not robust_hr / same-frame original.

    The forged ratio stays positive, non-missing, and on an ok row whose original is ok,
    so every other robust rule accepts it and only the identity can reject it.
    """
    source = robust()
    target = source.loc[source.score_state.eq(state)].index[0]
    source.loc[target, "robust_hr_ratio"] = forge(source.loc[target, "robust_hr_ratio"])
    with pytest.raises(ValueError, match="same-frame original"):
        validate_robust_source(source)


@pytest.mark.parametrize(
    ("build", "validate", "low", "hr", "match"),
    [
        (robust, validate_robust_source, "robust_ci_low", "robust_hr", "invalid"),
        (effects, validate_effects_source, "attacked_CI_low", "attacked_HR", "contain HR"),
    ],
    ids=("robust", "effects"),
)
def test_interval_must_contain_hr(build, validate, low, hr, match):
    """Reject a transposed or non-bracketing interval."""
    source = build()
    source.loc[0, low] = source.loc[0, hr] + 0.5
    with pytest.raises(ValueError, match=match):
        validate(source)


def test_effects_log10_fold_and_delta_c_are_recomputed_from_their_inputs():
    """Both derived columns must agree with an independent recomputation."""
    result = validate_effects_source(effects())
    np.testing.assert_allclose(
        result.log10_hr_ratio,
        np.log10(result.attacked_HR) - np.log10(result.original_HR),
        atol=1e-12,
    )
    np.testing.assert_allclose(result.delta_c, result.attacked_C - result.original_C, atol=1e-12)
    # A raw-HR subtraction gives a different number here, so the test depends on the log form.
    raw = result.attacked_HR - result.original_HR
    assert np.abs(result.log10_hr_ratio - raw).max() > 1.0
    for column in ("log10_hr_ratio", "delta_c"):
        source = effects()
        source.loc[0, column] += 0.5
        with pytest.raises(ValueError, match="derived from"):
            validate_effects_source(source)


# The original-score Standard fit status is the source of the MF2 standard-versus-robust rings.


def _gaming_results(original_convergence: str | None = "converged") -> pd.DataFrame:
    """Return raw fixed-attack rows whose original-score Standard fit reports its convergence."""
    rows = []
    for row in effects().to_dict("records"):
        raw = {
            key: value
            for key, value in row.items()
            if key not in ("endpoint", "candidate", "log10_hr_ratio", "delta_c")
        }
        raw["primary_endpoint"] = row["endpoint"]
        raw["attacked_variant"] = row["candidate"]
        if original_convergence is not None:
            raw["original_convergence"] = original_convergence
        rows.append(raw)
    return pd.DataFrame(rows)


def test_stage06_effects_builder_requires_and_projects_original_convergence():
    """The source builder must carry the original-score status the MF2 rings read."""
    from hrgaming.configuration import load_analysis
    from hrgaming.figure_source_data import build_main_figure_2_effects

    fixed = load_analysis().fixed_attacks
    gaming = _gaming_results()
    first = gaming.index[:2]  # These are both attack rows of the first declared frame.
    gaming.loc[first, "original_convergence"] = "not_converged"
    built = build_main_figure_2_effects(gaming, fixed)
    assert tuple(built.columns) == EFFECTS_SOURCE_COLUMNS
    validated = validate_effects_source(built)
    dataset, clock = declared_frame_keys()[0]
    flagged = validated.loc[validated["original_convergence"].eq("not_converged")]
    assert set(map(tuple, flagged[["dataset", "clock"]].to_numpy())) == {(dataset, clock)}
    with pytest.raises(ValueError, match="original_convergence"):
        build_main_figure_2_effects(_gaming_results(original_convergence=None), fixed)
