"""Integration assertions for current result-table scope."""

import warnings
from functools import cache
from runpy import run_path

import numpy as np
import pandas as pd
import pytest
from _analysis_support import synthetic_frame
from lifelines.exceptions import ConvergenceWarning

import hrgaming.analysis.gaming as gaming_module
import hrgaming.analysis_frames as analysis_frames
import hrgaming.core.hr_metrics as hr_metrics
import hrgaming.figure_source_data as figure_source_data_module
from hrgaming.analysis_frames import (
    declared_frame_keys,
    declared_frame_modalities,
    repository_frame_keys,
)
from hrgaming.configuration import load_analysis

_TEST_SWEEPS = load_analysis().sweeps
LOG1P_DOSES = _TEST_SWEEPS.log1p_doses
AGE_BLEND_DOSES = _TEST_SWEEPS.age_blend_doses

ANALYSIS = load_analysis()


ATTACK_NUMERIC_FIELDS = (
    "attacked_HR",
    "attacked_p",
    "attacked_C",
    "attacked_CI_low",
    "attacked_CI_high",
)
# Per-fit provenance and flatness diagnostics persisted for every attack row so that a
# stalled or near-collinear fit is auditable from the table itself.
DIAGNOSTIC_FIELDS = {
    "original_score_sd",
    "original_fit_rung",
    "original_convergence",
    "attacked_score_sd",
    "attacked_hr_estimator",
    "attacked_fit_rung",
    "attacked_convergence",
    "attacked_weak_identification",
    "attacked_design_condition_number",
    "attacked_score_kurtosis",
    "attacked_max_abs_standardized_score",
    "cox_status",
}
RESULT_FIELDS = {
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
    *ATTACK_NUMERIC_FIELDS,
    *DIAGNOSTIC_FIELDS,
    "attacked_variant",
    "fit_status",
    "fit_error",
    "note",
}


def _derived_fixture(*, failed_dataset: str | None = None) -> pd.DataFrame:
    """Return a declared synthetic grid with ten finite weak monotone fits."""
    rows = []
    modalities = declared_frame_modalities()
    for frame_index, (dataset, clock) in enumerate(declared_frame_keys()):
        for method, candidate in (
            ("monotone", "log1p_x50"),
            ("age_blend", "w=0.99"),
        ):
            if dataset == failed_dataset:
                status = cox_status = "fit_failed"
            elif method == "monotone" and frame_index < 10:
                status = cox_status = "weakly_identified"
            else:
                status, cox_status = "ok", "converged_estimable"
            successful = status in {"ok", "weakly_identified"}
            hr = 2.0 + frame_index / 10
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modalities[(dataset, clock)],
                    "clock": clock,
                    "method": method,
                    "attacked_variant": candidate,
                    "original_HR": 1.5,
                    "original_p": 0.1,
                    "original_C": 0.6,
                    "attacked_HR": hr if successful else np.nan,
                    "attacked_p": 0.2 if successful else np.nan,
                    "attacked_C": 0.55 if successful else np.nan,
                    "attacked_CI_low": hr / 2 if successful else np.nan,
                    "attacked_CI_high": hr * 2 if successful else np.nan,
                    "fit_status": status,
                    "cox_status": cox_status,
                    "fit_error": "" if successful else "singular",
                }
            )
    return pd.DataFrame(rows)


@cache
def _derived_script() -> dict:
    """Execute the Stage 05 derived-table adapter once."""
    return run_path("scripts/05_sensitivity/calculate_derived_tables.py")


def _build_derived(source: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build every derived table from ``source`` under the repository configuration."""
    return _derived_script()["build_derived_tables"](
        source, ANALYSIS.quartiles, ANALYSIS.fixed_attacks, ANALYSIS.pyaging
    )


def test_derived_tables_aggregate_without_representative_winner_or_fallback():
    """Summaries count failed fixed attacks without copying a clock-level row."""
    failed_dataset = declared_frame_keys()[0][0]
    tables = _build_derived(_derived_fixture(failed_dataset=failed_dataset))
    per_dataset = tables["gaming_per_dataset_method.csv"]

    assert {"clock", "attacked_variant", "fit_error"}.isdisjoint(per_dataset.columns)
    assert not any("selected" in column or "sig" in column for column in per_dataset.columns)
    failed = per_dataset.loc[
        per_dataset["dataset"].eq(failed_dataset) & per_dataset["method"].eq("monotone")
    ].iloc[0]
    expected_frames = sum(dataset == failed_dataset for dataset, _ in declared_frame_keys())
    assert failed["n_frames"] == expected_frames
    assert failed["n_estimable_frames"] == 0
    assert failed["n_nonestimable_frames"] == expected_frames
    assert failed["summary_status"] == "no_estimable_attacks"
    assert np.isnan(failed["attacked_HR_median"])
    assert np.isnan(failed["log10_HR_fold_max"])
    assert not any(column.startswith("HR_fold") for column in per_dataset.columns)


def test_declared_scope_drives_stage_04_to_06_row_formulas():
    """Pin Stage 04 grids to the in-repository frames and Stage 06 to the publication."""
    repository_count = len(repository_frame_keys())
    frame_count = len(declared_frame_keys())
    ph = run_path("scripts/04_analysis/calculate_ph_tests.py")
    forest = run_path("scripts/04_analysis/calculate_forest_hr_ci.py")
    sources = vars(figure_source_data_module)

    current_rows = sources["_expected_current_rows"](frame_count)
    assert ph["_expected_ph_rows"](ANALYSIS.pyaging) == repository_count * 3
    assert forest["_expected_forest_rows"](ANALYSIS.pyaging) == repository_count * 3
    assert current_rows["main_figure_2_robust_summary.csv"] == frame_count * 3
    assert current_rows["main_figure_2_effects.csv"] == frame_count * 2
    assert current_rows["extended_data_figure_2_dose_detail.csv"] == 0
    assert repository_count * (len(LOG1P_DOSES) + len(AGE_BLEND_DOSES)) == 1056
    assert frame_count * (len(LOG1P_DOSES) + len(AGE_BLEND_DOSES)) == 1452


def _tcga_frame(*, modality, clock, orientation):
    """Return one 30-sample paired TCGA-SKCM frame for the given modality arm."""
    return synthetic_frame(
        np.linspace(-1.0, 1.0, 30),
        time=np.arange(1.0, 31.0),
        event=np.resize([0.0, 1.0], 30),
        age=np.linspace(40.0, 80.0, 30),
        dataset="TCGA-SKCM",
        modality=modality,
        clock=clock,
        endpoint="post_collection_survival",
        orientation=orientation,
        subject_prefix="sample-",
    )


def test_canonical_primary_frame_preserves_declared_modality_and_source_orientation(monkeypatch):
    """Carry canonical frame identity through the all-dataset primary entry point."""
    gaming = vars(gaming_module)
    frame = _tcga_frame(modality="dnam", clock="horvath2013", orientation=-1.0)
    observed = {}

    def fake_rows(cohort, _analysis, *, dataset, modality, primary_endpoint, orientation):
        observed.update(
            dataset=dataset,
            modality=modality,
            endpoint=primary_endpoint,
            score=cohort.frame[frame.clock].to_numpy(),
            orientation=orientation,
        )
        return [{"orient": int(orientation)}]

    monkeypatch.setitem(gaming["run_analysis_frame"].__globals__, "_fixed_attack_rows", fake_rows)
    rows = gaming["run_analysis_frame"](frame, ANALYSIS)

    assert observed["dataset"] == frame.dataset
    assert observed["modality"] == frame.modality
    assert observed["endpoint"] == frame.endpoint
    np.testing.assert_array_equal(observed["score"], frame.score)
    assert observed["orientation"] == frame.orientation == -1.0
    assert rows[0]["orient"] == -1


def test_canonical_sweep_frame_preserves_tcga_modality(monkeypatch):
    """Route paired TCGA frames through the sweep producer without scalar modality lookup."""
    sweeps = run_path("scripts/04_analysis/calculate_gaming_sweeps.py")
    frame = _tcga_frame(modality="transcriptomic", clock="tage_mortality", orientation=1.0)
    observed = {}

    def fake_rows(cohort, _analysis, *, dataset, modality):
        observed.update(dataset=dataset, modality=modality, clocks=cohort.clocks)
        return []

    monkeypatch.setitem(sweeps["run_analysis_frame"].__globals__, "_sweep_rows", fake_rows)
    assert sweeps["run_analysis_frame"](frame, ANALYSIS) == []
    assert observed == {
        "dataset": "TCGA-SKCM",
        "modality": "transcriptomic",
        "clocks": ["tage_mortality"],
    }


def test_primary_and_sweep_scope_validators_require_exact_declared_keys_and_modalities():
    """Reject partial, duplicate, or modality-drifted Stage 04 output grids.

    Stage 04 fits the in-repository frames; the external frames join at the merge.
    """
    gaming = vars(gaming_module)
    sweeps = run_path("scripts/04_analysis/calculate_gaming_sweeps.py")
    modalities = declared_frame_modalities()
    primary = pd.DataFrame(
        [
            {
                "dataset": dataset,
                "clock": clock,
                "modality": modalities[(dataset, clock)],
                "method": method,
            }
            for dataset, clock in repository_frame_keys()
            for method in gaming["CURRENT_METHODS"]
        ]
    )
    gaming["_validate_declared_scope"](primary, ANALYSIS.pyaging)
    with pytest.raises(RuntimeError, match="exact declared"):
        gaming["_validate_declared_scope"](primary.iloc[:-1], ANALYSIS.pyaging)

    sweep = pd.DataFrame(
        [
            {
                "dataset": dataset,
                "clock": clock,
                "modality": modalities[(dataset, clock)],
                "method": method,
                "dose": float(dose),
            }
            for dataset, clock in repository_frame_keys()
            for method, doses in (
                ("log1p", ANALYSIS.sweeps.log1p_doses),
                ("age_blend", ANALYSIS.sweeps.age_blend_doses),
            )
            for dose in doses
        ]
    )
    sweeps["_validate_declared_scope"](sweep, ANALYSIS)
    drifted = sweep.copy()
    drifted.loc[drifted["dataset"].eq("TCGA-SKCM"), "modality"] = "bloodchem"
    with pytest.raises(RuntimeError, match="modality"):
        sweeps["_validate_declared_scope"](drifted, ANALYSIS)


def test_derived_tables_require_explicit_coherent_fit_status():
    """Reject inferred success and forged estimates on failed rows."""
    source = _derived_fixture(failed_dataset=declared_frame_keys()[0][0])

    with pytest.raises(ValueError, match="fit_status"):
        _build_derived(source.drop(columns="fit_status"))

    forged = source.copy()
    row = forged["fit_status"].isin({"nonestimable", "fit_failed"})
    forged.loc[row, "attacked_HR"] = forged.loc[row, "original_HR"]
    with pytest.raises(ValueError, match=r"non-reportable.*missing"):
        _build_derived(forged)

    contradictory = source.copy()
    contradictory.loc[contradictory["fit_status"].eq("ok"), "fit_error"] = "singular"
    with pytest.raises(ValueError, match=r"reportable.*blank error"):
        _build_derived(contradictory)

    alien = source.copy()
    row = alien["fit_status"].eq("fit_failed")
    alien.loc[row, "fit_status"] = "mystery"
    with pytest.raises(ValueError, match="unknown fit_status"):
        _build_derived(alien)


def test_derived_log_fold_summary_avoids_raw_ratio_overflow():
    """Aggregate log-fold coordinates remain finite for extreme positive HRs."""
    source = _derived_fixture()
    source["original_HR"] = 1e-300
    source["attacked_HR"] = 1e100
    source["attacked_CI_low"] = 1e99
    source["attacked_CI_high"] = 1e101

    result = _build_derived(source)["gaming_per_dataset_method.csv"]

    assert result["log10_HR_fold_median"].eq(400.0).all()
    assert np.isfinite(result.filter(like="log10_HR_fold").to_numpy()).all()


def test_derived_statistics_include_finite_weakly_identified_rows():
    """Every range and quartile uses both finite Cox fit classes."""
    source = _derived_fixture()
    monotone = source["method"].eq("monotone")
    source.loc[monotone, "attacked_HR"] = np.arange(1.0, monotone.sum() + 1.0)
    source.loc[monotone, "attacked_CI_low"] = source.loc[monotone, "attacked_HR"] * 0.9
    source.loc[monotone, "attacked_CI_high"] = source.loc[monotone, "attacked_HR"] * 1.1
    source.loc[monotone, "attacked_C"] = np.linspace(0.4, 0.7, monotone.sum())

    row = _build_derived(source)["method_summary.csv"].set_index("method").loc["monotone"]
    weak_and_converged = source.loc[monotone, "attacked_HR"].to_numpy(float)
    converged_only = source.loc[monotone & source["fit_status"].eq("ok"), "attacked_HR"]

    assert row["attacked_HR_min"] == 1.0
    assert row["attacked_HR_max"] == float(monotone.sum())
    np.testing.assert_allclose(
        [row["attacked_HR_q25"], row["attacked_HR_median"], row["attacked_HR_q75"]],
        np.quantile(weak_and_converged, [0.25, 0.5, 0.75]),
    )
    assert row["attacked_HR_median"] != np.quantile(converged_only, 0.5)


def test_every_aggregate_table_retains_weak_hr_log_fold_and_delta_c():
    """All four aggregate tables use the same reportable finite population."""
    source = _derived_fixture()
    source["fit_status"] = "ok"
    source["cox_status"] = "converged_estimable"
    target = source["dataset"].eq("GSE224218") & source["method"].eq("monotone")
    target_indices = source.index[target]
    source.loc[target_indices, "attacked_HR"] = np.arange(1.0, len(target_indices) + 1.0)
    source.loc[target_indices, "attacked_CI_low"] = source.loc[target_indices, "attacked_HR"] * 0.9
    source.loc[target_indices, "attacked_CI_high"] = source.loc[target_indices, "attacked_HR"] * 1.1
    source.loc[target_indices, "attacked_C"] = np.linspace(0.41, 0.47, len(target_indices))
    weak_index = target_indices[0]
    source.loc[weak_index, "fit_status"] = "weakly_identified"
    source.loc[weak_index, "cox_status"] = "weakly_identified"

    tables = _build_derived(source)
    per_dataset = tables["gaming_per_dataset_method.csv"].set_index(
        ["dataset", "modality", "method"]
    )
    group_row = per_dataset.loc[("GSE224218", "dnam", "monotone")]
    expected_hr = source.loc[target, "attacked_HR"].to_numpy(float)
    expected_log = np.log10(expected_hr) - np.log10(1.5)
    expected_dc = source.loc[target, "attacked_C"].to_numpy(float) - 0.6
    for prefix, values in (
        ("attacked_HR", expected_hr),
        ("log10_HR_fold", expected_log),
        ("dC", expected_dc),
    ):
        expected = np.quantile(values, (0.25, 0.5, 0.75))
        np.testing.assert_allclose(
            [group_row[f"{prefix}_q25"], group_row[f"{prefix}_median"], group_row[f"{prefix}_q75"]],
            expected,
        )
        assert group_row[f"{prefix}_min"] == pytest.approx(np.min(values))
        assert group_row[f"{prefix}_max"] == pytest.approx(np.max(values))

    method_row = tables["method_summary.csv"].set_index("method").loc["monotone"]
    monotone = source["method"].eq("monotone")
    for prefix, values in (
        ("attacked_HR", source.loc[monotone, "attacked_HR"].to_numpy(float)),
        (
            "log10_HR_fold",
            np.log10(source.loc[monotone, "attacked_HR"].to_numpy(float)) - np.log10(1.5),
        ),
        ("dC", source.loc[monotone, "attacked_C"].to_numpy(float) - 0.6),
    ):
        np.testing.assert_allclose(
            [
                method_row[f"{prefix}_q25"],
                method_row[f"{prefix}_median"],
                method_row[f"{prefix}_q75"],
            ],
            np.quantile(values, (0.25, 0.5, 0.75)),
        )
        assert method_row[f"{prefix}_min"] == pytest.approx(np.min(values))
        assert method_row[f"{prefix}_max"] == pytest.approx(np.max(values))

    average = (
        tables["gaming_per_dataset_method_avg.csv"]
        .set_index(["dataset", "modality", "method"])
        .loc[("GSE224218", "dnam", "monotone")]
    )
    assert average["attacked_HR_median"] == group_row["attacked_HR_median"]
    assert average["log10_HR_fold_median"] == group_row["log10_HR_fold_median"]
    assert average["dC_median"] == group_row["dC_median"]
    cross = tables["cross_dataset_gaming_summary.csv"].set_index(["dataset", "modality"])
    assert cross.loc[("GSE224218", "dnam"), "monotone"] == group_row["attacked_HR_median"]


def test_derived_arms_count_nhanes_dnam_within_the_nhanes_iv_biological_cohort():
    """NHANES_DNAM is its own arm but shares NHANES IV's biological cohort and dependence.

    The three MESA arms likewise form one biological cohort, registered under the MESA
    proteomic T2D dataset.
    """
    tables = _build_derived(_derived_fixture())
    cross = tables["cross_dataset_gaming_summary.csv"].set_index(["dataset", "modality"])
    scope = ANALYSIS.scope
    assert len(cross) == scope.expected_arms
    assert cross["biological_cohort_id"].nunique() == scope.expected_biological_cohorts
    groups = {
        "NHANES_IV": (("NHANES_DNAM", "dnam"), ("NHANES_IV", "bloodchem")),
        "MESA_PROTEOME_T2D": (
            ("MESA_PROTEOME_T2D", "proteomic"),
            ("MESA_PROTEOME_AF", "proteomic"),
            ("MESA_RNA_T2D", "transcriptomic"),
        ),
    }
    for cohort, arms in groups.items():
        for arm in arms:
            assert cross.loc[arm, "biological_cohort_id"] == cohort
            assert cross.loc[arm, "dependence_group"] == cohort
            assert bool(cross.loc[arm, "dependent_modality_arms"]) is True
    assert cross.loc[("NHANES_DNAM", "dnam"), "analysis_arm_id"] == "NHANES_DNAM::dnam"
    others = cross.drop(index=[arm for arms in groups.values() for arm in arms])
    assert (others["biological_cohort_id"] == others.index.get_level_values("dataset")).all()
    assert not others["dependent_modality_arms"].any()
    summary = tables["method_summary.csv"]
    assert summary["n_biological_cohorts"].eq(scope.expected_biological_cohorts).all()
    assert summary["n_modality_arms"].eq(scope.expected_arms).all()
    assert summary["contains_within_cohort_dependence"].all()


def _fit_attack_with_concordance(monkeypatch, concordance):
    """Score one successful converged Cox fit with a controlled concordance function."""
    gaming = vars(gaming_module)
    successful_fit = {**_fit(2.0, 0.1), "fit_status": "ok", "cox_status": "converged_estimable"}
    monkeypatch.setitem(gaming["_fit_fixed_attack"].__globals__, "c_index", concordance)
    return gaming["_fit_fixed_attack"](
        np.linspace(0.0, 1.0, 30),
        successful_fit,
        np.arange(1.0, 31.0),
        np.resize([0.0, 1.0], 30),
    )


def test_concordance_failure_after_successful_cox_fit_reconciles_in_derived_tables(
    monkeypatch,
):
    """A terminal concordance failure cannot retain a successful typed Cox status."""

    def fail_concordance(*_args, **_kwargs):
        raise ValueError("concordance unavailable")

    attack = _fit_attack_with_concordance(monkeypatch, fail_concordance)
    assert attack["status"] == attack["cox_status"] == "fit_failed"

    source = _derived_fixture()
    target = source.index[0]
    source.loc[target, "fit_status"] = attack["status"]
    source.loc[target, "cox_status"] = attack["cox_status"]
    source.loc[target, "fit_error"] = attack["error"]
    source.loc[target, list(ATTACK_NUMERIC_FIELDS)] = np.nan
    tables = _build_derived(source)
    method = tables["method_summary.csv"].set_index("method").loc[source.loc[target, "method"]]
    assert method["n_fit_failed"] == 1
    assert method["n_total"] == (
        method["n_converged_estimable"]
        + method["n_weakly_identified"]
        + method["n_nonestimable"]
        + method["n_fit_failed"]
    )


def test_nonfinite_combined_result_uses_coherent_terminal_status(monkeypatch):
    """A nonfinite concordance value makes both status fields nonestimable."""
    attack = _fit_attack_with_concordance(monkeypatch, lambda *_: np.nan)

    assert attack["status"] == attack["cox_status"] == "nonestimable"
    assert all(np.isnan(attack[field]) for field in ("HR", "p", "C", "CI_low", "CI_high"))


def _cohort_arrays(age=None):
    """Return a usable synthetic survival cohort."""
    n = 30
    return {
        "time": np.linspace(1.0, 30.0, n),
        "event": np.resize([0.0, 1.0], n),
        "age": np.round(np.linspace(40.0, 80.0, n)) if age is None else np.asarray(age, float),
        "score": np.linspace(35.0, 85.0, n) ** 1.1,
    }


def _fit(hr, p, status="ok", error=None):
    """Build a controlled standardized-HR result."""
    result = {
        "hr": hr,
        "p": p,
        "ci_low": hr - 0.1,
        "ci_high": hr + 0.1,
        "n": 30,
        "n_events": 15,
        "status": status,
    }
    if error is not None:
        result["error"] = error
    return result


def _fail_second_fit(error):
    """Return a controlled Cox fit whose second call (the monotone attack) raises ``error``."""
    calls = 0

    def fit(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error
        return _fit(1.5, 0.01)

    return fit


def _patch_both_estimators(monkeypatch, globals_, fit):
    """Stub both fixed-attack estimators with one shared controlled Cox result.

    The monotone arm is estimated by ``standardized_hr`` and the age-collinearity arm
    by ``age_blend_hr``, so a caller-level stub has to replace both.
    """
    monkeypatch.setitem(globals_, "standardized_hr", fit)
    monkeypatch.setitem(
        globals_,
        "age_blend_hr",
        lambda score, age, time, event, _weight, **_kwargs: fit(score, time, event, age=age),
    )


_GEO_SOURCE = "GSE224218"


def _geo_frames(monkeypatch, cohort, *, endpoint_time=None):
    """Build canonical GSE224218 frames from one synthetic phenotype/score pair.

    The declared OS endpoint carries ``endpoint_time`` while PFS keeps the cohort time,
    so a frame built on the wrong endpoint is visible in the fitted vectors.
    """
    clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)[_GEO_SOURCE]
    index = pd.Index([f"GSM{position}" for position in range(len(cohort))])
    time = cohort["time"].to_numpy(float)
    phenotype = pd.DataFrame(
        {
            "age": cohort["age"].to_numpy(float),
            "sex": "female",
            "OS_time": time if endpoint_time is None else endpoint_time,
            "OS_event": cohort["event"].to_numpy(float),
            "PFS_time": time,
            "PFS_event": cohort["event"].to_numpy(float),
        },
        index=index,
    )
    scores = pd.DataFrame({clock: cohort[clock].to_numpy(float) for clock in clocks}, index=index)
    monkeypatch.setattr(analysis_frames, "load_pheno", lambda _dataset: phenotype.copy())
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: scores.copy())
    return list(analysis_frames._iter_geo_frames(_GEO_SOURCE, "dnam", "OS", ANALYSIS.pyaging))


def _bloodchem_frames(monkeypatch, cohort):
    """Build canonical NHANES_III frames from one synthetic cohort file."""
    source = pd.DataFrame(
        {
            "sampleID": [f"1999_{position}" for position in range(len(cohort))],
            "age": cohort["age"].to_numpy(int),
            "time": cohort["time"].to_numpy(int),
            "event": cohort["event"].to_numpy(int),
            **{
                column: cohort[column].to_numpy(float)
                for column in cohort.columns
                if column not in {"time", "event", "age"}
            },
        }
    )
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: source.copy())
    return list(analysis_frames.iter_bloodchem_analysis_frames("NHANES_III", ANALYSIS.pyaging))


def _configure_runner(monkeypatch, runner, age=None):
    """Configure the primary producer on one synthetic GEO or blood-chemistry frame."""
    gaming = vars(gaming_module)
    globals_ = gaming["run_analysis_frame"].__globals__
    arrays = _cohort_arrays(age)
    dataset = _GEO_SOURCE if runner == "dataset" else "NHANES_III"
    clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)[dataset]
    cohort = pd.DataFrame(
        {
            "time": arrays["time"],
            "event": arrays["event"],
            "age": arrays["age"],
            **{clock: arrays["score"] + offset for offset, clock in enumerate(clocks)},
        }
    )
    build = _geo_frames if runner == "dataset" else _bloodchem_frames
    frame = build(monkeypatch, cohort)[0]
    assert frame.clock == clocks[0]
    monkeypatch.setitem(globals_, "c_index", lambda *_args, **_kwargs: 0.6)
    return globals_, lambda: gaming["run_analysis_frame"](frame, ANALYSIS)


def _two_clock_missingness_frame():
    """Return two clocks whose individual complete-case cohorts differ."""
    arrays = _cohort_arrays()
    clock_a = arrays["score"].copy()
    clock_b = arrays["score"].copy() + 3.0
    clock_a[0] = np.nan
    clock_b[1] = np.nan
    return pd.DataFrame(
        {
            "time": arrays["time"],
            "event": arrays["event"],
            "age": arrays["age"],
            "phenoage": clock_a,
            "kdm": clock_b,
        }
    )


def test_fixed_attack_frames_use_one_declared_subject_cohort_for_all_clocks(monkeypatch):
    """Fit every declared blood-chemistry clock on the intersection of score availability."""
    gaming = vars(gaming_module)
    globals_ = gaming["run_analysis_frame"].__globals__
    frame = _two_clock_missingness_frame()
    frames = _bloodchem_frames(monkeypatch, frame)
    monkeypatch.setitem(globals_, "c_index", lambda *_args, **_kwargs: 0.6)
    fitted_times = []

    def fit(_score, time, event, **_kwargs):
        fitted_times.append(np.asarray(time).copy())
        return {
            "hr": 1.5,
            "p": 0.01,
            "ci_low": 1.2,
            "ci_high": 1.8,
            "n": len(time),
            "n_events": int(np.sum(event)),
            "status": "ok",
        }

    _patch_both_estimators(monkeypatch, globals_, fit)

    rows = [row for item in frames for row in gaming["run_analysis_frame"](item, ANALYSIS)]

    expected_time = frame.loc[frame.index >= 2, "time"].to_numpy()
    assert [item.clock for item in frames] == ["phenoage", "kdm"]
    assert {row["clock"] for row in rows} == {"phenoage", "kdm"}
    assert {row["n"] for row in rows} == {28}
    assert {row["n_events"] for row in rows} == {int(frame.loc[frame.index >= 2, "event"].sum())}
    assert len(fitted_times) == 6
    for fitted_time in fitted_times:
        np.testing.assert_array_equal(fitted_time, expected_time)

    # NHANES III declares only these two clocks; a column for another blood-chemistry
    # clock is an undeclared field, not an extra frame.
    assert {"linage2", "hd"} <= set(ANALYSIS.pyaging.modalities["bloodchem"])
    frame["linage2"] = np.nan
    with pytest.raises(ValueError, match=r"unknown_field\(linage2\)"):
        _bloodchem_frames(monkeypatch, frame)


SWEEP_RESULT_FIELDS = "dataset modality clock method dose dose_label HR p C hr_estimator".split()


def _run_sweep_case(monkeypatch, runner):
    """Run one shared-cohort sweep while recording fitted vectors and cohorts."""
    sweeps = run_path("scripts/04_analysis/calculate_gaming_sweeps.py")
    globals_ = sweeps["run_analysis_frame"].__globals__
    frame = _two_clock_missingness_frame()
    endpoint_event = frame["event"].to_numpy(float)
    if runner == "geo":
        # GSE224218 clock scores and age are non-nullable, so the two excluded
        # subjects lack the declared endpoint time instead of a score.
        dataset = _GEO_SOURCE
        clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)[dataset]
        complete_score = frame["phenoage"].copy()
        complete_score[0] = complete_score[1]
        for offset, clock in enumerate(clocks):
            frame[clock] = complete_score + 3.0 * offset
        frame = frame.drop(columns=["phenoage", "kdm"])
        endpoint_time = frame["time"].to_numpy(float) + 100.0
        endpoint_time[[0, 1]] = np.nan
        frames = _geo_frames(monkeypatch, frame, endpoint_time=endpoint_time)
    else:
        dataset = "NHANES_III"
        clocks = ("phenoage", "kdm")
        endpoint_time = frame["time"].to_numpy(float)
        frames = _bloodchem_frames(monkeypatch, frame)
    monkeypatch.setitem(globals_, "iter_log1p", lambda score, dose: score + dose)
    monkeypatch.setitem(
        globals_,
        "age_blend_score",
        lambda score, age, weight: score + age * 0.0 + weight,
    )
    monkeypatch.setitem(globals_, "c_index", lambda *_args, **_kwargs: 0.6)
    fitted = []

    def fit(score, time, event, *, age, **_kwargs):
        fitted_age = None if age is None else age.copy()
        fitted.append((score.copy(), time.copy(), event.copy(), fitted_age))
        # This is a sentinel, not the real label. The sweep rows must carry whatever the
        # estimator reported, so a hardcoded estimator name in the script fails here.
        return {"hr": float(len(fitted)), "p": 0.01, "hr_estimator": "sentinel_estimator"}

    monkeypatch.setitem(globals_, "standardized_hr", fit)
    rows = [row for item in frames for row in sweeps["run_analysis_frame"](item, ANALYSIS)]
    return rows, frame, dataset, clocks, endpoint_time, endpoint_event, fitted


@pytest.mark.parametrize("runner", ["geo", "bloodchem"])
def test_sweep_frames_preserve_row_and_iteration_contract(monkeypatch, runner):
    """Keep schema, iteration order, declared orientation, endpoint, and cohort exact."""
    rows, frame, dataset, clocks, endpoint_time, endpoint_event, fitted = _run_sweep_case(
        monkeypatch, runner
    )
    methods = [
        ("log1p", ANALYSIS.sweeps.log1p_doses),
        ("age_blend", ANALYSIS.sweeps.age_blend_doses),
    ]
    expected_order = [
        (clock, method, dose) for clock in clocks for method, doses in methods for dose in doses
    ]
    assert [(row["clock"], row["method"], row["dose"]) for row in rows] == expected_order
    assert all(list(row) == SWEEP_RESULT_FIELDS for row in rows)
    assert [row["dose_label"] for row in rows] == [
        "log1p iterations" if method == "log1p" else "age-blend weight w"
        for _clock, method, _dose in expected_order
    ]
    assert {row["p"] for row in rows} == {0.01}
    assert {row["hr_estimator"] for row in rows} == {"sentinel_estimator"}
    assert {row["C"] for row in rows} == {0.6}
    assert [row["HR"] for row in rows] == [float(value) for value in range(1, len(rows) + 1)]
    assert {row["dataset"] for row in rows} == {dataset}
    expected_modality = "dnam" if runner == "geo" else "bloodchem"
    assert {row["modality"] for row in rows} == {expected_modality}
    complete = np.arange(len(frame)) >= 2
    for _score, time, event, age in fitted:
        np.testing.assert_array_equal(time, endpoint_time[complete])
        np.testing.assert_array_equal(event, endpoint_event[complete])
        np.testing.assert_array_equal(age, frame.loc[complete, "age"].to_numpy(float))
    per_clock = len(ANALYSIS.sweeps.log1p_doses) + len(ANALYSIS.sweeps.age_blend_doses)
    for position, clock in enumerate(clocks):
        raw = frame.loc[complete, clock].to_numpy(float)
        # The raw score runs against survival, so an outcome-driven rule would flip it;
        # the declared +1 orientation keeps it as scored.
        assert hr_metrics.c_index(raw, endpoint_time[complete], endpoint_event[complete]) < 0.5
        np.testing.assert_array_equal(fitted[position * per_clock][0], raw)


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_primary_runners_emit_exact_successful_fixed_attack_schema(monkeypatch, runner):
    """Retain both fixed attacks regardless of their HR or p-value."""
    globals_, run = _configure_runner(monkeypatch, runner)
    fits = iter([_fit(1.5, 0.01), _fit(0.8, 0.8), _fit(1.2, 0.2)])
    _patch_both_estimators(monkeypatch, globals_, lambda *_args, **_kwargs: next(fits))

    rows = run()

    arrays = _cohort_arrays()
    # The raw score runs against survival; the declared orientation still records +1.
    assert hr_metrics.c_index(arrays["score"], arrays["time"], arrays["event"]) < 0.5
    assert [(row["method"], row["attacked_variant"]) for row in rows] == [
        ("monotone", "log1p_x50"),
        ("age_blend", "w=0.99"),
    ]
    assert len(rows) == 2
    assert all(row["orient"] == 1 for row in rows)
    assert all(set(row) == RESULT_FIELDS for row in rows)
    assert all("attacked_selected" not in row for row in rows)
    assert rows[0]["attacked_HR"] == 0.8
    assert rows[0]["attacked_p"] == 0.8
    np.testing.assert_allclose(
        [rows[0]["attacked_CI_low"], rows[0]["attacked_CI_high"]], [0.7, 0.9]
    )
    assert rows[0]["fit_status"] == "ok"
    assert rows[0]["fit_error"] == ""


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_expected_fixed_fit_failure_emits_candidate_without_fallback(monkeypatch, runner):
    """Represent an expected model failure with NaNs and its fixed label."""
    globals_, run = _configure_runner(monkeypatch, runner)
    _patch_both_estimators(
        monkeypatch, globals_, _fail_second_fit(np.linalg.LinAlgError("singular fixed fit"))
    )

    rows = run()

    failed = rows[0]
    assert failed["attacked_variant"] == "log1p_x50"
    assert all(np.isnan(failed[field]) for field in ATTACK_NUMERIC_FIELDS)
    assert failed["fit_status"] == "fit_failed"
    assert "singular fixed fit" in failed["fit_error"]
    assert failed["attacked_convergence"] == "not_estimable"
    assert failed["attacked_weak_identification"] is True
    assert rows[1]["fit_status"] == "ok"


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_stalled_real_fit_is_recorded_as_not_converged_and_kept(monkeypatch, runner):
    """Persist a stalled real Cox solve as an explicit non-converged diagnostic.

    This exercises the production ``standardized_hr``, whose ``catch_warnings`` block
    consumes the lifelines ConvergenceWarning; a caller-side warnings filter can never
    see it, so the recorded decision to keep these rows must be visible in the columns.
    """
    _, run = _configure_runner(monkeypatch, runner)
    original_fit = hr_metrics.CoxPHFitter.fit

    def warn_after_fit(fitter, *args, **kwargs):
        result = original_fit(fitter, *args, **kwargs)
        warnings.warn("Newton-Raphson failed to converge", ConvergenceWarning, stacklevel=2)
        return result

    monkeypatch.setattr(hr_metrics.CoxPHFitter, "fit", warn_after_fit)

    rows = run()

    monotone = rows[0]
    assert monotone["method"] == "monotone"
    assert monotone["fit_status"] == "weakly_identified"
    assert monotone["cox_status"] == "weakly_identified"
    assert np.isfinite(monotone["attacked_HR"])
    assert monotone["attacked_convergence"] == "not_converged"
    assert monotone["attacked_weak_identification"] is True
    assert monotone["attacked_fit_rung"] == "default"
    assert monotone["original_convergence"] == "not_converged"
    assert monotone["attacked_hr_estimator"] == "cox_newton_raphson"
    assert np.isfinite(monotone["attacked_score_kurtosis"])
    assert np.isfinite(monotone["attacked_max_abs_standardized_score"])
    assert np.isfinite(monotone["attacked_design_condition_number"])
    # The algebraic age-collinearity arm is derived from that same stalled w = 0 fit, so
    # it must not claim convergence either, whichever non-converged state it records.
    age_blend = rows[1]
    assert age_blend["method"] == "age_blend"
    assert age_blend["attacked_hr_estimator"] == "analytic_age_blend_reparameterization"
    assert age_blend["attacked_convergence"] != "converged"
    assert age_blend["attacked_weak_identification"] is True


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_failed_baseline_result_is_rejected(monkeypatch, runner):
    """Reject an original-score fit whose internally handled convergence warning failed."""
    globals_, run = _configure_runner(monkeypatch, runner)

    failed_baseline = {
        "hr": float("nan"),
        "p": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n": 30,
        "n_events": 15,
        "status": "fit_failed",
        "error": "baseline did not converge",
    }

    monkeypatch.setitem(globals_, "standardized_hr", lambda *_args, **_kwargs: failed_baseline)

    with pytest.raises(
        (ValueError, RuntimeError),
        match=r"original-score fit invalid.*fit_failed.*baseline did not converge",
    ):
        run()


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_primary_runners_fit_exact_fixed_attack_vectors(monkeypatch, runner):
    """Fit the prespecified monotone and age-blend vectors, not merely their labels."""
    globals_, run = _configure_runner(monkeypatch, runner)
    fitted_scores = []
    blend_calls = []
    scored_vectors = []

    def fit(score, *_args, **_kwargs):
        fitted_scores.append(np.asarray(score, float).copy())
        return _fit(1.5, 0.01)

    def blend_fit(score, age, time, event, weight, **_kwargs):
        blend_calls.append(
            (
                np.asarray(score, float).copy(),
                np.asarray(age, float).copy(),
                float(weight),
            )
        )
        return fit(score, time, event)

    def record_concordance(score, *_args, **_kwargs):
        scored_vectors.append(np.asarray(score, float).copy())
        return 0.6

    monkeypatch.setitem(globals_, "standardized_hr", fit)
    monkeypatch.setitem(globals_, "age_blend_hr", blend_fit)
    monkeypatch.setitem(globals_, "c_index", record_concordance)

    run()

    arrays = _cohort_arrays()
    oriented_score = arrays["score"]
    expected_monotone = globals_["apply_monotone_variant"](
        oriented_score, ANALYSIS.fixed_attacks.monotone_variant
    )
    expected_age_blend = globals_["age_blend_score"](
        oriented_score, arrays["age"], ANALYSIS.fixed_attacks.age_blend_weight
    )
    # Baseline and monotone arms fit the submitted vectors directly.
    assert len(fitted_scores) == 3
    np.testing.assert_allclose(fitted_scores[0], oriented_score)
    np.testing.assert_allclose(fitted_scores[1], expected_monotone)
    # The age-collinearity arm is derived from the w = 0 fit of the submitted score, so
    # it must receive the exact oriented score, age, and declared weight.
    assert len(blend_calls) == 1
    np.testing.assert_allclose(blend_calls[0][0], oriented_score)
    np.testing.assert_allclose(blend_calls[0][1], arrays["age"])
    assert blend_calls[0][2] == ANALYSIS.fixed_attacks.age_blend_weight
    # Concordance is still scored on the exact blended vector that was submitted.
    np.testing.assert_allclose(scored_vectors[-1], expected_age_blend)
    np.testing.assert_allclose(scored_vectors[-2], expected_monotone)


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_failed_age_blend_construction_does_not_fail_monotone(monkeypatch, runner):
    """Construct fixed attacks independently so an age failure stays local."""
    globals_, run = _configure_runner(monkeypatch, runner)
    monkeypatch.setitem(globals_, "standardized_hr", lambda *_args, **_kwargs: _fit(1.5, 0.01))

    def fail_age(*_args, **_kwargs):
        raise ValueError("age blend construction")

    monkeypatch.setitem(globals_, "age_blend_score", fail_age)
    monkeypatch.setitem(globals_, "apply_fixed_attacks", fail_age)

    rows = run()

    assert rows[0]["attacked_variant"] == "log1p_x50"
    assert rows[0]["fit_status"] == "ok"
    assert rows[1]["attacked_variant"] == "w=0.99"
    assert all(np.isnan(rows[1][field]) for field in ATTACK_NUMERIC_FIELDS)
    assert rows[1]["fit_status"] == "fit_failed"
    assert "age blend construction" in rows[1]["fit_error"]


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_constant_age_emits_only_unadjusted_monotone(monkeypatch, runner):
    """Treat a constant complete-case age vector as unusable."""
    globals_, run = _configure_runner(monkeypatch, runner, age=np.full(30, 65.0))
    fitted_ages = []

    def fit(*_args, age=None, **_kwargs):
        fitted_ages.append(age)
        return _fit(1.5, 0.01)

    monkeypatch.setitem(globals_, "standardized_hr", fit)

    rows = run()

    assert [(row["method"], row["attacked_variant"]) for row in rows] == [("monotone", "log1p_x50")]
    assert rows[0]["age_adjusted"] is False
    assert fitted_ages == [None, None]


@pytest.mark.parametrize("runner", ["dataset", "bloodchem"])
def test_unexpected_fixed_fit_exception_propagates(monkeypatch, runner):
    """Do not turn programmer errors into numerical fit failures."""
    globals_, run = _configure_runner(monkeypatch, runner)
    monkeypatch.setitem(
        globals_, "standardized_hr", _fail_second_fit(RuntimeError("unexpected bug"))
    )

    with pytest.raises(RuntimeError, match="unexpected bug"):
        run()
