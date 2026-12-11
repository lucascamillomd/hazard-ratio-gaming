"""Tests for privacy-preserving martingale diagnostic source data."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from runner_loader import load_runner

from hrgaming.analysis_frames import (
    AnalysisFrame,
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
    repository_frame_keys,
)
from hrgaming.configuration import load_analysis
from hrgaming.core.diagnostics import (
    BOOTSTRAP_CONDITIONING,
    CENTER_DEFINITION,
    COX_REFIT_PER_BOOTSTRAP,
    MARTINGALE_BIN_COLUMNS,
    MARTINGALE_SMOOTH_COLUMNS,
    aligned_martingale_residuals,
    interval_definition,
    lowess_delta_basis,
)
from hrgaming.core.diagnostics import (
    martingale_source as _configured_martingale_source,
)
from hrgaming.figures.extended_data_figure_9.data import (
    validate_martingale_panel_sources,
)
from hrgaming.figures.extended_data_figure_9.data import (
    validate_martingale_sources as _validate_martingale_sources,
)
from hrgaming.figures.extended_data_figure_9.source_builder import _build_frame_aggregates

_TEST_MARTINGALE = load_analysis().martingale
INTERVAL_DEFINITION = interval_definition(_TEST_MARTINGALE)
LOWESS_DELTA_BASIS = lowess_delta_basis(_TEST_MARTINGALE)
LOWESS_FRACTION = _TEST_MARTINGALE.lowess_fraction
LOWESS_ROBUST_ITERATIONS = _TEST_MARTINGALE.lowess_robust_iterations
LOWESS_DELTA_FRACTION = _TEST_MARTINGALE.lowess_delta_fraction

source_script = load_runner("src/hrgaming/cli/calculate_martingale_source_data.py")


_ANALYSIS = load_analysis()


def martingale_source(score, time, event, age, **kwargs):
    """Exercise the explicitly configured algorithm with test-local controls."""
    controls = {"n_boot": 20, "seed": 7, "n_bins": 20, "x_grid_size": 80}
    controls.update(kwargs)
    return _configured_martingale_source(
        score, time, event, age, config=_ANALYSIS.martingale, **controls
    )


def validate_martingale_sources(bins, smooths):
    """Validate paired fixtures against the versioned diagnostic settings."""
    return _validate_martingale_sources(bins, smooths, _ANALYSIS.martingale)


def _build_martingale_source_tables(frames, **overrides):
    """Build tables with explicit test-local typed control changes."""
    max_workers = overrides.pop("max_workers", 1)
    config = replace(_ANALYSIS.martingale, **overrides)
    return source_script.build_martingale_source_tables(
        frames, config=config, max_workers=max_workers
    )


PRIVACY_BLACKLIST = {
    "row_id",
    "sample",
    "sample_id",
    "participant_id",
    "gsm",
    "id",
    "age",
    "time",
    "event",
    "z",
    "resid",
    "score",
}


def _synthetic_survival(seed=51, n=120):
    """Return a stable synthetic age-only Cox diagnostic input."""
    rng = np.random.default_rng(seed)
    age = rng.normal(64.0, 8.0, n)
    score = 0.25 * (age - age.mean()) / age.std() + rng.normal(size=n)
    event_time = rng.exponential(
        scale=12.0 / np.exp(0.35 * (age - age.mean()) / age.std()),
    )
    censor_time = rng.exponential(scale=24.0, size=n)
    time = np.minimum(event_time, censor_time) + 0.05
    event = (event_time <= censor_time).astype(float)
    return score, time, event, age


def test_martingale_source_aligns_residuals_and_aggregates_every_subject_once():
    """Use input-aligned age-model residuals in deterministic equal-frequency bins."""
    score, time, event, age = _synthetic_survival()

    bins, smooth, status = martingale_source(
        score,
        time,
        event,
        age,
        n_boot=20,
        seed=17,
        n_bins=20,
        x_grid_size=80,
    )

    assert status == "ok"
    assert bins["n_bin"].sum() == len(score)
    assert len(bins) == 20
    assert bins["bin_index"].tolist() == list(range(1, 21))
    assert bins["n_bin"].max() - bins["n_bin"].min() <= 1

    z = (score - score.mean()) / score.std(ddof=0)
    fit_frame = pd.DataFrame({"time": time, "event": event, "age": age})
    cph = CoxPHFitter().fit(fit_frame, "time", "event")
    residuals = aligned_martingale_residuals(cph, fit_frame).to_numpy()
    order = np.argsort(z, kind="mergesort")
    expected_bin = np.empty(len(z), dtype=int)
    expected_bin[order] = np.floor(np.arange(len(z)) * 20 / len(z)).astype(int) + 1
    expected_means = [residuals[expected_bin == index].mean() for index in range(1, 21)]
    assert np.allclose(bins["residual_mean"], expected_means)

    assert len(smooth) == 80
    assert np.allclose(
        smooth["x_grid"].iloc[[0, -1]],
        np.quantile(z, [0.02, 0.98]),
    )
    assert np.isfinite(smooth[["x_grid", "center", "low", "high"]]).all().all()
    assert (smooth["low"] <= smooth["high"]).all()
    assert smooth[["n", "n_events", "n_boot", "seed", "status"]].nunique().eq(1).all()


def test_martingale_bootstrap_is_reproducible_and_seed_only_changes_bands():
    """Repeat the bytes and data with one local seed while preserving the original center."""
    inputs = _synthetic_survival(seed=72)

    first = martingale_source(*inputs, n_boot=20, seed=9, x_grid_size=80)
    repeated = martingale_source(*inputs, n_boot=20, seed=9, x_grid_size=80)
    different = martingale_source(*inputs, n_boot=20, seed=10, x_grid_size=80)

    pd.testing.assert_frame_equal(first[0], repeated[0], check_exact=True)
    pd.testing.assert_frame_equal(first[1], repeated[1], check_exact=True)
    pd.testing.assert_frame_equal(
        first[0].drop(columns="seed"),
        different[0].drop(columns="seed"),
        check_exact=True,
    )
    assert first[0]["seed"].iat[0] != different[0]["seed"].iat[0]
    assert np.array_equal(first[1]["center"], different[1]["center"])
    assert not np.array_equal(
        first[1][["low", "high"]].to_numpy(),
        different[1][["low", "high"]].to_numpy(),
    )


def test_martingale_source_reports_lifelines_fit_failure(monkeypatch):
    """Return an explicit status only when the validated age-only Cox fit fails."""

    def fail_fit(*args, **kwargs):
        raise ConvergenceError("forced lifelines failure")

    monkeypatch.setattr("hrgaming.core.diagnostics.CoxPHFitter.fit", fail_fit)

    bins, smooth, status = martingale_source(*_synthetic_survival())

    assert status == "fit_failed"
    assert bins.empty
    assert smooth.empty


def test_martingale_source_propagates_unexpected_programming_errors(monkeypatch):
    """Do not mislabel an unexpected implementation RuntimeError as a fit failure."""

    def fail_fit(*args, **kwargs):
        raise RuntimeError("programmer defect")

    monkeypatch.setattr("hrgaming.core.diagnostics.CoxPHFitter.fit", fail_fit)

    with pytest.raises(RuntimeError, match="programmer defect"):
        martingale_source(*_synthetic_survival())


def test_pure_martingale_outputs_contain_only_aggregate_rows():
    """Never expose a subject-level score, residual, survival field, or identifier."""
    score, time, event, age = _synthetic_survival(n=101)

    bins, smooth, status = martingale_source(
        score,
        time,
        event,
        age,
        n_boot=20,
        n_bins=20,
    )

    assert status == "ok"
    assert PRIVACY_BLACKLIST.isdisjoint(bins.columns)
    assert PRIVACY_BLACKLIST.isdisjoint(smooth.columns)
    assert len(bins) <= 20 < len(score)
    assert len(smooth) == 80 < len(score)


def test_martingale_minimum_cell_privacy_for_ten_subjects():
    """Use two five-person bins instead of exporting singleton cells at n=10."""
    inputs = _synthetic_survival(seed=10, n=10)

    bins, _, status = martingale_source(*inputs, n_boot=20, n_bins=20)

    assert status == "ok"
    assert bins["n_bin"].tolist() == [5, 5]
    assert bins["n_bin"].sum() == 10


@pytest.mark.parametrize(
    "score",
    [
        np.repeat(np.arange(5, dtype=float), 4),
        np.repeat(np.arange(6, dtype=float), [3, 7, 4, 6, 5, 5]),
    ],
)
def test_martingale_bins_keep_tied_scores_together(score):
    """Never place one standardized score value in two adjacent aggregate bins."""
    _, time, event, age = _synthetic_survival(seed=44, n=len(score))

    bins, _, status = martingale_source(score, time, event, age, n_boot=20, n_bins=20)

    assert status == "ok"
    assert bins["n_bin"].sum() == len(score)
    assert bins["n_bin"].ge(5).all()
    assert (bins["z_max"].to_numpy()[:-1] < bins["z_min"].to_numpy()[1:]).all()


def test_martingale_outputs_are_invariant_to_input_row_permutation():
    """Canonicalize fitted pairs so subject order cannot alter bins or bootstrap rows."""
    score, time, event, age = _synthetic_survival(seed=91, n=80)
    score = np.round(score, 1)
    permutation = np.random.default_rng(81).permutation(len(score))

    direct = martingale_source(score, time, event, age, n_boot=20, seed=73)
    shuffled = martingale_source(
        score[permutation],
        time[permutation],
        event[permutation],
        age[permutation],
        n_boot=20,
        seed=73,
    )

    assert direct[2] == shuffled[2] == "ok"
    pd.testing.assert_frame_equal(direct[0], shuffled[0], check_exact=True)
    pd.testing.assert_frame_equal(direct[1], shuffled[1], check_exact=True)


def _analysis_frames():
    """Build every unique injected in-repository frame in deterministic canonical order.

    The builder appends the external frames' delivered aggregates after them.
    """
    score, time, event, age = _synthetic_survival(n=120)
    frames = []
    modalities = declared_frame_modalities()
    endpoints = declared_dataset_endpoints()
    for frame_index, (dataset, clock) in enumerate(repository_frame_keys()):
        shifted_score = score + frame_index * 0.01
        frames.append(
            AnalysisFrame(
                dataset=dataset,
                modality=modalities[(dataset, clock)],
                clock=clock,
                endpoint=endpoints[dataset],
                score=shifted_score,
                time=time,
                event=event,
                age=age,
                subject_id=np.asarray([f"{dataset}_{index}" for index in range(len(score))]),
                orientation=1.0,
                n=len(score),
                n_events=int(event.sum()),
            )
        )
    return frames


def _fake_source(score, time, event, age, *, n_boot, seed, n_bins, x_grid_size, config):
    """Return small deterministic aggregate tables for source-script contract tests."""
    z_mean = np.linspace(-0.95, 0.95, n_bins)
    half_width = 0.02
    n_bin = np.full(n_bins, len(score) // n_bins, dtype=int)
    n_bin[: len(score) % n_bins] += 1
    bins = pd.DataFrame(
        {
            "bin_index": np.arange(1, n_bins + 1),
            "n_bin": n_bin,
            "z_mean": z_mean,
            "z_min": z_mean - half_width,
            "z_max": z_mean + half_width,
            "residual_mean": np.zeros(n_bins),
            "residual_se": np.full(n_bins, 0.1),
            "n": len(score),
            "n_events": int(np.sum(event)),
            "n_boot": n_boot,
            "seed": seed,
            "status": "ok",
            "failure_reason": "none",
        }
    )
    # The configured 2nd and 98th percentiles fall inside the first and last bins; their
    # means are consistent values for them.
    grid = np.linspace(float(z_mean[0]), float(z_mean[-1]), x_grid_size)
    smooth = pd.DataFrame(
        {
            "x_grid": grid,
            "center": np.zeros(x_grid_size),
            "low": np.full(x_grid_size, -0.1),
            "high": np.full(x_grid_size, 0.1),
            "center_definition": CENTER_DEFINITION,
            "interval_definition": INTERVAL_DEFINITION,
            "bootstrap_conditioning": BOOTSTRAP_CONDITIONING,
            "cox_refit_per_bootstrap": COX_REFIT_PER_BOOTSTRAP,
            "lowess_fraction": LOWESS_FRACTION,
            "lowess_robust_iterations": LOWESS_ROBUST_ITERATIONS,
            "lowess_delta_fraction": LOWESS_DELTA_FRACTION,
            "lowess_delta_basis": LOWESS_DELTA_BASIS,
            "n": len(score),
            "n_events": int(np.sum(event)),
            "n_boot": n_boot,
            "seed": seed,
            "status": "ok",
            "failure_reason": "none",
        }
    )
    return bins, smooth, "ok"


@requires_committed_results
def test_source_builder_audits_all_declared_frames_and_uses_stable_seeds(monkeypatch):
    """Derive every canonical frame seed from the typed seed-42 configuration."""
    frames = _analysis_frames()
    monkeypatch.setattr(source_script, "martingale_source", _fake_source)

    bins, smooth = _build_martingale_source_tables(
        frames,
        n_boot=200,
        n_bins=20,
        x_grid_size=80,
    )

    frame_count = len(declared_frame_keys())
    repository_count = len(repository_frame_keys())
    assert len(bins) == frame_count * 20
    assert len(smooth) == frame_count * 80
    keys = ["dataset", "modality", "clock", "endpoint"]
    assert bins[keys].drop_duplicates().shape[0] == frame_count
    computed = bins.loc[bins.dataset.isin({dataset for dataset, _ in repository_frame_keys()})]
    seed_by_frame = computed.drop_duplicates(keys).set_index(keys)["seed"].tolist()
    assert _ANALYSIS.martingale.base_seed == 42
    assert seed_by_frame == list(range(42, 42 + repository_count))
    assert computed.groupby(keys)["n_bin"].sum().eq(120).all()
    assert PRIVACY_BLACKLIST.isdisjoint(bins.columns)
    assert PRIVACY_BLACKLIST.isdisjoint(smooth.columns)


@requires_committed_results
def test_source_builder_success_package_satisfies_publication_validator(monkeypatch):
    """Keep source-generation and publication-validation contracts aligned end to end."""
    monkeypatch.setattr(source_script, "martingale_source", _fake_source)
    bins, smooths = _build_martingale_source_tables(_analysis_frames())
    validated_bins, validated_smooths = validate_martingale_sources(bins, smooths)
    assert validated_bins.shape == (len(declared_frame_keys()) * 20, 18)
    assert validated_smooths.shape == (len(declared_frame_keys()) * 80, 23)


def test_source_builder_enforces_bootstrap_privacy_controls_before_dispatch(monkeypatch):
    """Reject an undersized percentile bootstrap even when the worker is injected."""
    monkeypatch.setattr(source_script, "martingale_source", _fake_source)

    with pytest.raises(ValueError, match=r"n_boot.*20"):
        _build_martingale_source_tables(_analysis_frames(), n_boot=1)


@pytest.mark.parametrize(
    ("max_workers", "permutation_seed"), [(1, 4), (4, 8)], ids=("sequential", "parallel")
)
@requires_committed_results
def test_builder_output_is_canonical_regardless_of_frame_order_and_workers(
    monkeypatch, max_workers, permutation_seed
):
    """Tie each seed and row to its declared frame key, independent of completion order."""
    monkeypatch.setattr(source_script, "martingale_source", _fake_source)
    monkeypatch.setattr(source_script, "ProcessPoolExecutor", ThreadPoolExecutor)
    frames = _analysis_frames()
    order = np.random.default_rng(permutation_seed).permutation(len(frames))
    shuffled = [frames[index] for index in order]

    direct = _build_martingale_source_tables(frames, max_workers=1)
    reordered = _build_martingale_source_tables(shuffled, max_workers=max_workers)

    pd.testing.assert_frame_equal(direct[0], reordered[0], check_exact=True)
    pd.testing.assert_frame_equal(direct[1], reordered[1], check_exact=True)


def test_real_process_worker_pickles_frame_and_returns_valid_aggregates():
    """Exercise the production worker through an actual spawned process boundary."""
    score, time, event, age = _synthetic_survival(seed=109, n=120)
    frame = AnalysisFrame(
        dataset="synthetic",
        modality="test",
        clock="clock",
        endpoint="OS",
        score=score,
        time=time,
        event=event,
        age=age,
        subject_id=np.asarray([f"subject_{index}" for index in range(len(score))]),
        orientation=1.0,
        n=len(score),
        n_events=int(event.sum()),
    )
    payload = (0, frame, _ANALYSIS.martingale.base_seed, 20, 20, 80, _ANALYSIS.martingale)

    with ProcessPoolExecutor(max_workers=1) as executor:
        index, seed, bins, smooths = executor.submit(_build_frame_aggregates, payload).result(
            timeout=60
        )

    assert (index, seed, len(bins), len(smooths)) == (0, 42, 20, 80)
    assert bins["status"].eq("ok").all()
    assert smooths["status"].eq("ok").all()


@requires_committed_results
def test_failed_frame_emits_explicit_status_rows(monkeypatch):
    """Represent a validated fit failure in both files rather than omitting the frame."""
    calls = 0

    def fail_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return pd.DataFrame(), pd.DataFrame(), "fit_failed"
        return _fake_source(*args, **kwargs)

    monkeypatch.setattr(source_script, "martingale_source", fail_first)

    bins, smooth = _build_martingale_source_tables(
        _analysis_frames(),
        n_boot=_TEST_MARTINGALE.n_boot,
    )

    assert (bins["status"] == "fit_failed").sum() == 20
    assert (smooth["status"] == "fit_failed").sum() == 80
    assert len(bins) == len(declared_frame_keys()) * 20
    assert len(smooth) == len(declared_frame_keys()) * 80
    failed_bins = bins.loc[bins["status"].eq("fit_failed")]
    failed_smooth = smooth.loc[smooth["status"].eq("fit_failed")]
    assert list(failed_bins.columns[5:]) == MARTINGALE_BIN_COLUMNS
    assert list(failed_smooth.columns[5:]) == MARTINGALE_SMOOTH_COLUMNS
    assert failed_bins[MARTINGALE_BIN_COLUMNS[:7]].isna().all().all()
    assert failed_smooth[MARTINGALE_SMOOTH_COLUMNS[:4]].isna().all().all()
    assert failed_smooth["center_definition"].eq(CENTER_DEFINITION).all()
    assert failed_smooth["interval_definition"].eq(INTERVAL_DEFINITION).all()
    assert failed_smooth["bootstrap_conditioning"].eq(BOOTSTRAP_CONDITIONING).all()
    assert not failed_smooth["cox_refit_per_bootstrap"].any()
    assert failed_smooth["lowess_fraction"].eq(LOWESS_FRACTION).all()
    assert failed_smooth["lowess_robust_iterations"].eq(LOWESS_ROBUST_ITERATIONS).all()
    assert failed_smooth["lowess_delta_fraction"].eq(LOWESS_DELTA_FRACTION).all()
    assert failed_smooth["lowess_delta_basis"].eq(LOWESS_DELTA_BASIS).all()
    assert failed_bins["failure_reason"].eq("cox_fit_or_residual_failure").all()
    assert failed_smooth["failure_reason"].eq("cox_fit_or_residual_failure").all()
    validated_bins, validated_smooths = validate_martingale_sources(bins, smooth)
    assert validated_bins.shape == (len(declared_frame_keys()) * 20, 18)
    assert validated_smooths.shape == (len(declared_frame_keys()) * 80, 23)


_MESA_PANEL = "edf9_mesa_proteome_t2d_organage_conventional_martingale"
_REPOSITORY_PANEL = "edf9_nhanes_iii_kdm_martingale"


def _committed_panel(stem: str):
    """Return one committed atomic ED9 panel's bins, smooths and frame key."""
    from hrgaming.figures.atomic_data import atomic_role_columns, read_atomic_figure_payload
    from hrgaming.paths import FIGURE_DATA

    path = FIGURE_DATA / "extended_data_figure_9" / f"{stem}.csv"
    frames = read_atomic_figure_payload(path, roles=atomic_role_columns(stem))
    bins, smooths = frames["bins"], frames["smooths"]
    return bins, smooths, (bins["dataset"].iat[0], bins["clock"].iat[0])


@pytest.mark.parametrize("stem", [_MESA_PANEL, _REPOSITORY_PANEL])
@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"bootstrap_interval_min": 5.0, "bootstrap_interval_max": 95.0}, "interval_definition"),
        ({"grid_probability_min": 0.10, "grid_probability_max": 0.90}, "lowess_delta_basis"),
        ({"bootstrap_interval_max": 97.50001}, "interval_definition"),
        ({"bootstrap_interval_min": 2.4999999}, "interval_definition"),
        ({"grid_probability_max": 0.9800001}, "lowess_delta_basis"),
        ({"grid_probability_min": 0.0200000001}, "lowess_delta_basis"),
    ],
)
@requires_committed_results
def test_published_rows_must_declare_the_effective_interval_and_grid(stem, changes, field):
    """Rows built under a 2.5-97.5% band and a 2-98% grid fail under another configuration."""
    bins, smooths, frame_key = _committed_panel(stem)
    validate_martingale_panel_sources(bins, smooths, _TEST_MARTINGALE, frame_key=frame_key)
    with pytest.raises(ValueError, match=f"{field} must match"):
        validate_martingale_panel_sources(
            bins, smooths, replace(_TEST_MARTINGALE, **changes), frame_key=frame_key
        )


def test_declared_labels_follow_the_configuration():
    """The band and grid labels restate the configured percentiles."""
    assert interval_definition(_TEST_MARTINGALE) == "pointwise_pair_bootstrap_percentile_2.5_97.5"
    assert lowess_delta_basis(_TEST_MARTINGALE) == "central_plotting_grid_span_2_98_percentile"
    other = replace(_TEST_MARTINGALE, grid_probability_min=0.07, bootstrap_interval_max=95.0)
    assert lowess_delta_basis(other) == "central_plotting_grid_span_7_98_percentile"
    assert interval_definition(other) == "pointwise_pair_bootstrap_percentile_2.5_95"


@requires_committed_results
def test_external_bins_below_the_provider_floor_fail():
    """The check refuses a MESA bin of five participants because the provider's floor is eleven."""
    bins, smooths, frame_key = _committed_panel(_MESA_PANEL)
    validate_martingale_panel_sources(bins, smooths, _TEST_MARTINGALE, frame_key=frame_key)
    moved = int(bins.at[0, "n_bin"]) - 5
    bins.loc[0, "n_bin"] = 5
    bins.loc[1, "n_bin"] = int(bins.at[1, "n_bin"]) + moved
    with pytest.raises(ValueError, match="at least 11"):
        validate_martingale_panel_sources(bins, smooths, _TEST_MARTINGALE, frame_key=frame_key)


def _shift(factor: float = 1.0, offset: float = 0.0):
    def change(smooths):
        smooths["x_grid"] = smooths["x_grid"] * factor + offset
        return smooths

    return change


def _infinite_center(smooths):
    smooths.loc[3, "center"] = np.inf
    smooths.loc[3, "high"] = np.inf
    return smooths


@pytest.mark.parametrize("stem", [_MESA_PANEL, _REPOSITORY_PANEL])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_shift(offset=100.0), "score support|configured score quantiles"),
        (_shift(factor=0.1), "configured score quantiles"),
        (_shift(offset=0.5), "configured score quantiles"),
        (_infinite_center, "finite"),
    ],
)
@requires_committed_results
def test_the_smooth_grid_must_match_its_own_bins(stem, change, message):
    """A shifted, rescaled or non-finite grid fails against the bins of the same frame."""
    bins, smooths, frame_key = _committed_panel(stem)
    with pytest.raises(ValueError, match=message):
        validate_martingale_panel_sources(
            bins, change(smooths.copy()), _TEST_MARTINGALE, frame_key=frame_key
        )


def _committed_sources():
    """Concatenate every committed atomic ED9 panel into the two all-frame tables."""
    from hrgaming.figures.atomic_data import atomic_role_columns, read_atomic_figure_payload
    from hrgaming.paths import FIGURE_DATA

    bins, smooths = [], []
    for path in sorted((FIGURE_DATA / "extended_data_figure_9").glob("edf9_*.csv")):
        frames = read_atomic_figure_payload(path, roles=atomic_role_columns(path.stem))
        bins.append(frames["bins"])
        smooths.append(frames["smooths"])
    return pd.concat(bins, ignore_index=True), pd.concat(smooths, ignore_index=True)


@requires_committed_results
def test_all_frame_sources_bind_bootstrap_count_and_repository_seeds():
    """Every frame states the configured n_boot; in-repository frame k has seed 42 + k."""
    bins, smooths = _committed_sources()
    _validate_martingale_sources(bins, smooths, _TEST_MARTINGALE)
    first = bins["dataset"].eq("GSE224218") & bins["clock"].eq("altumage")
    seeded = bins.copy()
    seeded.loc[first, "seed"] = seeded.loc[first, "seed"] + 100
    seeded_smooths = smooths.copy()
    seeded_smooths.loc[
        smooths["dataset"].eq("GSE224218") & smooths["clock"].eq("altumage"), "seed"
    ] += 100
    with pytest.raises(ValueError, match="seed other than its declared"):
        _validate_martingale_sources(seeded, seeded_smooths, _TEST_MARTINGALE)
    with pytest.raises(ValueError, match="bootstrap count"):
        _validate_martingale_sources(
            bins.assign(n_boot=100), smooths.assign(n_boot=100), _TEST_MARTINGALE
        )


# Exact quantile bounds and declared seeds.


def _grid_from(smooths, start=None, stop=None):
    grid = smooths["x_grid"].to_numpy(float)
    start = grid[0] if start is None else start
    stop = grid[-1] if stop is None else stop
    return smooths.assign(x_grid=np.linspace(start, stop, len(grid)))


@pytest.mark.parametrize("end", ["start", "stop"])
@requires_committed_results
def test_grid_ends_outside_the_published_score_range_fail(end):
    """No quantile lies below the smallest score or above the largest one."""
    bins, smooths, frame_key = _committed_panel(_REPOSITORY_PANEL)
    validate_martingale_panel_sources(bins, smooths, _TEST_MARTINGALE, frame_key=frame_key)
    outside = (
        {"start": float(bins["z_min"].min()) - 0.01}
        if end == "start"
        else {"stop": float(bins["z_max"].max()) + 0.01}
    )
    with pytest.raises(ValueError, match=r"score support|configured score quantiles"):
        validate_martingale_panel_sources(
            bins, _grid_from(smooths, **outside), _TEST_MARTINGALE, frame_key=frame_key
        )
    from hrgaming.figures.extended_data_figure_9.data import _check_grid_against_bins

    with pytest.raises(ValueError, match="configured score quantiles"):
        _check_grid_against_bins(bins, _grid_from(smooths, **outside), _TEST_MARTINGALE)


@pytest.mark.parametrize("start", [-3.0, -2.36])
@requires_committed_results
def test_the_reviewers_mesa_grid_starts_are_refused(start):
    """MESA T2D conventional (withheld bounds) cannot start at -3 or -2.36.

    Worked by hand, the 2% quantile's lower rank is 59 of 2,976, in the first bin
    (148 scores, mean -1.80683), so at least 60 of its scores lie at or below the start.
    With standardized scores the frame's within-bin sum of squares is n minus the bins'
    share, 25.68. A start at -2.36 forces at least 60 * 0.5532**2 * 148 / 88 = 30.88 in the
    first bin alone; -3 forces more still.
    """
    bins, smooths, frame_key = _committed_panel(_MESA_PANEL)
    with pytest.raises(ValueError, match="configured score quantiles"):
        validate_martingale_panel_sources(
            bins, _grid_from(smooths, start=start), _TEST_MARTINGALE, frame_key=frame_key
        )


@requires_committed_results
def test_score_extremes_are_refused_when_the_configured_quantiles_cannot_coincide():
    """Under a 25th-75th percentile grid, the bins show those quantiles differ."""
    from hrgaming.figures.extended_data_figure_9.data import _check_grid_against_bins

    bins, smooths, _ = _committed_panel(_REPOSITORY_PANEL)
    extremes = _grid_from(smooths, start=bins["z_min"].min(), stop=bins["z_max"].max())
    quartiles = replace(_TEST_MARTINGALE, grid_probability_min=0.25, grid_probability_max=0.75)
    with pytest.raises(ValueError, match="configured score quantiles"):
        _check_grid_against_bins(bins, extremes, quartiles, withheld=False)


@pytest.mark.parametrize("stem", [_MESA_PANEL, _REPOSITORY_PANEL])
@requires_committed_results
def test_a_panel_must_report_its_declared_seed(stem):
    """The panel check binds the seed to base_seed + k in-repository and the provider's for MESA."""
    bins, smooths, frame_key = _committed_panel(stem)
    validate_martingale_panel_sources(bins, smooths, _TEST_MARTINGALE, frame_key=frame_key)
    with pytest.raises(ValueError, match="seed other than its declared"):
        validate_martingale_panel_sources(
            bins.assign(seed=9999), smooths.assign(seed=9999), _TEST_MARTINGALE, frame_key=frame_key
        )


@requires_committed_results
def test_all_frame_sources_check_the_provider_seed():
    """The first MESA frame's provider seed is 42; a reported 9999 fails."""
    bins, smooths = _committed_sources()
    frame = ("MESA_PROTEOME_T2D", "organage_conventional")
    in_frame = bins["dataset"].eq(frame[0]) & bins["clock"].eq(frame[1])
    in_smooth = smooths["dataset"].eq(frame[0]) & smooths["clock"].eq(frame[1])
    assert set(bins.loc[in_frame, "seed"]) == {42}
    bins.loc[in_frame, "seed"] = 9999
    smooths.loc[in_smooth, "seed"] = 9999
    with pytest.raises(ValueError, match="seed other than its declared 42"):
        _validate_martingale_sources(bins, smooths, _TEST_MARTINGALE)


def test_declared_provider_seeds_cover_exactly_the_delivered_frames(tmp_path):
    """The seed schedule names each external frame once; a missing frame fails the load."""
    from hrgaming.external_frames import load_external_deliveries
    from hrgaming.paths import ROOT

    text = (ROOT / "config/external_frames.yaml").read_text()
    path = tmp_path / "external_frames.yaml"
    path.write_text(text.replace(", pasta_reg: 53}", "}"))
    with pytest.raises(ValueError, match="martingale_seeds must name exactly"):
        load_external_deliveries(path)
