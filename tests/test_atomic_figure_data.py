"""Panel-owned figure data preserves source marks and unavailable states."""

# ruff: noqa: D103

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pandas as pd
import pytest
from conftest import requires_committed_results
from figure_fixtures import dose_sources, intervals, martingale_sources, ph_source

from hrgaming.analysis_frames import declared_frame_keys, declared_frame_modalities
from hrgaming.configuration import load_analysis
from hrgaming.figures.atomic_data import (
    atomic_figure_path,
    load_atomic_part_inputs,
    read_atomic_figure_payload,
    serialize_atomic_figure_payloads,
)
from hrgaming.figures.common.registry import publication_part_registry
from hrgaming.figures.extended_data_figure_9.data import ED9_BIN_COLUMNS, ED9_SMOOTH_COLUMNS
from hrgaming.paths import FIGURE_DATA

_ANALYSIS = load_analysis()
_REGISTRY = publication_part_registry()


def _payload(key: str, sources: dict[str, pd.DataFrame], root: Path) -> tuple[Path, bytes]:
    payloads = serialize_atomic_figure_payloads(
        sources, {key: _REGISTRY[key]}, analysis=_ANALYSIS, root=root
    )
    assert len(payloads) == 1
    return next(iter(payloads.items()))


def test_dose_payload_has_only_declared_method_and_modality_rows(tmp_path: Path) -> None:
    detail, summary = dose_sources()
    key = "edf2_monotone_dnam_dose_hr"
    path, payload = _payload(
        key,
        {
            "extended_data_figure_2_dose_detail.csv": detail,
            "extended_data_figure_2_dose_summary.csv": summary,
        },
        tmp_path,
    )
    assert path == tmp_path / "extended_data_figure_2/edf2_monotone_dnam_dose_hr.csv"
    decoded = read_atomic_figure_payload(
        payload,
        roles={"dose_detail": tuple(detail.columns), "dose_summary": tuple(summary.columns)},
    )
    expected_frames = sum(value == "dnam" for value in declared_frame_modalities().values())
    assert len(decoded["dose_detail"]) == expected_frames * len(_ANALYSIS.sweeps.log1p_doses)
    assert len(decoded["dose_summary"]) == len(_ANALYSIS.sweeps.log1p_doses)
    for rows in decoded.values():
        assert set(rows.method) == {"monotone"}
        assert set(rows.modality) == {"dnam"}
    assert len(pd.read_csv(io.BytesIO(payload))) == sum(map(len, decoded.values()))
    assert (
        _payload(
            key,
            {
                "extended_data_figure_2_dose_detail.csv": detail,
                "extended_data_figure_2_dose_summary.csv": summary,
            },
            tmp_path,
        )[1]
        == payload
    )


def test_interval_payload_retains_failed_state_without_other_cohorts(tmp_path: Path) -> None:
    source = intervals()
    failed_row = (
        source.dataset.eq("NHANES_III")
        & source.clock.eq("phenoage")
        & source.score_state.eq("monotone")
    )
    source.loc[failed_row, ["HR", "CI_low", "CI_high", "p"]] = float("nan")
    source.loc[failed_row, "fit_status"] = "fit_failed"
    source.loc[failed_row, "fit_error"] = "deliberate_fixture_failure"
    key = "edf7_nhanes_iii_clock_intervals"
    path, payload = _payload(key, {"extended_data_figure_7_intervals.csv": source}, tmp_path)
    rows = pd.read_csv(io.BytesIO(payload))
    assert path == atomic_figure_path(_REGISTRY[key], root=tmp_path)
    assert set(rows.dataset) == {"NHANES_III"}
    assert len(rows) == 3 * sum(dataset == "NHANES_III" for dataset, _ in declared_frame_keys())
    failed = rows.loc[rows.fit_status.eq("fit_failed")]
    assert len(failed) == 1
    assert failed.iloc[0].fit_error == "deliberate_fixture_failure"
    assert pd.isna(failed.iloc[0].HR)


def test_ph_payload_retains_global_normalization_and_only_one_modality(tmp_path: Path) -> None:
    source = ph_source()
    source.loc[source.modality.eq("bloodchem"), "ph_p"] = 1e-8
    # Preserve full-family BH adjustment after changing the test fixture's p values.
    from statsmodels.stats.multitest import multipletests

    source["q_p"] = multipletests(source.ph_p.to_numpy(), method="fdr_bh")[1]
    _, payload = _payload(
        "edf8_dnam_ph_matrix", {"extended_data_figure_8_ph.csv": source}, tmp_path
    )
    rows = pd.read_csv(io.BytesIO(payload))
    assert set(rows.modality) == {"dnam"}
    assert rows.normalization_zero_floor.eq(1e-9).all()
    assert len(rows) == 3 * sum(value == "dnam" for value in declared_frame_modalities().values())


@requires_committed_results
def test_martingale_payload_preserves_both_grains_and_bootstrap_metadata(tmp_path: Path) -> None:
    bins, smooths = martingale_sources()
    key = "edf9_nhanes_iii_phenoage_martingale"
    path, payload = _payload(
        key,
        {
            "extended_data_figure_9_martingale_bins.csv": bins,
            "extended_data_figure_9_martingale_smooths.csv": smooths,
        },
        tmp_path,
    )
    decoded = read_atomic_figure_payload(
        payload, roles={"bins": ED9_BIN_COLUMNS, "smooths": ED9_SMOOTH_COLUMNS}
    )
    assert path.name == "edf9_nhanes_iii_phenoage_martingale.csv"
    assert len(decoded["bins"]) == _ANALYSIS.martingale.n_bins
    assert len(decoded["smooths"]) == _ANALYSIS.martingale.x_grid_size
    for rows in decoded.values():
        assert set(rows.dataset) == {"NHANES_III"}
        assert set(rows.clock) == {"phenoage"}
        assert set(rows.n_boot) == {_ANALYSIS.martingale.n_boot}
        assert set(rows.seed) == set(
            bins.loc[bins.dataset.eq("NHANES_III") & bins.clock.eq("phenoage"), "seed"]
        )


def _copy_atomic(key: str, root: Path) -> Path:
    spec = _REGISTRY[key]
    source = atomic_figure_path(spec, root=FIGURE_DATA)
    destination = atomic_figure_path(spec, root=root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return destination


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("edf7_gse224218_clock_intervals", "HR"),
        ("edf4_dnam_hr_pvalue_matrix", "hr"),
    ],
)
@requires_committed_results
def test_atomic_weak_fit_keeps_finite_mark_and_rejects_missing_value(
    tmp_path: Path, key: str, field: str
) -> None:
    path = _copy_atomic(key, tmp_path)
    frame = pd.read_csv(path)
    selected = frame.score_state.eq("monotone")
    if "estimator" in frame:
        selected &= frame.estimator.eq("standard")
    row = frame.index[selected][0]
    frame.loc[row, "fit_status"] = "weakly_identified"
    frame.to_csv(path, index=False)

    decoded = load_atomic_part_inputs(key, path, analysis=_ANALYSIS)
    role = "intervals" if key.startswith("edf7_") else "matrix"
    assert decoded[role].loc[row, "fit_status"] == "weakly_identified"
    assert pd.notna(decoded[role].loc[row, field])

    frame.loc[row, field] = float("nan")
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"estimates|numeric values"):
        load_atomic_part_inputs(key, path, analysis=_ANALYSIS)
