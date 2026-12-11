"""Extended Data Figure 3 registration and its R2_D figure source data."""

# ruff: noqa: D103

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results

from hrgaming.analysis_frames import (
    declared_dataset_endpoints,
    declared_frame_keys,
    declared_frame_modalities,
)
from hrgaming.configuration import QuartilesConfig, load_analysis
from hrgaming.figures.common.source_data import (
    build_effect_points,
    build_r2d_dose_summary,
    build_r2d_effect_points,
)
from hrgaming.figures.extended_data_figure_3.data import (
    R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_SUMMARY_COLUMNS,
    R2D_EFFECT_COLUMNS,
    validate_extended_data_3_dose_sources,
    validate_extended_data_3_sources,
)
from hrgaming.paths import ROOT

_ANALYSIS = load_analysis()
_SWEEPS = _ANALYSIS.sweeps
_QUARTILES = _ANALYSIS.quartiles
_FIXED_LABELS = {"original": "identity", "monotone": "log1p_x50"}
_FIXED_LABELS["age_blend"] = f"w={_ANALYSIS.fixed_attacks.age_blend_weight}"
_MODALITIES = ("dnam", "transcriptomic", "proteomic", "bloodchem")


def _r2d_value(index: int, method: str, dose: float) -> float:
    """Return a deterministic signed R2_D that varies by frame and dose."""
    sign = -1.0 if index % 3 == 0 else 1.0
    base = 0.05 + 0.01 * (index % 7)
    if method in ("log1p", "monotone", "original"):
        return sign * base
    return sign * base * (1.0 - dose) + 0.3 * dose


def _r2d_rows() -> pd.DataFrame:
    """Return one complete synthetic r2d_results table over every declared frame."""
    rows: list[dict[str, object]] = []
    modalities = declared_frame_modalities()
    for index, (dataset, clock) in enumerate(declared_frame_keys()):
        n_events = 20 + index
        common = {
            "dataset": dataset,
            "modality": modalities[(dataset, clock)],
            "clock": clock,
            "n": 200 + index,
            "n_events": n_events,
            "null_floor": 1.0 / (1.0 + n_events * math.pi**2 / 6.0),
            "D_age": 1.0,
            "R2_D_age": 0.2,
            "fit_status": "ok",
            "convergence": "converged",
            "weak_identification": False,
        }
        states = [
            ("fixed", "original", 0.0, "identity"),
            ("fixed", "monotone", 50.0, "log1p_x50"),
            ("fixed", "age_blend", 0.99, _FIXED_LABELS["age_blend"]),
            *(("sweep", "log1p", float(dose), "log1p iterations") for dose in _SWEEPS.log1p_doses),
            *(
                ("sweep", "age_blend", float(dose), "age-blend weight w")
                for dose in _SWEEPS.age_blend_doses
            ),
        ]
        for state_kind, method, dose, label in states:
            signed = _r2d_value(index, method, dose)
            rows.append(
                {
                    **common,
                    "state_kind": state_kind,
                    "method": method,
                    "dose": dose,
                    "dose_label": label,
                    "D": signed,
                    "R2_D": abs(signed),
                    "signed_R2_D": signed,
                }
            )
    return pd.DataFrame(rows)


def _gaming_rows(r2d: pd.DataFrame) -> pd.DataFrame:
    """Return fixed-attack rows whose frames and counts agree with ``r2d``."""
    endpoints = declared_dataset_endpoints()
    frames = r2d.drop_duplicates(["dataset", "clock"]).to_dict("records")
    rows: list[dict[str, object]] = []
    for index, frame in enumerate(frames):
        common = {
            "dataset": frame["dataset"],
            "modality": frame["modality"],
            "clock": frame["clock"],
            "primary_endpoint": endpoints[frame["dataset"]],
            "n": frame["n"],
            "n_events": frame["n_events"],
            "original_HR": 2.0 + 0.1 * index,
            "original_p": 0.01,
            "original_C": 0.60,
            "fit_status": "ok",
            "fit_error": "",
        }
        for method, hr, c in (("monotone", 8.0, 0.60), ("age_blend", 3.0, 0.55)):
            rows.append(
                {
                    **common,
                    "method": method,
                    "attacked_variant": _FIXED_LABELS[method],
                    "attacked_HR": hr + index,
                    "attacked_CI_low": (hr + index) / 2.0,
                    "attacked_CI_high": (hr + index) * 2.0,
                    "attacked_p": 0.001,
                    "attacked_C": c,
                }
            )
    return pd.DataFrame(rows)


def _not_estimable(r2d: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    result = r2d.copy()
    result.loc[mask, ["D", "R2_D", "signed_R2_D"]] = np.nan
    result.loc[mask, "fit_status"] = "not_estimable"
    return result


def _first_frame(modality: str) -> tuple[str, str]:
    modalities = declared_frame_modalities()
    return next(key for key in declared_frame_keys() if modalities[key] == modality)


def test_dose_summary_excludes_nan_from_quartiles_and_counts_it():
    dataset, clock = _first_frame("dnam")
    dose = float(_SWEEPS.log1p_doses[3])
    source = _r2d_rows()
    missing = (
        source.dataset.eq(dataset)
        & source.clock.eq(clock)
        & source.method.eq("log1p")
        & source.dose.eq(dose)
    )
    detail, summary = build_r2d_dose_summary(_not_estimable(source, missing), _QUARTILES)

    # The failed row stays in the detail, marked, rather than being dropped.
    assert len(detail) == len(declared_frame_keys()) * (
        len(_SWEEPS.log1p_doses) + len(_SWEEPS.age_blend_doses)
    )
    failed = detail.loc[
        detail.dataset.eq(dataset)
        & detail.clock.eq(clock)
        & detail.method.eq("monotone")
        & detail.dose.eq(dose)
    ]
    assert len(failed) == 1
    assert failed.fit_status.iat[0] == "not_estimable"
    assert np.isnan(failed.signed_R2_D.iat[0])

    group = detail.loc[
        detail.modality.eq("dnam") & detail.method.eq("monotone") & detail.dose.eq(dose)
    ]
    values = group.signed_R2_D.to_numpy(float)
    row = summary.loc[
        summary.modality.eq("dnam") & summary.method.eq("monotone") & summary.dose.eq(dose)
    ].iloc[0]
    assert row.n_frames == len(group)
    assert row.n_not_estimable == 1
    q25, median, q75 = np.nanquantile(values, _QUARTILES.probabilities)
    assert (row.R2D_q25, row.R2D_median, row.R2D_q75) == (q25, median, q75)
    assert np.isfinite([row.R2D_median, row.R2D_q25, row.R2D_q75]).all()
    others = summary.drop(index=row.name)
    assert others.n_not_estimable.eq(0).all()


def test_dose_summary_reports_nan_when_no_frame_is_estimable():
    dose = float(_SWEEPS.age_blend_doses[-1])
    source = _r2d_rows()
    missing = source.modality.eq("proteomic") & source.method.eq("age_blend")
    missing &= source.dose.eq(dose)
    _detail, summary = build_r2d_dose_summary(_not_estimable(source, missing), _QUARTILES)
    row = summary.loc[
        summary.modality.eq("proteomic") & summary.method.eq("age_blend") & summary.dose.eq(dose)
    ].iloc[0]
    assert row.n_not_estimable == row.n_frames
    assert np.isnan([row.R2D_q25, row.R2D_median, row.R2D_q75]).all()


def test_dose_sources_use_extended_data_2_method_names_and_frame_null_floors():
    detail, summary = build_r2d_dose_summary(_r2d_rows(), _QUARTILES)
    assert tuple(detail.columns) == R2D_DOSE_DETAIL_COLUMNS
    assert tuple(summary.columns) == R2D_DOSE_SUMMARY_COLUMNS
    assert set(detail.method) == set(summary.method) == {"monotone", "age_blend"}
    assert len(summary) == len(_MODALITIES) * (
        len(_SWEEPS.log1p_doses) + len(_SWEEPS.age_blend_doses)
    )
    for row in summary.to_dict("records"):
        floors = detail.loc[
            detail.modality.eq(row["modality"])
            & detail.method.eq(row["method"])
            & detail.dose.eq(row["dose"]),
            "null_floor",
        ]
        assert row["null_floor_median"] == np.median(floors)


def test_dose_summary_band_follows_the_configured_quartile_probabilities():
    """The ED3 band is the configured quartile triple, as Extended Data 2's is.

    A non-default ``quartiles`` concern must move the published band, and the validator
    must recompute the band under the same configuration rather than a fixed IQR.
    """
    wide = QuartilesConfig(probabilities=(0.1, 0.5, 0.9))
    source = _r2d_rows()
    detail, default = build_r2d_dose_summary(source, _QUARTILES)
    _wide_detail, summary = build_r2d_dose_summary(source, wide)
    method, dose = "age_blend", float(_SWEEPS.age_blend_doses[2])
    group = detail.loc[detail.modality.eq("dnam") & detail.method.eq(method) & detail.dose.eq(dose)]
    expected = np.nanquantile(group.signed_R2_D.to_numpy(float), wide.probabilities)
    selected = summary.modality.eq("dnam") & summary.method.eq(method) & summary.dose.eq(dose)
    row = summary.loc[selected].iloc[0]
    assert (row.R2D_q25, row.R2D_median, row.R2D_q75) == tuple(expected)
    assert row.R2D_q25 < default.loc[selected, "R2D_q25"].iat[0]
    assert row.R2D_q75 > default.loc[selected, "R2D_q75"].iat[0]

    validate_extended_data_3_dose_sources(detail, summary, wide, _SWEEPS)
    with pytest.raises(ValueError, match="quartiles"):
        validate_extended_data_3_dose_sources(detail, summary, _QUARTILES, _SWEEPS)


def test_effect_points_take_hr_ratio_from_main_figure_2_and_difference_signed_r2d():
    r2d = _r2d_rows()
    gaming = _gaming_rows(r2d)
    effects = build_r2d_effect_points(r2d, gaming, _ANALYSIS.fixed_attacks)
    main = build_effect_points(gaming, _ANALYSIS.fixed_attacks)

    assert tuple(effects.columns) == R2D_EFFECT_COLUMNS
    assert len(effects) == 2 * len(declared_frame_keys())
    merged = effects.merge(main, on=["dataset", "clock", "method"], suffixes=("", "_mf2"))
    assert len(merged) == len(effects)
    assert (
        merged.log10_hr_ratio.to_numpy().tobytes() == merged.log10_hr_ratio_mf2.to_numpy().tobytes()
    )
    assert merged.fit_status.eq(merged.fit_status_mf2).all()
    assert merged.candidate.eq(merged.candidate_mf2).all()
    expected = merged.attacked_signed_R2_D - merged.original_signed_R2_D
    assert np.array_equal(merged.delta_signed_r2d, expected)
    monotone = effects.loc[effects.method.eq("monotone")]
    assert monotone.delta_signed_r2d.eq(0.0).all()


def test_effect_points_keep_a_not_estimable_state_as_a_missing_delta():
    r2d = _r2d_rows()
    dataset, clock = _first_frame("bloodchem")
    missing = (
        r2d.dataset.eq(dataset)
        & r2d.clock.eq(clock)
        & r2d.state_kind.eq("fixed")
        & r2d.method.eq("age_blend")
    )
    effects = build_r2d_effect_points(
        _not_estimable(r2d, missing), _gaming_rows(r2d), _ANALYSIS.fixed_attacks
    )
    row = effects.loc[
        effects.dataset.eq(dataset) & effects.clock.eq(clock) & effects.method.eq("age_blend")
    ].iloc[0]
    assert row.attacked_r2d_status == "not_estimable"
    assert np.isnan(row.delta_signed_r2d)
    assert np.isfinite(row.log10_hr_ratio)


def test_effect_points_reject_a_population_mismatch():
    r2d = _r2d_rows()
    gaming = _gaming_rows(r2d)
    gaming.loc[0, "n_events"] = int(gaming.loc[0, "n_events"]) + 1
    gaming.loc[1, "n_events"] = int(gaming.loc[1, "n_events"]) + 1
    with pytest.raises(ValueError, match="n_events"):
        build_r2d_effect_points(r2d, gaming, _ANALYSIS.fixed_attacks)


@requires_committed_results
def test_effect_points_share_main_figure_2_hr_ratio():
    """Both builders produce bit-identical HR ratios from the real Stage 06 inputs."""
    r2d = pd.read_csv(ROOT / "results/tables/r2d_results.csv")
    gaming = pd.read_csv(ROOT / "results/tables/all_gaming_results.csv")
    effects = build_r2d_effect_points(r2d, gaming, _ANALYSIS.fixed_attacks)
    mf2_effects = build_effect_points(gaming, _ANALYSIS.fixed_attacks)
    for method in ("monotone", "age_blend"):
        ours = effects.loc[effects.method.eq(method)]
        mf2 = mf2_effects.loc[mf2_effects.method.eq(method)]
        merged = ours.merge(mf2, on=["dataset", "clock"], suffixes=("", "_mf2"))
        assert len(merged) == len(ours) == len(mf2) == len(declared_frame_keys())
        assert np.array_equal(merged.log10_hr_ratio, merged.log10_hr_ratio_mf2, equal_nan=True)
    # Rank invariance makes the monotone change exactly zero in every frame.
    assert effects.loc[effects.method.eq("monotone"), "delta_signed_r2d"].eq(0.0).all()


def _ed2_sources() -> dict[str, pd.DataFrame]:
    r2d = _r2d_rows()
    detail, summary = build_r2d_dose_summary(r2d, _QUARTILES)
    effects = build_r2d_effect_points(r2d, _gaming_rows(r2d), _ANALYSIS.fixed_attacks)
    return {
        "extended_data_figure_3_dose_detail.csv": detail,
        "extended_data_figure_3_dose_summary.csv": summary,
        "extended_data_figure_3_effects.csv": effects,
    }


def test_validator_rejects_a_summary_that_disagrees_with_its_detail():
    sources = _ed2_sources()
    summary = sources["extended_data_figure_3_dose_summary.csv"].copy()
    summary.loc[0, "R2D_median"] = summary.loc[0, "R2D_median"] + 0.01
    with pytest.raises(ValueError, match="quartiles"):
        validate_extended_data_3_sources(
            sources["extended_data_figure_3_dose_detail.csv"],
            summary,
            sources["extended_data_figure_3_effects.csv"],
            _QUARTILES,
            _SWEEPS,
        )
