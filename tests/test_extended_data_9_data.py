"""Strict paired-source contracts for Extended Data Figure 9."""

import math
from functools import partial

import numpy as np
import pytest
from conftest import requires_committed_results
from figure_fixtures import martingale_sources, with_failed_first_martingale_frame

from hrgaming.analysis_frames import declared_frame_keys
from hrgaming.configuration import load_analysis
from hrgaming.figures.extended_data_figure_9.data import (
    validate_martingale_sources as _validate_martingale_sources,
)
from hrgaming.figures.extended_data_figure_9.panels import _ARM_RESIDUAL_EXTENTS

validate_martingale_sources = partial(
    _validate_martingale_sources, config=load_analysis().martingale
)


@pytest.fixture()
def sources():
    """Load independent paired-source copies for mutation tests."""
    return martingale_sources()


@requires_committed_results
def test_validate_martingale_sources_returns_exact_canonical_inventory(sources):
    """Freeze the declared-frame, 20-bin and 80-grid publication source contract."""
    bins, smooths = validate_martingale_sources(*sources)
    assert bins.shape == (len(declared_frame_keys()) * 20, 18)
    assert smooths.shape == (len(declared_frame_keys()) * 80, 23)
    assert (
        tuple(bins[["dataset", "clock"]].drop_duplicates().itertuples(index=False, name=None))
        == declared_frame_keys()
    )
    assert (
        tuple(smooths[["dataset", "clock"]].drop_duplicates().itertuples(index=False, name=None))
        == declared_frame_keys()
    )
    assert bins.groupby(["dataset", "clock"], sort=False).size().eq(20).all()
    assert smooths.groupby(["dataset", "clock"], sort=False).size().eq(80).all()
    for dataset, count in (("TCGA-SKCM", 7), ("TCGA-NORMAL", 4)):
        tcga_bins = bins.loc[bins.dataset.eq(dataset)]
        tcga_smooths = smooths.loc[smooths.dataset.eq(dataset)]
        assert tcga_bins[["dataset", "clock"]].drop_duplicates().shape[0] == count
        assert tcga_smooths[["dataset", "clock"]].drop_duplicates().shape[0] == count
        assert len(tcga_bins) == count * 20
        assert len(tcga_smooths) == count * 80
    assert (
        bins.groupby(["dataset", "clock"], sort=False)["bin_index"]
        .apply(lambda values: np.array_equal(values.to_numpy(), np.arange(1, 21)))
        .all()
    )
    assert (
        smooths.groupby(["dataset", "clock"], sort=False)["x_grid"]
        .apply(lambda values: (np.diff(values.to_numpy(float)) > 0).all())
        .all()
    )


@requires_committed_results
def test_validate_martingale_sources_accepts_exact_failed_sentinel_blocks(sources):
    """Keep one non-estimable fit explicit without changing either exact table shape."""
    bins, smooths = with_failed_first_martingale_frame(*sources)
    validated_bins, validated_smooths = validate_martingale_sources(bins, smooths)
    assert validated_bins.shape == (len(declared_frame_keys()) * 20, 18)
    assert validated_smooths.shape == (len(declared_frame_keys()) * 80, 23)
    assert validated_bins.status.value_counts().to_dict() == {
        "ok": (len(declared_frame_keys()) - 1) * 20,
        "fit_failed": 20,
    }
    assert validated_smooths.status.value_counts().to_dict() == {
        "ok": (len(declared_frame_keys()) - 1) * 80,
        "fit_failed": 80,
    }


@requires_committed_results
def test_bin_weighting_is_load_bearing_in_the_moment_identities(sources):
    """Check that the fixture's n_bin weighting changes the result.

    If bins were exactly equal-sized, an unweighted mean-of-means would agree with the
    weighted one, and the headline identity would pass for the wrong reason. Every
    frame's unweighted mean-of-means must therefore sit well above the module's 1e-10
    tolerance, so that replacing the n_bin weights with a flat 1/20 is a detectable
    mutation. The real source clears this by six orders of magnitude (the smallest
    frame reaches 1.7e-4).
    """
    bins, _ = sources
    unweighted = bins.groupby(["dataset", "clock"])["z_mean"].mean().abs()
    assert (unweighted > 1e-6).all()


@pytest.mark.parametrize(
    "dataset,clock", [("TCGA-SKCM", "grimage2"), ("TCGA-NORMAL", "tage_mortality")]
)
@requires_committed_results
def test_each_tcga_cohort_requires_its_own_shared_patient_mask(sources, dataset, clock):
    """Paired roles may agree yet still corrupt one clock's cohort population."""
    bins, smooths = sources
    for frame in (bins, smooths):
        frame.loc[frame.dataset.eq(dataset) & frame.clock.eq(clock), "n_events"] += 1
    with pytest.raises(ValueError, match="share one patient and event count"):
        validate_martingale_sources(bins, smooths)


@requires_committed_results
def test_declared_arm_rulers_are_the_outward_rounded_extent_of_the_committed_sources(sources):
    """Each arm's residual ruler is recomputed from every one of its committed frames.

    The extent is the union of bin mean +/- SE, smooth band, smooth centre and 0 over the
    arm's frames, rounded outward to 0.001. A ruler tighter than its evidence would make
    the renderer fail, and a looser one would waste the arm's shared y range.
    """
    bins, smooths = sources
    observed = {}
    for (dataset, modality), arm_bins in bins.groupby(["dataset", "modality"], sort=False):
        arm_smooths = smooths.loc[smooths.dataset.eq(dataset) & smooths.modality.eq(modality)]
        values = np.concatenate(
            (
                arm_bins.residual_mean - arm_bins.residual_se,
                arm_bins.residual_mean + arm_bins.residual_se,
                arm_smooths.low,
                arm_smooths.high,
                arm_smooths.center,
                [0.0],
            )
        )
        observed[(dataset, modality)] = (
            math.floor(round(values.min() * 1000, 6)) / 1000,
            math.ceil(round(values.max() * 1000, 6)) / 1000,
        )
    assert observed == dict(_ARM_RESIDUAL_EXTENTS)
