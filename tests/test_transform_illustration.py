"""The transform diagram reads a complete, validated quantitative source."""

import pytest

from hrgaming.configuration import load_analysis
from hrgaming.figures.main_figure_2.illustration import (
    transform_illustration_data,
    validate_illustration_source,
)


@pytest.fixture(scope="module")
def illustration():
    """Build the configured illustration once for source-integrity checks."""
    analysis = load_analysis()
    source = transform_illustration_data(
        config=analysis.robust_hr, illustration=analysis.figure_illustration
    )
    return analysis, source


def test_illustration_round_trip_has_actual_curves_and_highlighted_inversion(illustration):
    """Every subject's fitted curve and the highlighted inverse are retained."""
    analysis, source = illustration
    validated = validate_illustration_source(
        source, config=analysis.robust_hr, illustration=analysis.figure_illustration
    )
    assert validated.equals(source)
    assert validated is not source
    assert source.record_type.eq("quantile").sum() == 39 * 39
    assert source.record_type.eq("inversion_knot").any()
