"""Monotone and age-blend estimator comparisons for Extended Data Figure 6."""

from hrgaming.figures.estimator_comparison_panel import build_comparison_part, comparison_spec

EXTENDED_DATA_6_PART_SPECS = {**comparison_spec(4), **comparison_spec(5)}


def extended_data_6_part_specs():
    """Return both estimator comparison assets."""
    return EXTENDED_DATA_6_PART_SPECS


def build_extended_data_6_part(key, *, comparison, atomic=False):
    """Render one attack comparison."""
    return build_comparison_part(
        key, comparison, figure_number=4 if "monotone" in key else 5, atomic=atomic
    )
