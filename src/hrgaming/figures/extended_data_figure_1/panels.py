"""Re-export the Extended Data Figure 1 part specs and builder from Extended Data Figure 2."""

from hrgaming.figures.extended_data_figure_2.panels import (
    EXTENDED_DATA_1_PART_SPECS as EXTENDED_DATA_1_PART_SPECS,
)
from hrgaming.figures.extended_data_figure_2.panels import (
    build_extended_data_2_part as build_extended_data_1_part,
)

__all__ = ["EXTENDED_DATA_1_PART_SPECS", "build_extended_data_1_part"]
