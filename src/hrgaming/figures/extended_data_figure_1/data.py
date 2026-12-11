"""Re-export the Extended Data Figure 2 validators, with the dose validator under its ED1 name."""

from hrgaming.figures.extended_data_figure_2.data import *  # noqa: F403
from hrgaming.figures.extended_data_figure_2.data import (
    validate_extended_data_2_dose_sources as validate_extended_data_1_dose_sources,  # noqa: F401
)
