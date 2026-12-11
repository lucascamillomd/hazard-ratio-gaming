"""Hold the reviewed declaration of the scientific publication inventory in one place.

These declarations are intentionally independent of production registries, with
one exception: the ids of pyaging-scored clocks come from the modality lists of
``config/analysis/pyaging.yaml``, the single owner of the clock contract (pinned
literally by ``test_pyaging_concern_loads_exact_clock_contract``). The cohort
assignment and the NHANES_DNAM precomputed clocks below are reviewed here. Tests
may compare production behavior with this contract, but they must not repeat its totals.
"""

from __future__ import annotations

from types import MappingProxyType

from hrgaming.configuration import repository_pyaging

_MODALITY_CLOCKS = repository_pyaging().modalities
_DNAM = _MODALITY_CLOCKS["dnam"]
_TRANSCRIPTOMIC = _MODALITY_CLOCKS["transcriptomic"]
_BLOODCHEM = _MODALITY_CLOCKS["bloodchem"]
_PROTEOMIC = _MODALITY_CLOCKS["proteomic"]
_NHANES_III = ("phenoage", "kdm")
_NHANES_DNAM = ("horvath2013", "dnamphenoage", "grimage2", "dunedinpoam")
assert set(_NHANES_III) <= set(_BLOODCHEM), "NHANES III clocks must be declared bloodchem clocks"

CLOCKS_BY_DATASET = MappingProxyType(
    {
        "GSE224218": _DNAM,
        "NHANES_DNAM": _NHANES_DNAM,
        "NHANES_III": _NHANES_III,
        "NHANES_IV": _BLOODCHEM,
        "TCGA-SKCM": _DNAM,
        "TCGA-NORMAL": _TRANSCRIPTOMIC,
        "MGH_COVID19": _PROTEOMIC,
    }
)
FRAME_KEYS = tuple(
    (dataset, clock) for dataset, clocks in CLOCKS_BY_DATASET.items() for clock in clocks
)
EXPECTED_FRAME_COUNT = len(FRAME_KEYS)
"""The in-repository frames, built from ``data/processed``."""

EXTERNAL_CLOCKS_BY_DATASET = MappingProxyType(
    {
        "MESA_PROTEOME_T2D": _PROTEOMIC,
        "MESA_PROTEOME_AF": _PROTEOMIC,
        "MESA_RNA_T2D": _TRANSCRIPTOMIC,
    }
)
"""The external frames (``config/external_frames.yaml``), held as aggregate tables only."""
PUBLICATION_FRAME_KEYS = FRAME_KEYS + tuple(
    (dataset, clock) for dataset, clocks in EXTERNAL_CLOCKS_BY_DATASET.items() for clock in clocks
)
