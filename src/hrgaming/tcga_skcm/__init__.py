"""Public contracts for the paired TCGA-SKCM multi-omics cohort."""

from hrgaming.tcga_skcm.contracts import (
    GdcFileRecord,
    TcgaAnalysisConfig,
    TcgaManifest,
)
from hrgaming.tcga_skcm.manifest import load_tcga_manifest

__all__ = [
    "GdcFileRecord",
    "TcgaAnalysisConfig",
    "TcgaManifest",
    "load_tcga_manifest",
]
