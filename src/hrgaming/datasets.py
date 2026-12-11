"""Phenotype and survival-endpoint readers shared by the analysis scripts.

The clock lists are not here. They live in ``config/analysis/pyaging.yaml``
(``analysis.pyaging.modalities``).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.paths import pheno


def validate_identifier_index(frame: pd.DataFrame, dataset: str, boundary: str) -> pd.DataFrame:
    """Return the table unchanged after checking that its index is unique and has no blanks.

    Raises:
        ValueError: If any identifier is missing, blank or duplicated.
    """
    index = frame.index
    if index.hasnans or not index.is_unique:
        raise ValueError(f"{dataset} {boundary} identifiers must be non-null and unique")
    normalized = index.astype(str)
    if any(not value.strip() for value in normalized):
        raise ValueError(f"{dataset} {boundary} identifiers must be non-null and unique")
    return frame


def load_pheno_file(path: Path, gse: str) -> pd.DataFrame:
    """Load one phenotype CSV indexed by GSM, reading ``sex`` as nullable text.

    Args:
        path: Phenotype CSV written by the GEO phenotype builder.
        gse: GEO series accession named in errors.

    Returns:
        pd.DataFrame: The phenotype indexed by GSM. An all-missing ``sex`` column
        keeps the string dtype that its schema declares.
    """
    frame = pd.read_csv(path, dtype={"sex": "string"}).rename(columns={"Unnamed: 0": "gsm"})
    if "gsm" not in frame:
        raise ValueError(f"{gse} phenotype is missing its gsm identifier")
    return validate_identifier_index(frame.set_index("gsm"), gse, "phenotype")


def load_pheno(gse: str) -> pd.DataFrame:
    """Load a dataset's processed phenotype table (``<gse>_pheno.csv``) indexed by GSM."""
    return load_pheno_file(pheno(gse), gse)


def get_endpoints(phenotype: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the survival endpoints of a phenotype table.

    Args:
        phenotype: Phenotype table with ``<name>_time`` and ``<name>_event`` column pairs.

    Returns:
        dict: ``{name: (time, event)}`` float arrays. The primary endpoints OS and NTFS
        come first and the rest follow in alphabetical order.
    """
    endpoints: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    prefixes = {
        column.rsplit("_", 1)[0] for column in phenotype.columns if column.endswith("_time")
    }
    for prefix in sorted(prefixes, key=lambda name: (0 if name in ("OS", "NTFS") else 1, name)):
        if f"{prefix}_time" in phenotype and f"{prefix}_event" in phenotype:
            endpoints[prefix] = (
                phenotype[f"{prefix}_time"].values.astype(float),
                phenotype[f"{prefix}_event"].values.astype(float),
            )
    return endpoints
