"""Immutable GDC file-to-biospecimen records for TCGA-NORMAL."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TcgaNormalFileRecord:
    """One frozen file/sample relationship, following the GdcFileRecord pattern."""

    file_id: str
    file_name: str
    md5sum: str
    file_size: int
    case_id: str
    submitter_id: str
    sample_id: str
    sample_type: str
    project_id: str


@dataclass(frozen=True)
class TcgaNormalManifest:
    """Validated release metadata and outcome-blind normal-tissue file inventory."""

    schema_version: int
    gdc_release: str
    gdc_api_base: str
    query_time_utc: str
    records: tuple[TcgaNormalFileRecord, ...]
