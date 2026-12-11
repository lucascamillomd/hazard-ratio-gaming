"""CDR barcode matching and explicit diagnosis-origin clinical eligibility."""

import numpy as np
import pandas as pd

from hrgaming.tcga_normal.selection import validate_case_identity

PHENOTYPE_COLUMNS = (
    "sample_id",
    "case_id",
    "barcode",
    "project_id",
    "age_years",
    "female",
    "time_days",
    "event",
)


def join_cdr(selected: pd.DataFrame, cdr: pd.DataFrame) -> pd.DataFrame:
    """Join clinical records, rejecting ambiguous patient identities."""
    validate_case_identity(selected)
    if selected.case_id.duplicated().any() or selected.sample_id.duplicated().any():
        raise ValueError("selected case_id and sample_id must each be unique")
    if cdr.bcr_patient_barcode.isna().any() or cdr.bcr_patient_barcode.duplicated().any():
        raise ValueError("CDR bcr_patient_barcode must be nonmissing and unique")
    return selected.merge(
        cdr,
        left_on="barcode",
        right_on="bcr_patient_barcode",
        how="left",
        validate="one_to_one",
        indicator=True,
    )


def clinical_values(joined: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Derive finite age and OS values and every failed eligibility predicate."""
    values = pd.DataFrame(index=joined.index)
    for target, source in [
        ("age_years", "age_at_initial_pathologic_diagnosis"),
        ("event", "OS"),
        ("time_days", "OS.time"),
    ]:
        numeric = pd.to_numeric(joined[source], errors="coerce")
        values[target] = numeric.where(np.isfinite(numeric))
    sex = joined.gender.astype("string").str.lower()
    values["female"] = sex.map({"male": 0, "female": 1})
    failures = {
        "no_cdr_match": joined["_merge"].ne("both"),
        "age_missing": values.age_years.isna() | values.age_years.lt(0),
        "sex_missing": ~sex.isin(["male", "female"]),
        "os_missing": ~values.event.isin([0, 1]),
        "os_time_nonpositive": values.time_days.isna() | values.time_days.le(0),
    }
    return values, failures


def resolve_cdr_endpoints(
    selected: pd.DataFrame, cdr: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible phenotype and one ledger row per failed patient/rule pair."""
    joined = join_cdr(selected, cdr)
    values, failures = clinical_values(joined)
    exclusions = pd.concat(
        [
            joined.loc[mask, ["sample_id", "case_id", "barcode", "project_id"]].assign(
                rule_code=code
            )
            for code, mask in failures.items()
        ],
        ignore_index=True,
    )
    eligible = pd.DataFrame(failures).sum(axis=1).eq(0)
    phenotype = pd.concat(
        [joined[["sample_id", "case_id", "barcode", "project_id"]], values], axis=1
    )
    phenotype = phenotype.loc[eligible, list(PHENOTYPE_COLUMNS)].reset_index(drop=True)
    phenotype = phenotype.astype({"female": int, "event": int})
    return phenotype, exclusions


def clinical_missingness(selected: pd.DataFrame, cdr: pd.DataFrame) -> pd.DataFrame:
    """Report all selected patients before any complete-case exclusion."""
    joined = join_cdr(selected, cdr)
    _, failures = clinical_values(joined)
    fields = [
        ("bcr_patient_barcode", "no_cdr_match"),
        ("age_at_initial_pathologic_diagnosis", "age_missing"),
        ("gender", "sex_missing"),
        ("OS", "os_missing"),
        ("OS.time", "os_time_nonpositive"),
        ("ajcc_pathologic_tumor_stage", None),
    ]
    return pd.DataFrame(
        [
            {
                "field": field,
                "total": len(joined),
                "missing": int(joined[field].isna().sum()),
                "invalid_or_missing": int(failures[code].sum())
                if code
                else int(joined[field].isna().sum()),
            }
            for field, code in fields
        ]
    )
