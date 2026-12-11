"""Strict paired TCGA-SKCM STAR Counts matrix contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hrgaming.tcga_skcm.build import selected_assay_files
from hrgaming.tcga_skcm.manifest import load_tcga_manifest
from hrgaming.tcga_skcm.rna import (
    build_rna_count_matrix,
    parse_star_counts,
)

FIXTURES = Path(__file__).parent / "fixtures" / "tcga_skcm" / "rna"
MANIFEST_FIXTURE = Path(__file__).parent / "fixtures" / "tcga_skcm" / "manifest.json"
FIXTURE_STAR = FIXTURES / "sample-b.rna_seq.augmented_star_gene_counts.tsv"


def _selected(sample_ids: list[str]) -> pd.DataFrame:
    """Build the narrow selected-ledger projection needed for RNA assembly."""
    return pd.DataFrame(
        {
            "sample_id": sample_ids,
            "rna_file_id": [f"file-{sample_id}" for sample_id in sample_ids],
            "rna_file_name": [
                f"{sample_id}.rna_seq.augmented_star_gene_counts.tsv" for sample_id in sample_ids
            ],
        }
    )


def _copy_fixtures(destination: Path) -> None:
    for source in FIXTURES.glob("*.tsv"):
        (destination / source.name).write_bytes(source.read_bytes())


def test_star_parser_uses_unstranded_and_strips_versions() -> None:
    """The STAR parser retains raw unstranded counts under stable Ensembl IDs."""
    counts = parse_star_counts(FIXTURE_STAR)

    assert counts.index.tolist() == ["ENSG000001", "ENSG000002"]
    assert counts.tolist() == [13, 7]


def _par_y_star(tmp_path: Path, par_y_count: int) -> Path:
    path = tmp_path / f"par-y-{par_y_count}.rna_seq.augmented_star_gene_counts.tsv"
    path.write_text(
        "# gene-model: GENCODE v36\n"
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\t"
        "tpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded\n"
        "ENSG00000002586.20\tCD99\tprotein_coding\t13\t6\t7\t1.3\t2.6\t3.9\n"
        f"ENSG00000002586.20_PAR_Y\tCD99\tprotein_coding\t{par_y_count}\t0\t0\t0\t0\t0\n",
        encoding="utf-8",
    )
    return path


def test_star_parser_folds_zero_par_y_rows_and_rejects_counted_ones(tmp_path: Path) -> None:
    """GENCODE PAR_Y rows, which STAR counts as zero, fold into their X ID; a count fails."""
    counts = parse_star_counts(_par_y_star(tmp_path, 0))

    assert counts.index.tolist() == ["ENSG00000002586"]
    assert counts.tolist() == [13]
    assert counts.attrs["source_rows"] == 2
    assert counts.attrs["version_stripped_ids"] == 2
    assert counts.attrs["duplicate_version_stripped_ids"] == 1
    with pytest.raises(ValueError, match="PAR_Y"):
        parse_star_counts(_par_y_star(tmp_path, 5))


def test_duplicate_ensembl_ids_are_summed_and_samples_follow_ledger(tmp_path: Path) -> None:
    """Version collisions sum deterministically while columns preserve ledger order."""
    _copy_fixtures(tmp_path)

    matrix, report = build_rna_count_matrix(_selected(["sample-b", "sample-a"]), tmp_path)

    assert matrix.columns.tolist() == ["sample-b", "sample-a"]
    assert matrix.loc["ENSG000001", "sample-a"] == 18
    assert report.set_index("metric").loc["duplicate_version_stripped_ids", "value"] == 1


@pytest.mark.parametrize(
    ("original", "replacement", "match"),
    [
        pytest.param(
            "# gene-model: GENCODE v36",
            "# gene-model: GENCODE v35",
            "GENCODE v36",
            id="gencode_release",
        ),
        pytest.param(
            "gene_id\tgene_name\tgene_type\tunstranded",
            "gene_id\tgene_name\tgene_type\tstranded_first",
            "unstranded",
            id="no_unstranded_column",
        ),
        pytest.param(
            "ENSG000001.1\tGENE1\tprotein_coding\t13",
            "ENSG000001.1\tGENE1\tprotein_coding\t-1",
            "nonnegative integer",
            id="negative_count",
        ),
        pytest.param(
            "ENSG000001.1\tGENE1\tprotein_coding\t13",
            "ENSG000001.1\tGENE1\tprotein_coding\t1.5",
            "nonnegative integer",
            id="fractional_count",
        ),
    ],
)
def test_star_parser_rejects_metadata_or_count_contract_drift(
    tmp_path: Path, original: str, replacement: str, match: str
) -> None:
    """Wrong GENCODE metadata and nonintegral STAR counts fail before assembly."""
    content = FIXTURE_STAR.read_text(encoding="utf-8")
    assert original in content
    path = tmp_path / "invalid.tsv"
    path.write_text(content.replace(original, replacement, 1), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        parse_star_counts(path)


def test_matrix_rejects_duplicate_sample_ids_and_gene_order_drift(tmp_path: Path) -> None:
    """The paired ledger has one RNA file per sample and one common gene order."""
    _copy_fixtures(tmp_path)
    duplicate = _selected(["sample-a", "sample-a"])
    with pytest.raises(ValueError, match="duplicate sample_id"):
        build_rna_count_matrix(duplicate, tmp_path)

    drifted = (tmp_path / "sample-b.rna_seq.augmented_star_gene_counts.tsv").read_text()
    rows = drifted.splitlines()
    rows[-2], rows[-1] = rows[-1], rows[-2]
    (tmp_path / "sample-b.rna_seq.augmented_star_gene_counts.tsv").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="gene order drift"):
        build_rna_count_matrix(_selected(["sample-a", "sample-b"]), tmp_path)


@pytest.mark.parametrize(
    ("case_id", "sample_id"),
    [
        ("10000000-0000-4000-8000-000000000001", "wrong-sample"),
        ("wrong-case", "20000000-0000-4000-8000-000000000001"),
    ],
)
def test_selected_ledger_identity_mismatch_fails_before_raw_reads(
    case_id: str, sample_id: str
) -> None:
    """RNA file IDs cannot be rebound to a different selected sample or case."""
    selected = pd.DataFrame(
        {
            "case_id": [case_id],
            "sample_id": [sample_id],
            "rna_file_id": ["00000000-0000-4000-8000-000000000001"],
        }
    )

    with pytest.raises(ValueError, match="case_id/sample_id differs"):
        selected_assay_files(selected, load_tcga_manifest(MANIFEST_FIXTURE), "rna")
