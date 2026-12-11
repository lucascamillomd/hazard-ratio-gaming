"""TCGA-SKCM SeSAMe level-3 beta parsing and matrix assembly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from hrgaming.tcga_skcm.dnam import build_beta_matrix, parse_450k_betas

FIXTURES = Path(__file__).parent / "fixtures" / "tcga_skcm" / "dnam"


def _selected(sample_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": sample_ids,
            "dnam_file_id": [f"file-{sample_id}" for sample_id in sample_ids],
            "dnam_file_name": [
                f"{sample_id}.methylation_array.sesame.level3betas.txt" for sample_id in sample_ids
            ],
        }
    )


def _copy_fixtures(destination: Path) -> None:
    for source in FIXTURES.iterdir():
        (destination / source.name).write_bytes(source.read_bytes())


def test_parser_reads_numeric_betas_and_exact_na() -> None:
    """Official numeric betas parse as floats and the exact NA token stays missing."""
    parsed = parse_450k_betas(FIXTURES / "sample-a.methylation_array.sesame.level3betas.txt")
    assert parsed.index.tolist() == ["cg00000001", "cg00000002", "cg00000003"]
    assert parsed.iloc[0] == pytest.approx(0.1)
    assert pd.isna(parsed.iloc[1])


def test_parser_validates_then_excludes_declared_non_cpg_450k_probes(tmp_path: Path) -> None:
    """450K chromosome, SNP, and control probes do not enter the CpG matrix."""
    path = tmp_path / "mixed-probes.txt"
    path.write_text(
        "cg00000001\t0.1\nch.1.101940785F\t0.2\nrs9839873\t0.3\nctl_1234567890\tNA\n",
        encoding="utf-8",
    )

    parsed = parse_450k_betas(path)

    assert parsed.index.tolist() == ["cg00000001"]
    assert parsed.tolist() == [pytest.approx(0.1)]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        pytest.param("cg00000001\tNaN\n", r"missing token.*NA", id="undeclared_missing_token"),
        pytest.param("cg00000001\t-0.01\n", r"beta.*\[0, 1\]", id="below_zero"),
        pytest.param("cg00000001\t1.01\n", r"beta.*\[0, 1\]", id="above_one"),
        pytest.param("cg00000001\tinf\n", r"beta.*\[0, 1\]", id="nonfinite"),
        pytest.param("Composite Element\tBeta Value\n", "CpG probe", id="header_row"),
        pytest.param("cg00000001\t0.1\textra\n", "exactly two", id="three_columns"),
        pytest.param("cg00000001\t0.1\ncg00000001\t0.2\n", "duplicate CpG", id="duplicate_cpg"),
        pytest.param("rs00000001\t0.1\n", "CpG probe", id="only_non_cpg_probes"),
    ],
)
def test_parser_rejects_malformed_level3_files(tmp_path: Path, content: str, match: str) -> None:
    """Each row must hold two columns, no header, a unique probe and a beta in [0, 1] or NA."""
    path = tmp_path / "invalid.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        parse_450k_betas(path)


def test_builder_preserves_selected_order_and_sorts_cpgs(tmp_path: Path) -> None:
    """Matrix order is deterministic and missing betas stay missing."""
    _copy_fixtures(tmp_path)
    selected = _selected(["sample-b", "sample-a"])
    matrix = build_beta_matrix(selected, tmp_path)

    assert matrix.index.tolist() == ["sample-b", "sample-a"]
    assert matrix.columns.tolist() == ["cg00000001", "cg00000002", "cg00000003"]
    assert matrix.index.name == "sample_id"
    assert int(matrix.loc["sample-a"].isna().sum()) == 1


def test_builder_rejects_duplicate_samples_missing_files_and_cpg_drift(
    tmp_path: Path,
) -> None:
    """Ambiguous selected sources and incompatible CpG inventories fail closed."""
    _copy_fixtures(tmp_path)
    with pytest.raises(ValueError, match="duplicate sample_id"):
        build_beta_matrix(_selected(["sample-a", "sample-a"]), tmp_path)

    (tmp_path / "sample-b.methylation_array.sesame.level3betas.txt").unlink()
    with pytest.raises(ValueError, match="missing"):
        build_beta_matrix(_selected(["sample-a", "sample-b"]), tmp_path)

    _copy_fixtures(tmp_path)
    drift = tmp_path / "sample-b.methylation_array.sesame.level3betas.txt"
    drift.write_text(drift.read_text().replace("cg00000002\t0.8\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="CpG inventory drift"):
        build_beta_matrix(_selected(["sample-a", "sample-b"]), tmp_path)


def test_beta_matrix_has_no_clock_coverage_dependency(tmp_path: Path) -> None:
    """The level-3 beta build runs with the model-pin module and torch unimportable."""
    _copy_fixtures(tmp_path)
    _selected(["sample-a", "sample-b"]).to_csv(tmp_path / "selected.csv", index=False)
    code = (
        "import sys\n"
        "sys.modules['hrgaming.scoring.models'] = None\n"
        "sys.modules['torch'] = None\n"
        "import pandas as pd\n"
        "from pathlib import Path\n"
        "from hrgaming.tcga_skcm.build import build_betas\n"
        "from hrgaming.tcga_skcm.dnam import build_beta_matrix\n"
        "raw = Path(sys.argv[1])\n"
        "selected = pd.read_csv(raw / 'selected.csv', dtype='string')\n"
        "print(build_beta_matrix(selected, raw).shape)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "(2, 3)"
