"""GEO DNAm phenotype and beta-matrix builders on committed miniature fixtures.

The series-matrix fixtures are public GEO excerpts of at most five samples per
cohort, sliced from the deposited files with every ``!Sample_*`` row intact.
"""

from __future__ import annotations

import gzip
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _data_scoring_support import log_arguments, record_acquisition

from hrgaming import geo_cohorts
from hrgaming.acquisition import MANIFEST_NAME
from hrgaming.configuration import load_dataset_schema, validate_frame
from hrgaming.datasets import load_pheno_file

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests/fixtures/geo"


def _matrices(dataset: str, directory: str | None = None) -> list[Path]:
    return sorted((FIXTURES / (directory or dataset)).glob("*series_matrix.txt.gz"))


def _expected(rows: list[tuple], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=pd.Index(columns))
    frame["sex"] = frame["sex"].astype("string")
    for column in columns:
        if column not in {"gsm", "sex"}:
            frame[column] = frame[column].astype(float)
    return frame


OS_PFS = ["gsm", "age", "sex", "OS_time", "OS_event", "PFS_time", "PFS_event"]


@pytest.mark.parametrize(
    ("dataset", "rows", "columns"),
    [
        pytest.param(
            "GSE224218",
            [
                ("GSM7017582", 67, "male", 110, 1, 56, 1),
                ("GSM7017583", 22, "female", 181, 0, 91, 0),
                ("GSM7017639", 24, "female", 35, 0, 35, 0),
                ("GSM7017641", 21, "male", 57, 0, 22, 1),
            ],
            OS_PFS,
            id="GSE224218_platforms_combined_and_misaligned_characteristics_read",
        ),
        pytest.param(
            "GSE279950",
            [
                ("GSM8584005", 27.6112251882272, "male", 3052, 1, 2267, 1),
                ("GSM8584006", 22.8966461327858, "female", 2211, 1, 1946, 1),
                ("GSM8584007", 29.7850787132101, "male", 916, 1, 596, 1),
            ],
            ["gsm", "age", "sex", "NTFS_time", "NTFS_event", "RANOPFS_time", "RANOPFS_event"],
            id="GSE279950_days_and_fractional_age_kept",
        ),
        pytest.param(
            "GSE240704",
            [
                ("GSM7707652", 46, "male", 7, 0, 6, 0),
                ("GSM7707694", 45, "male", 24, 1, 15, 1),
                ("GSM7707890", 50, "male", 9, 0, np.nan, np.nan),
            ],
            OS_PFS,
            id="GSE240704_numeric_sex_and_not_applicable_event",
        ),
    ],
)
def test_phenotype_is_built_from_the_deposited_characteristics(dataset, rows, columns):
    """Each cohort's series matrices give its declared phenotype table exactly."""
    frame = geo_cohorts.build_phenotype(dataset, _matrices(dataset))

    pd.testing.assert_frame_equal(frame, _expected(rows, columns))


def test_cohort_without_deposited_sex_yields_all_missing_sex(tmp_path):
    """A series matrix without sex yields an all-missing string sex column."""
    (source,) = _matrices("GSE279950")
    text = gzip.decompress(source.read_bytes()).decode("utf-8")
    assert '"Sex: ' in text
    matrix = tmp_path / source.name
    matrix.write_bytes(gzip.compress(text.replace('"Sex: ', '"Handedness: ').encode("utf-8")))

    frame = geo_cohorts.build_phenotype("GSE279950", [matrix])

    assert frame["sex"].dtype == "string"
    assert frame["sex"].isna().all()
    assert frame["gsm"].tolist() == ["GSM8584005", "GSM8584006", "GSM8584007"]


def _rewrite_characteristic(source: Path, target: Path, old: str, new: str) -> Path:
    text = gzip.decompress(source.read_bytes()).decode("utf-8")
    assert old in text
    target.write_bytes(gzip.compress(text.replace(old, new, 1).encode("utf-8")))
    return target


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        pytest.param('"Sex: F"', '"Sex: X"', r"GSE279950.*sex.*'X'", id="unknown_sex_code"),
        pytest.param(
            '"ntfsstatus: 1"', '"ntfsstatus: 2"', r"GSE279950.*ntfsstatus", id="event_code_2"
        ),
    ],
)
def test_undeclared_characteristic_code_fails_instead_of_guessing(tmp_path, old, new, match):
    """A sex or event value outside the declared codes fails rather than being guessed."""
    (source,) = _matrices("GSE279950")
    changed = _rewrite_characteristic(source, tmp_path / source.name, old, new)
    with pytest.raises(ValueError, match=match):
        geo_cohorts.build_phenotype("GSE279950", [changed])


def test_duplicate_sample_across_matrices_fails():
    """A GSM present in two series matrices fails."""
    (matrix,) = _matrices("GSE279950")
    with pytest.raises(ValueError, match="duplicate"):
        geo_cohorts.build_phenotype("GSE279950", [matrix, matrix])


def test_unknown_dataset_is_rejected():
    """Only declared GEO cohorts can be built."""
    with pytest.raises(KeyError, match="GSE1"):
        geo_cohorts.build_phenotype("GSE1", _matrices("GSE279950"))


@pytest.mark.parametrize("dataset", sorted(geo_cohorts.GEO_COHORTS))
def test_phenotype_validates_against_its_schema_after_a_csv_round_trip(dataset, tmp_path):
    """The written file reloads through Stage 04's reader with the declared types."""
    frame = geo_cohorts.build_phenotype(dataset, _matrices(dataset))
    path = tmp_path / f"{dataset}_pheno.csv"
    geo_cohorts.write_phenotype(frame, path)

    reloaded = load_pheno_file(path, dataset)
    schema_path = ROOT / f"config/schemas/{dataset}.schema.yaml"
    if dataset in {"GSE279950", "GSE240704"}:
        schema_path = FIXTURES / dataset / f"{dataset}.schema.yaml"
    schema = load_dataset_schema(schema_path)
    declared = {field.name: field for field in schema.fields}
    assert ["gsm", *reloaded.columns] == list(frame.columns)
    for column in frame.columns:
        assert column in declared, column
    assert declared["sex"].categories == ("female", "male")
    assert declared["sex"].nullable
    cohort = geo_cohorts.GEO_COHORTS[dataset]
    for endpoint in cohort.endpoints:
        assert declared[f"{endpoint.name}_time"].unit == endpoint.time_unit
    assert reloaded["sex"].dtype == "string"
    joined = reloaded.reset_index()
    for name in declared:
        if name not in joined:
            joined[name] = 1.0
    joined.attrs["units"] = {field.name: field.unit for field in schema.fields if field.unit}
    assert validate_frame(joined, schema).violations == ()


def _write_matrix(path: Path, header: list[str], rows: list[list[str]], sep: str) -> None:
    lines = [sep.join(header), *(sep.join(row) for row in rows)]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))


def _raw_dir(tmp_path: Path, dataset: str) -> Path:
    raw = tmp_path / dataset
    raw.mkdir()
    for matrix in _matrices(dataset):
        (raw / matrix.name).write_bytes(matrix.read_bytes())
    return raw


def _build_betas(dataset: str, raw: Path) -> pd.DataFrame:
    return geo_cohorts.build_beta_matrix(
        dataset,
        sorted(raw.glob("*series_matrix.txt.gz")),
        raw / geo_cohorts.BETA_SOURCES[dataset].file_name,
    )


def _write_gse279950(raw: Path, columns: list[str], values: list[str]) -> None:
    _write_matrix(
        raw / "GSE279950_MPT_tabProcessed_PBADY.csv.gz",
        ["ID_REF", *columns],
        [["cg01", *values]],
        ",",
    )


def _write_gse240704(raw: Path, numbers: list[int]) -> None:
    header = ["ID_REF"]
    for number in numbers:
        header += [f"SAMPLE {number}", "Detection Pval"]
    row = ["cg01"]
    for number in numbers:
        row += [str(number / 1000), "0.0"]
    _write_matrix(raw / "GSE240704_Matrix_normalized.txt.gz", header, [row], "\t")


def test_gse224218_betas_map_sentrix_columns_and_drop_detection_p_values(tmp_path):
    """Array-barcode columns map to GSMs and detection p-value columns are dropped."""
    raw = _raw_dir(tmp_path, "GSE224218")
    header = ["ID_REF"]
    for sentrix in (
        "203755070086_R04C01",
        "9406922009_R02C01",
        "203866300058_R01C01",
        "3999002065_R01C01",
    ):
        header += [f"{sentrix}.betavalue", f"{sentrix}.pvalue"]
    _write_matrix(
        raw / "GSE224218_processed_data.txt.gz",
        header,
        [
            ["cg01", "0.1", "0", "0.2", "0.01", "0.5", "0", "0.6", "0"],
            ["cg02", "0.3", "0", "", "0", "0.7", "0", "0.8", "0"],
        ],
        "\t",
    )

    betas = _build_betas("GSE224218", raw)

    expected = pd.DataFrame(
        [[0.5, 0.7], [0.1, 0.3], [0.2, np.nan], [0.6, 0.8]],
        index=pd.Index(["GSM7017582", "GSM7017583", "GSM7017639", "GSM7017641"], name="gsm"),
        columns=pd.Index(["cg01", "cg02"], name="cpg"),
    )
    pd.testing.assert_frame_equal(betas, expected)


def test_gse279950_betas_map_title_suffixes(tmp_path):
    """P<n>_<n> sample codes map through the GSM title suffix."""
    raw = _raw_dir(tmp_path, "GSE279950")
    _write_matrix(
        raw / "GSE279950_MPT_tabProcessed_PBADY.csv.gz",
        [
            '"ID_REF"',
            '"P670_002"',
            '"P670_002 Detection Pval"',
            '"P670_001"',
            '"P670_001 Detection Pval"',
            '"P670_003"',
            '"P670_003 Detection Pval"',
        ],
        [['"cg01"', "0.5", "0", "0.25", "0", "0.75", "0"]],
        ",",
    )

    betas = _build_betas("GSE279950", raw)

    assert betas.index.tolist() == ["GSM8584005", "GSM8584006", "GSM8584007"]
    assert betas["cg01"].tolist() == [0.25, 0.5, 0.75]


def test_gse279950_lettered_sample_code_maps_to_its_exact_title(tmp_path):
    """A repeat code such as ``P670_036Bis`` maps only to the title ending in it."""
    raw = _raw_dir(tmp_path, "GSE279950")
    (matrix,) = raw.glob("*series_matrix.txt.gz")
    _rewrite_characteristic(matrix, matrix, "LGG_P670_003", "LGG_P670_003Bis")
    _write_gse279950(raw, ["P670_003Bis", "P670_001", "P670_002"], ["0.5", "0.25", "0.1"])

    betas = _build_betas("GSE279950", raw)

    assert betas.index.tolist() == ["GSM8584005", "GSM8584006", "GSM8584007"]
    assert betas["cg01"].tolist() == [0.25, 0.1, 0.5]


def test_gse240704_betas_map_sample_numbers_to_title_numbers(tmp_path):
    """SAMPLE n maps to the GSM whose title ends in #n."""
    raw = _raw_dir(tmp_path, "GSE240704")
    _write_gse240704(raw, [44, 2, 240])

    betas = _build_betas("GSE240704", raw)

    assert betas.index.tolist() == ["GSM7707652", "GSM7707694", "GSM7707890"]
    assert betas["cg01"].tolist() == [0.002, 0.044, 0.24]


@pytest.mark.parametrize(
    ("title", "match"),
    [
        pytest.param(None, r"GSMs without a beta column: \['GSM7707890'\]", id="sample_number_gap"),
        pytest.param("UKE_BCN_KGU #44", "sample key 44 names two GSMs", id="duplicate_title"),
        pytest.param(
            "UKE_BCN_KGU extra",
            r"GSMs without a title_number sample key: \['GSM7707890'\]",
            id="title_without_number",
        ),
    ],
)
def test_gse240704_sample_numbers_must_map_one_to_one(tmp_path, title, match):
    """Every GSM title ends in a unique #n and every SAMPLE n column is present."""
    raw = _raw_dir(tmp_path, "GSE240704")
    if title is not None:
        (matrix,) = raw.glob("*series_matrix.txt.gz")
        _rewrite_characteristic(matrix, matrix, "UKE_BCN_KGU #240", title)
    _write_gse240704(raw, [44, 2])
    with pytest.raises(ValueError, match=match):
        _build_betas("GSE240704", raw)


@pytest.mark.parametrize(
    ("columns", "values", "match"),
    [
        pytest.param(
            ["P670_001", "P670_002", "P670_003", "P999_001"],
            ["0.5", "0.4", "0.3", "0.2"],
            "P999_001",
            id="column_without_a_gsm",
        ),
        pytest.param(
            ["P670_001", "P670_002", "P670_003"],
            ["1.5", "0.4", "0.3"],
            r"\[0, 1\]",
            id="beta_above_one",
        ),
    ],
)
def test_beta_matrix_rejects_unmapped_columns_and_values_outside_unit_interval(
    tmp_path, columns, values, match
):
    """A beta column without a GSM, or a beta outside [0, 1], fails instead of being dropped."""
    raw = _raw_dir(tmp_path, "GSE279950")
    _write_gse279950(raw, columns, values)
    with pytest.raises(ValueError, match=match):
        _build_betas("GSE279950", raw)


@pytest.mark.parametrize(
    ("key", "dataset"),
    [
        ('"age_at_diagnosis: ', "GSE279950"),
        ('"ntfstime_days: ', "GSE279950"),
        ('"ntfsstatus: ', "GSE279950"),
    ],
)
def test_absent_required_characteristic_fails(key, dataset, tmp_path):
    """An age, time, or event key absent from every matrix fails; only sex may be absent."""
    (source,) = _matrices(dataset)
    text = gzip.decompress(source.read_bytes()).decode("utf-8")
    lines = [line for line in text.splitlines() if key not in line]
    assert len(lines) == len(text.splitlines()) - 1
    changed = tmp_path / source.name
    changed.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8")))
    with pytest.raises(ValueError, match=f"{dataset}: required characteristics are absent"):
        geo_cohorts.build_phenotype(dataset, [changed])


def test_beta_writer_rejects_a_changed_round_trip(tmp_path, monkeypatch):
    """The Parquet round trip is checked for CpGs and values, not only shape."""
    betas = pd.DataFrame(
        [[0.1, 0.2]],
        index=pd.Index(["GSM1"], name="gsm"),
        columns=pd.Index(["cg01", "cg02"], name="cpg"),
    )
    real_reader = geo_cohorts.read_beta_matrix

    def shifted(path):
        return real_reader(path) + 0.01

    monkeypatch.setattr(geo_cohorts, "read_beta_matrix", shifted)
    with pytest.raises(ValueError, match="round trip changed"):
        geo_cohorts.write_beta_matrix(betas, tmp_path / "betas.parquet")
    assert not (tmp_path / "betas.parquet").exists()


def test_beta_parquet_round_trips_samples_by_cpg(tmp_path):
    """The CpG-by-sample Parquet file reads back as the same samples-by-CpG frame."""
    betas = pd.DataFrame(
        [[0.1, np.nan], [0.2, 0.4]],
        index=pd.Index(["GSM2", "GSM1"], name="sample"),
        columns=pd.Index(["cg02", "cg01"], name="cpg"),
    )
    path = tmp_path / "betas.parquet"

    geo_cohorts.write_beta_matrix(betas, path)

    pd.testing.assert_frame_equal(geo_cohorts.read_beta_matrix(path), betas)
    assert [path.name for path in tmp_path.iterdir()] == ["betas.parquet"]


def _cli(command: str, manifest: Path, output: Path, log: Path) -> list[str]:
    return [
        command,
        "--dataset",
        "GSE279950",
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        *log_arguments(log),
    ]


def test_phenotype_cli_writes_the_processed_file(tmp_path):
    """The rule entry point writes the processed phenotype from manifest-verified inputs."""
    raw = _raw_dir(tmp_path, "GSE279950")
    manifest = record_acquisition(raw.glob("*series_matrix.txt.gz"), raw / MANIFEST_NAME)
    output = tmp_path / "GSE279950_pheno.csv"

    geo_cohorts.main(_cli("phenotype", manifest, output, tmp_path / "log.txt"))

    written = pd.read_csv(output)
    assert written.columns.tolist() == [
        "gsm",
        "age",
        "sex",
        "NTFS_time",
        "NTFS_event",
        "RANOPFS_time",
        "RANOPFS_event",
    ]
    assert written["sex"].tolist() == ["male", "female", "male"]


@pytest.mark.skipif(
    os.environ.get("HRGAMING_RUN_SESAME_SMOKE") != "1",
    reason="opt-in: needs Docker, the hrgaming-r image, and ExperimentHub access",
)
def test_sesame_script_publishes_parquet_the_python_reader_accepts(tmp_path):
    """Run the R stage on sesameData's two bundled IDAT pairs inside the R image."""
    image = os.environ.get("IMAGE_TAG", "hrgaming-r:latest")
    work = ["docker", "run", "--rm", "-v", f"{ROOT}:/work", "-w", "/work"]
    for cache in ("ExperimentHub", "AnnotationHub"):
        (ROOT / ".cache" / cache).mkdir(parents=True, exist_ok=True)
    idats = tmp_path / "idats"
    idats.mkdir()
    subprocess.run(
        [
            *work[:3],
            "-v",
            f"{idats}:/out",
            image,
            "bash",
            "-c",
            'cp "$(Rscript -e \'cat(system.file("extdata", package="sesameData"))\')"'
            "/4207113116_*.idat /out/",
        ],
        check=True,
    )
    # The bundled pair is HM27; production caches only the 450K and EPIC references.
    subprocess.run(
        [
            *work,
            image,
            "Rscript",
            "-e",
            'sesameData::sesameDataCache(c("HM27.address", "KYCG.HM27.Mask.20220123"))',
        ],
        check=True,
    )
    raw = tmp_path / "raw/GSE1"
    raw.mkdir(parents=True)
    archive = raw / "GSE1_RAW.tar"
    with tarfile.open(archive, "w") as handle:
        for letter, gsm in (("A", "GSM1"), ("B", "GSM2")):
            for channel in ("Grn", "Red"):
                member = tmp_path / f"{gsm}_4207113116_{letter}_{channel}.idat.gz"
                member.write_bytes(
                    gzip.compress((idats / f"4207113116_{letter}_{channel}.idat").read_bytes())
                )
                handle.add(member, arcname=member.name)
    record_acquisition([archive], raw / MANIFEST_NAME)
    (tmp_path / "out").mkdir()

    subprocess.run(
        [
            *work[:3],
            "-v",
            f"{tmp_path}:/e2e",
            *work[3:],
            image,
            "Rscript",
            "scripts/01_data/preprocess_idats_sesame.R",
            "--dataset",
            "GSE1",
            "--manifest",
            "/e2e/raw/GSE1/acquisition_manifest.json",
            "--output",
            "/e2e/out/betas.parquet",
            "--log",
            "/e2e/out/log.txt",
        ],
        check=True,
    )

    betas = geo_cohorts.read_beta_matrix(tmp_path / "out/betas.parquet")
    assert betas.index.tolist() == ["GSM1", "GSM2"]
    assert betas.shape[1] > 20_000
    assert list(betas.columns) == sorted(betas.columns)
    finite = betas.to_numpy()[np.isfinite(betas.to_numpy())]
    assert 0.0 <= finite.min() and finite.max() <= 1.0
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "betas.parquet",
        "log.txt",
    ]


def test_betas_cli_builds_from_manifest_verified_files_only(tmp_path):
    """The rule entry point reads the manifest's matrices, not whatever else is in the folder."""
    raw = _raw_dir(tmp_path, "GSE279950")
    _write_gse279950(raw, ["P670_001", "P670_002", "P670_003"], ["0.1", "0.2", "0.3"])
    manifest = record_acquisition(sorted(raw.iterdir()), raw / MANIFEST_NAME)
    # An unrecorded extra series matrix would add a GSM without a beta column.
    extra, _ = _matrices("GSE224218")
    (raw / "GSE279950-GPL0_series_matrix.txt.gz").write_bytes(extra.read_bytes())
    output = tmp_path / "interim/betas.parquet"
    # The log sits outside the output directory, so the builder itself must create it.
    assert not output.parent.exists()

    geo_cohorts.main(_cli("betas", manifest, output, tmp_path / "log.txt"))

    betas = geo_cohorts.read_beta_matrix(output)
    assert betas.index.tolist() == ["GSM8584005", "GSM8584006", "GSM8584007"]
    assert betas["cg01"].tolist() == [0.1, 0.2, 0.3]
