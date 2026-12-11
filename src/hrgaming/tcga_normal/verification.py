"""Read-only reconciliation of the frozen TCGA-NORMAL heavy-path bundle."""

from __future__ import annotations

import io
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from hrgaming.analysis_frames import _build_tcga_normal_frames
from hrgaming.analysis_population_contract import build_population_contract
from hrgaming.configuration import EffectiveAnalysisConfig, load_analysis
from hrgaming.heavy_provenance import PYAGING_PIN_ROLE, pyaging_pin_identities, record_path
from hrgaming.io import sha256_file
from hrgaming.scoring.models import hub_offline, verify_model_pins
from hrgaming.scoring.pyaging import (
    FEATURE_FILL_COLUMNS,
    FILL_REPORT_COLUMNS,
    RANGE_REPORT_COLUMNS,
    report_paths,
    required_model_names,
)
from hrgaming.tcga_normal.acquisition import CDR_FILE_NAME, verified_normal_inputs
from hrgaming.tcga_normal.build import CohortArtifacts, build_cohort
from hrgaming.tcga_normal.manifest import load_tcga_normal_manifest
from hrgaming.tcga_normal.rna import build_rna_count_matrix, compare_with_screen
from hrgaming.tcga_skcm.rna import read_rna_counts
from hrgaming.workflow import validate_recorded_configuration

DATASET = "TCGA-NORMAL"
RAW_MANIFEST = "data/raw/TCGA-NORMAL/acquisition_manifest.json"
GDC_MANIFEST = "config/tcga_normal_manifest.json"
SELECTED = "data/processed/TCGA-NORMAL/selected_samples.csv"
PHENOTYPE = "data/processed/TCGA-NORMAL/phenotype.csv"
MATRIX = "data/interim/TCGA-NORMAL/rna_counts.parquet"
SCORES = "data/processed/TCGA-NORMAL_transcriptomic_scores.csv"
PINS = "config/pyaging_models.json"


def record_contracts() -> tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]:
    """Expected inputs, outputs and consumed settings of the four workflow rules."""
    return (
        ("01.acquire", ("tcga_normal",), (GDC_MANIFEST,), (RAW_MANIFEST,)),
        (
            "01.build_cohort",
            ("tcga_normal",),
            (RAW_MANIFEST, GDC_MANIFEST),
            tuple(f"data/processed/TCGA-NORMAL/{f.name}.csv" for f in fields(CohortArtifacts)),
        ),
        (
            "02.build_rna_counts",
            ("tcga_normal",),
            (RAW_MANIFEST, GDC_MANIFEST, SELECTED),
            (MATRIX,),
        ),
        (
            "03.score_pyaging_transcriptomic",
            ("pyaging", "tcga_normal"),
            (MATRIX, PHENOTYPE, PINS),
            tuple(p.as_posix() for p in report_paths(Path(SCORES))),
        ),
    )


def _verify_records(root: Path, analysis: EffectiveAnalysisConfig) -> tuple[Path, ...]:
    values = json.loads(analysis.canonical_json())
    clocks = analysis.pyaging.modalities["transcriptomic"]
    expected_pins = pyaging_pin_identities(root / PINS, clocks, analysis.pyaging)
    paths = []
    for stage, sections, sources, destinations in record_contracts():
        path = root / record_path(stage, DATASET)
        document = json.loads(path.read_text())
        if document.get("stage_identifier") != stage:
            raise ValueError(f"TCGA-NORMAL provenance stage differs: {path}")
        outputs = document.get("outputs", [])
        if len(outputs) != len(destinations) or {r["destination"] for r in outputs} != set(
            destinations
        ):
            raise ValueError(f"TCGA-NORMAL provenance output inventory differs: {path}")
        for row in outputs:
            if row["sha256"] != sha256_file(root / row["destination"]):
                raise ValueError(
                    f"TCGA-NORMAL output differs from provenance: {row['destination']}"
                )
        inputs = {r["identifier"]: r for r in document.get("inputs", [])}
        for source in sources:
            if source not in inputs or inputs[source]["sha256"] != sha256_file(root / source):
                raise ValueError(f"TCGA-NORMAL provenance does not bind current {source}")
        validate_recorded_configuration(
            document, current_consumed={key: values[key] for key in (*sections, "run")}
        )
        if stage.startswith("03."):
            observed = {
                key: (r["sha256"], r["size_bytes"])
                for key, r in inputs.items()
                if r.get("role") == PYAGING_PIN_ROLE
            }
            if observed != {p.identifier: (p.sha256, p.size_bytes) for p in expected_pins}:
                raise ValueError("TCGA-NORMAL scoring model pins differ from provenance")
        paths.append(path)
    return tuple(paths)


def _verify_fill_reports(root: Path, samples: list[str], clocks: tuple[str, ...]) -> None:
    _, fill_path, feature_path, range_path = report_paths(root / SCORES)
    fill = pd.read_csv(fill_path)
    feature = pd.read_csv(feature_path)
    ranges = pd.read_csv(range_path)
    for table, columns in (
        (fill, FILL_REPORT_COLUMNS),
        (feature, FEATURE_FILL_COLUMNS),
        (ranges, RANGE_REPORT_COLUMNS),
    ):
        if list(table.columns) != list(columns):
            raise ValueError("TCGA-NORMAL scoring report schema differs")
    expected = {(sample, clock) for sample in samples for clock in clocks}
    pairs = list(zip(fill["sample"], fill["clock"], strict=True))
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("TCGA-NORMAL fill report sample/clock inventory differs")
    counts = fill[["features_total", "features_filled_absent", "features_filled_median"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if (
        not np.isfinite(counts.to_numpy()).all()
        or (counts < 0).any().any()
        or (counts != counts.round()).any().any()
        or (
            counts.features_filled_absent + counts.features_filled_median > counts.features_total
        ).any()
    ):
        raise ValueError("TCGA-NORMAL fill counts are invalid")
    n = pd.to_numeric(feature.n_samples, errors="coerce")
    if (
        not set(feature.clock) <= set(clocks)
        or not np.isfinite(n).all()
        or (n != n.round()).any()
        or ((n < 1) | (n > len(samples))).any()
    ):
        raise ValueError("TCGA-NORMAL feature-fill inventory/counts are invalid")


def verify_tcga_normal_bundle(
    root: Path, analysis: EffectiveAnalysisConfig | None = None
) -> dict[str, object]:
    """Recompute the cohort and counts, check scores and reports, and authenticate heavy records.

    The check is read-only and runs no download or clock prediction. RNA reconciliation builds the
    selected counts once, so allow the RNA rule's measured memory reservation of 5,000 MB.
    """
    root = Path(root).resolve()
    analysis = load_analysis(root / "config/analysis") if analysis is None else analysis
    cfg = analysis.tcga_normal
    manifest = load_tcga_normal_manifest(root / GDC_MANIFEST)
    raw = root / "data/raw/TCGA-NORMAL"
    verified_normal_inputs(root / RAW_MANIFEST, manifest)
    expected = build_cohort(cfg, manifest, raw / CDR_FILE_NAME)
    paths = []
    for field in fields(expected):
        path = root / f"data/processed/TCGA-NORMAL/{field.name}.csv"
        observed = pd.read_csv(path)
        try:
            # Empty string audit fields round-trip through CSV as NaN.
            wanted = pd.read_csv(io.StringIO(getattr(expected, field.name).to_csv(index=False)))
            assert_frame_equal(observed, wanted, check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError(
                f"TCGA-NORMAL {field.name} differs from frozen recomputation"
            ) from error
        paths.append(path)
    counts, _ = build_rna_count_matrix(expected.selected_samples, raw)
    matrix = read_rna_counts(root / MATRIX)
    try:
        assert_frame_equal(matrix, counts.T, check_exact=True, check_names=False)
    except AssertionError as error:
        raise ValueError("TCGA-NORMAL RNA matrix differs from raw STAR counts") from error
    scores = pd.read_csv(root / SCORES, float_precision="round_trip")  # ty: ignore[no-matching-overload]
    frames = _build_tcga_normal_frames(expected.phenotype, scores, cfg, analysis.pyaging)
    clocks = analysis.pyaging.modalities["transcriptomic"]
    _verify_fill_reports(root, expected.phenotype.sample_id.tolist(), clocks)
    comparison = compare_with_screen(scores, cfg)
    if not comparison.ids_equal or not comparison.values_equal:
        raise ValueError("TCGA-NORMAL scores differ from pinned screen identity")
    with hub_offline():
        verify_model_pins(
            root / PINS,
            analysis.pyaging.revision,
            clocks=required_model_names(clocks, analysis.pyaging),
        )
    records = _verify_records(root, analysis)
    paths.extend((root / RAW_MANIFEST, root / MATRIX, *report_paths(root / SCORES), *records))
    return {
        "dataset": DATASET,
        "selected_count": len(expected.selected_samples),
        "scoring_count": len(expected.phenotype),
        "event_count": int(expected.phenotype.event.sum()),
        "population": build_population_contract(frames),
        "screen_comparison": {
            "ids_equal": comparison.ids_equal,
            "values_equal": comparison.values_equal,
            "bytes_equal": comparison.bytes_equal,
            "max_abs_diff": comparison.max_abs_diff,
        },
        "artifact_sha256": {p.relative_to(root).as_posix(): sha256_file(p) for p in paths},
    }
