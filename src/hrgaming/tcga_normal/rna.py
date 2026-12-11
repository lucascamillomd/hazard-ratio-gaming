"""Normal-tissue STAR count assembly and the check that scores equal the pinned screen."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.configuration import TcgaNormalAnalysisConfig
from hrgaming.tcga_skcm.rna import build_rna_count_matrix as _build_rna_count_matrix
from hrgaming.tcga_skcm.rna import write_rna_counts


def build_rna_count_matrix(
    selected: pd.DataFrame, raw_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt the normal selected ledger to the shared strict STAR count builder.

    All selected samples are kept in ledger order. Scoring later selects only the eligible
    phenotype, in ascending sample UUID order.
    """
    required = ["sample_id", "file_id", "file_name"]
    if missing := sorted(set(required) - set(selected.columns)):
        raise ValueError(f"TCGA-NORMAL selected ledger lacks columns: {missing}")
    ledger = selected[required].rename(
        columns={"file_id": "rna_file_id", "file_name": "rna_file_name"}
    )
    return _build_rna_count_matrix(ledger, raw_dir)


@dataclass(frozen=True)
class ScreenComparison:
    """Comparison with the pinned screen (population identity, numeric and byte equality)."""

    ids_equal: bool
    values_equal: bool
    bytes_equal: bool
    max_abs_diff: float


def compare_with_screen(
    scores: pd.DataFrame,
    cfg: TcgaNormalAnalysisConfig,
    *,
    screen_path: Path | None = None,
) -> ScreenComparison:
    """Compare scores to configuration-owned sample and score SHA-256 pins.

    ``scores`` is indexed by sample_id or carries that column, as published by
    the scorer. Byte equality uses the same pandas CSV serialization as
    publish_scores. The sample hash uses sorted IDs with a trailing newline.

    The optional reference CSV is for one-off numerical diagnostics and must
    itself match screen_scores_sha256. It is read with round-trip float parsing
    and compared without tolerance, so even one ULP fails values_equal.
    Without that file, a matching byte hash proves numeric equality; a mismatch
    fails closed with values_equal=False and max_abs_diff=inf (unknown).
    Missing columns, nonfinite values or different populations also report inf.
    """
    table = (
        scores.copy()
        if "sample_id" in scores.columns
        else scores.rename_axis("sample_id").reset_index()
    )
    ids = table["sample_id"]
    valid_ids = (
        len(ids) == cfg.expected_scoring_cases
        and ids.map(lambda value: isinstance(value, str) and bool(value)).all()
        and ids.is_unique
    )
    ids_equal = bool(
        valid_ids
        and hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode("utf-8")).hexdigest()
        == cfg.screen_sample_ids_sha256
    )
    numeric = table.drop(columns="sample_id")
    finite = bool(
        len(numeric.columns)
        and all(pd.api.types.is_numeric_dtype(dtype) for dtype in numeric.dtypes)
        and np.isfinite(numeric.to_numpy(dtype=float)).all()
    )
    payload = table.to_csv(index=False).encode("utf-8")
    bytes_equal = bool(
        ids_equal and finite and hashlib.sha256(payload).hexdigest() == cfg.screen_scores_sha256
    )
    values_equal = bytes_equal
    max_abs_diff = 0.0 if bytes_equal else float("inf")
    if screen_path is not None:
        reference_bytes = Path(screen_path).read_bytes()
        if hashlib.sha256(reference_bytes).hexdigest() != cfg.screen_scores_sha256:
            raise ValueError("screen_scores_sha256 differs from reference CSV")
        # pandas accepts round_trip at runtime; its bundled annotation omits it.
        reference = pd.read_csv(  # ty: ignore[no-matching-overload]
            io.BytesIO(reference_bytes), dtype={"sample_id": str}, float_precision="round_trip"
        )
        if (
            ids_equal
            and finite
            and list(table.columns) == list(reference.columns)
            and ids.tolist() == reference.sample_id.tolist()
        ):
            actual = numeric.to_numpy(dtype=float)
            expected = reference.drop(columns="sample_id").to_numpy(dtype=float)
            if np.isfinite(expected).all():
                values_equal = bool(np.array_equal(actual, expected))
                max_abs_diff = float(np.max(np.abs(actual - expected)))
    return ScreenComparison(ids_equal, values_equal, bytes_equal, max_abs_diff)


__all__ = [
    "ScreenComparison",
    "build_rna_count_matrix",
    "compare_with_screen",
    "write_rna_counts",
]


def main(argv: list[str] | None = None) -> None:
    """Build the selected normal samples' counts without clinical filtering."""
    import argparse

    from pandas.testing import assert_frame_equal

    from hrgaming.configuration import load_analysis
    from hrgaming.rule_logging import add_log_arguments, rule_log
    from hrgaming.tcga_normal.acquisition import verified_normal_inputs
    from hrgaming.tcga_normal.manifest import load_tcga_normal_manifest
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("rna",))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        cfg = load_analysis(args.analysis).tcga_normal
        manifest = load_tcga_normal_manifest(args.gdc_manifest)
        verified_normal_inputs(args.manifest, manifest)
        selected = pd.read_csv(args.selected)
        expected, _ = select_one_normal_per_case(manifest)
        if len(selected) != cfg.expected_selected_cases:
            raise ValueError("TCGA-NORMAL expected_selected_cases differs")
        try:
            assert_frame_equal(selected, expected, check_dtype=False)
        except AssertionError as error:
            raise ValueError("TCGA-NORMAL selected ledger differs from frozen selection") from error
        counts, _ = build_rna_count_matrix(selected, args.manifest.parent)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_rna_counts(counts, args.output)


if __name__ == "__main__":
    main()
