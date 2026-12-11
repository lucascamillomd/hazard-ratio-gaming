"""Per-file provenance records for the heavy Stage 01-03 rules.

Every acquisition, build, scoring, CpGPT and repeatability rule ends with
``python -m hrgaming.heavy_provenance``. That command writes one standard stage
envelope (:mod:`hrgaming.stage_provenance`, the Stage 04-07 format) for the outputs
the rule's producer has just published. The envelope holds these fields:

- ``inputs``, which lists each declared input file's path, SHA-256 and size; every
  loaded ``hrgaming`` source file and named implementation file; ``uv.lock``; every
  analysis concern file with the SHA-256 its loader recorded; ``config/datasets.yaml``;
  and each pinned pyaging model file and CpGPT artifact the producer verified before
  predicting, as a logical identity ``model-pin/<repo>@<commit>/<file>``.
- ``producing_git_commit``, the configuration hashes, and the Python and package
  versions.
- ``configuration_snapshot``, which holds the configuration manifest document for the
  current configuration files (the document the ``configuration_manifest`` checkpoint
  publishes) and the analysis sections the rule consumes. The record lists that
  document as the logical input ``results/reports/configuration_manifest.json``, with
  the SHA-256 of the bytes the checkpoint writes. The rule does not read the file, so
  Snakemake can plan heavy targets without it.
- ``outputs``, which lists each output's path, SHA-256, size and media type.

The module publishes the record only after it re-measures every output and re-hashes
every file input and finds them unchanged. If recording fails, the rule fails and
Snakemake restores the previous version of each ``update()`` output, so an output and
its record are replaced together. Records live in
``results/reports/provenance/`` as ``<NN>_<name>_<dataset>.json`` (:func:`record_path`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from hrgaming.analysis_frames import cohort_clocks
from hrgaming.configuration import PyagingConfig, analysis_from_values, load_analysis
from hrgaming.paths import ROOT
from hrgaming.producer_provenance import build_producer_context
from hrgaming.score_contracts import HEAVY_RECORD_DIRECTORY
from hrgaming.scoring.pyaging import required_model_names
from hrgaming.stage_provenance import (
    InputIdentity,
    StageContext,
    publish_record,
    published_output,
)
from hrgaming.workflow import authenticate_configuration_manifest, configuration_manifest_document

MANIFEST_IDENTIFIER = "results/reports/configuration_manifest.json"
MANIFEST_ROLE = "configuration_manifest"
RECORD_DIRECTORY = HEAVY_RECORD_DIRECTORY
PYAGING_PIN_ROLE = "pyaging_model_pin"
CPGPT_PIN_ROLE = "cpgpt_artifact_pin"
PIN_PREFIX = "model-pin"
_MEDIA_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".parquet": "application/vnd.apache.parquet",
}


def record_path(stage: str, dataset: str) -> str:
    """Return the record path of one rule run.

    For stage ``03.score_x`` the path ends in ``provenance/03_score_x_<dataset>.json``.
    """
    number, separator, name = stage.partition(".")
    if not separator or not number.isdigit() or not name:
        raise ValueError(f"heavy stage identifier must be '<NN>.<name>': {stage!r}")
    return f"{RECORD_DIRECTORY}/{number}_{name}_{dataset}.json"


def pin_identifier(repo_id: str, commit: str, filename: str) -> str:
    """Return the logical input identifier of one pinned model file."""
    return f"{PIN_PREFIX}/{repo_id}@{commit}/{filename}"


def _unique(identities: Iterable[InputIdentity]) -> tuple[InputIdentity, ...]:
    """Drop repeated pins (tAge and tAge-mortality share their gene map)."""
    unique: dict[str, InputIdentity] = {}
    for identity in identities:
        previous = unique.setdefault(identity.identifier, identity)
        if previous != identity:
            raise ValueError(f"conflicting pins for {identity.identifier}")
    return tuple(unique.values())


def pyaging_pin_identities(
    pins_path: Path, clocks: Sequence[str], config: PyagingConfig
) -> tuple[InputIdentity, ...]:
    """Return the pinned files of every pyaging model scoring ``clocks`` loads."""
    document = json.loads(Path(pins_path).read_text(encoding="utf-8"))
    identities = []
    for name in required_model_names(clocks, config):
        entries = document["clocks"].get(name)
        if not entries:
            raise ValueError(f"{pins_path} pins no files for pyaging model {name}")
        identities.extend(
            InputIdentity(
                pin_identifier(entry["repo_id"], entry["commit"], entry["filename"]),
                entry["sha256"],
                entry["size"],
                PYAGING_PIN_ROLE,
            )
            for entry in entries
        )
    return _unique(identities)


def cpgpt_pin_identities(pins_path: Path) -> tuple[InputIdentity, ...]:
    """Return every pinned CpGPT artifact (the proteins model and human dependencies)."""
    document = json.loads(Path(pins_path).read_text(encoding="utf-8"))
    return _unique(
        InputIdentity(
            pin_identifier(repository["repo_id"], repository["revision"], artifact["filename"]),
            artifact["sha256"],
            artifact["size"],
            CPGPT_PIN_ROLE,
        )
        for repository in document["repositories"]
        for artifact in repository["artifacts"]
    )


def build_record_context(
    stage: str,
    *,
    sections: Sequence[str],
    inputs: Iterable[Path],
    producer: str | None = None,
    implementation: Iterable[Path] = (),
    pins: Iterable[InputIdentity] = (),
    analysis_directory: Path | None = None,
    datasets_path: Path | None = None,
    root: Path = ROOT,
) -> StageContext:
    """Authenticate one heavy rule's inputs, code, configuration, and pins.

    Args:
        stage: Stage identifier, ``<NN>.<name>``.
        sections: Analysis sections the rule's producer consumes (``run`` is added).
        inputs: The rule's input files.
        producer: The producer's module; it is imported so every ``hrgaming``
            module it loads is recorded.
        implementation: Further implementation files (for example an R script).
        pins: Logical identities of the pinned model files the producer verified.
        analysis_directory: Concern-file directory (default ``config/analysis``).
        datasets_path: Dataset registry (default ``config/datasets.yaml``).
        root: Repository root.
    """
    root = Path(root).resolve(strict=True)
    analysis_directory = (
        root / "config/analysis" if analysis_directory is None else analysis_directory
    )
    datasets_path = root / "config/datasets.yaml" if datasets_path is None else datasets_path
    document = configuration_manifest_document(analysis_directory, datasets_path)
    source = document["sources"]["analysis"]
    consumed = {name: source["values"][name] for name in (*sections, "run")}
    authenticate_configuration_manifest(document, consumed=consumed)
    analysis = analysis_from_values(source["values"], source_files=source["files"])
    payload = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    manifest = InputIdentity(
        MANIFEST_IDENTIFIER, hashlib.sha256(payload).hexdigest(), len(payload), MANIFEST_ROLE
    )
    if producer is not None:
        importlib.import_module(producer)
    context = build_producer_context(
        stage,
        analysis,
        inputs=(*inputs, datasets_path),
        input_identities=(manifest, *pins),
        implementation_sources=tuple(implementation),
        root=root,
    )
    return replace(context, configuration_snapshot={"manifest": document, "consumed": consumed})


def media_type(path: Path) -> str:
    """Return a heavy output's media type from its suffix."""
    try:
        return _MEDIA_TYPES[Path(path).suffix.lower()]
    except KeyError:
        raise ValueError(f"heavy output has an unsupported suffix: {path}") from None


def record_outputs(outputs: Iterable[Path], record: Path, context: StageContext) -> Path:
    """Publish the record of outputs the rule's producer has already published."""
    measured = tuple(published_output(Path(path), media_type(Path(path))) for path in outputs)
    destination = Path(record).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    return publish_record(measured, destination.parent.resolve() / destination.name, context)


def _pyaging_clocks(args: argparse.Namespace, config: PyagingConfig) -> tuple[str, ...]:
    if args.pyaging_clock:
        return tuple(args.pyaging_clock)
    if args.pyaging_modality is None:
        raise ValueError("--pyaging-pins needs --pyaging-modality or --pyaging-clock")
    return tuple(
        clock
        for clock in cohort_clocks(config)[args.dataset]
        if config.clocks[clock].modality == args.pyaging_modality
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Record one heavy rule run's outputs (the last step of every heavy Snakemake rule)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--producer", help="producer module, e.g. hrgaming.scoring.pyaging")
    parser.add_argument("--implementation", type=Path, action="append", default=[])
    parser.add_argument("--section", action="append", default=[])
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, action="append", required=True)
    parser.add_argument("--pyaging-pins", type=Path)
    parser.add_argument("--pyaging-modality")
    parser.add_argument("--pyaging-clock", action="append", default=[])
    parser.add_argument("--cpgpt-pins", type=Path)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.record.as_posix() != record_path(args.stage, args.dataset):
        raise ValueError(f"record must be {record_path(args.stage, args.dataset)}")
    pins: list[InputIdentity] = []
    inputs = list(args.input)
    if args.pyaging_pins is not None:
        pyaging = load_analysis(ROOT / "config/analysis").pyaging
        pins.extend(
            pyaging_pin_identities(args.pyaging_pins, _pyaging_clocks(args, pyaging), pyaging)
        )
        inputs.append(args.pyaging_pins)
    if args.cpgpt_pins is not None:
        pins.extend(cpgpt_pin_identities(args.cpgpt_pins))
        inputs.append(args.cpgpt_pins)
    context = build_record_context(
        args.stage,
        sections=args.section,
        inputs=dict.fromkeys(inputs),
        producer=args.producer,
        implementation=args.implementation,
        pins=pins,
    )
    record = record_outputs(args.output, args.record, context)
    print(f"{args.stage} {args.dataset}: recorded {len(args.output)} outputs in {record}")


if __name__ == "__main__":
    main()
