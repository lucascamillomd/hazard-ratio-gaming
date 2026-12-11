"""Package entry point for one explicitly configured Snakemake producer job."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

from hrgaming.analysis_frames import iter_analysis_frames, require_repository_scope
from hrgaming.configuration import analysis_from_values
from hrgaming.external_frames import EXTERNAL_FRAMES_PATH, delivered_table_paths
from hrgaming.paths import FIGURE_DATA, FIGURE_INTERMEDIATES, FIGURES, ROOT, TABLES
from hrgaming.processed_checkpoint import (
    load_adopted_fill_inputs,
    require_current_adoption,
    resolve_adopted_analysis_inputs,
)
from hrgaming.producer_provenance import output_payloads
from hrgaming.producers import analysis as producers
from hrgaming.stage_logging import configure_stage_logging
from hrgaming.stage_provenance import publish_stage, render_stage_manifest
from hrgaming.workflow import (
    build_workflow_context,
    canonical_json,
    read_configuration_manifest,
    validate_recorded_configuration,
    write_configuration_manifest,
)


@dataclass(frozen=True)
class AnalysisStage:
    """Scientific parameter type, producer, and stable provenance identity."""

    identifier: str
    parameter_type: type
    producer: Any
    table_name: str | None
    reads_fill_reports: bool = False


ANALYSIS_STAGES = {
    "gaming": AnalysisStage(
        "04.calculate_gaming",
        producers.FixedAnalysisParams,
        producers.produce_gaming,
        "all_gaming_results.csv",
    ),
    "sweeps": AnalysisStage(
        "04.calculate_gaming_sweeps",
        producers.SweepAnalysisParams,
        producers.produce_sweeps,
        "gaming_sweeps.csv",
    ),
    "r2d": AnalysisStage(
        "04.calculate_r2d_results",
        producers.R2dAnalysisParams,
        producers.produce_r2d_results,
        "r2d_results.csv",
    ),
    "forest": AnalysisStage(
        "04.calculate_forest_hr_ci",
        producers.FixedAnalysisParams,
        producers.produce_forest,
        "forest_hr_ci.csv",
    ),
    "ph": AnalysisStage(
        "04.calculate_ph_tests",
        producers.PhAnalysisParams,
        producers.produce_ph,
        "ph_assumption_tests.csv",
    ),
    "validation": AnalysisStage(
        "05.calculate_robust_validation",
        producers.ValidationAnalysisParams,
        producers.produce_validation,
        "robust_validation.csv",
    ),
    "derived": AnalysisStage(
        "05.calculate_derived_tables",
        producers.DerivedAnalysisParams,
        producers.produce_derived,
        None,
    ),
    "diagnostics": AnalysisStage(
        "05.calculate_frame_diagnostics",
        producers.FixedAnalysisParams,
        producers.produce_frame_diagnostics,
        "frame_diagnostics.csv",
        reads_fill_reports=True,
    ),
}

# Stages that consume only the two Stage 04 dose grids of the ``sweeps`` concern.
_NARROWED_SWEEP_STAGES = frozenset({"sweeps", "r2d"})


def _paths(entries: list[str]) -> dict[str, Path]:
    """Parse unique declared role=path bindings without accepting duplicate owners."""
    result: dict[str, Path] = {}
    for entry in entries:
        role, separator, value = entry.partition("=")
        if not separator or not role or not value or role in result:
            raise ValueError("workflow paths require unique nonempty role=path entries")
        result[role] = Path(value).resolve()
    return result


def run_analysis_job(args: argparse.Namespace) -> None:
    """Authenticate explicit settings and inputs before fitting one declared stage."""
    stage = ANALYSIS_STAGES[args.stage]
    consumed = json.loads(args.parameters)
    sections = tuple(field.name for field in fields(cast(Any, stage.parameter_type)))
    if not isinstance(consumed, dict) or set(consumed) != {*sections, "run"}:
        raise ValueError("analysis rule parameters differ from its exact consumed sections")
    manifest = read_configuration_manifest(args.manifest, consumed=consumed)
    source = manifest["sources"]["analysis"]
    for section in consumed:
        if args.stage in _NARROWED_SWEEP_STAGES and section == "sweeps":
            if set(consumed[section]) != {"log1p_doses", "age_blend_doses"}:
                raise ValueError("sweeps rule must declare exactly its consumed dose grids")
            continue
        if canonical_json(consumed[section]) != canonical_json(source["values"][section]):
            raise ValueError(f"rule must declare the complete consumed section: {section}")
    validated = analysis_from_values(source["values"], source_files=source["files"])
    require_repository_scope(validated.pyaging)
    section_values = {name: getattr(validated, name) for name in sections}
    if args.stage in _NARROWED_SWEEP_STAGES:
        section_values["sweeps"] = producers.SweepDosesParams(
            tuple(consumed["sweeps"]["log1p_doses"]),
            tuple(consumed["sweeps"]["age_blend_doses"]),
        )
    parameters = stage.parameter_type(**section_values)
    inputs, outputs = _paths(args.input), _paths(args.output)
    if set(inputs) != (
        {"adoption", "population", "table"}
        if args.stage == "derived"
        else {"adoption", "population"}
    ):
        raise ValueError("analysis input roles differ from the declared stage")
    expected_outputs = (
        {"report", *producers.derived._DERIVED_TABLE_COLUMNS}
        if args.stage == "derived"
        else {"table", "report"}
    )
    if args.stage == "ph":
        expected_outputs.add("source")
    if set(outputs) != expected_outputs:
        raise ValueError("analysis output roles differ from the complete transaction group")
    if stage.reads_fill_reports:
        # Fail closed on a pre-pyaging (schema 2) adoption before any input is hashed.
        require_current_adoption(inputs["adoption"])
    identities = (
        () if args.stage == "derived" else resolve_adopted_analysis_inputs(ROOT, inputs["adoption"])
    )
    context = build_workflow_context(
        stage.identifier,
        manifest_path=args.manifest,
        consumed=consumed,
        inputs=inputs.values(),
        implementation_sources=(Path(__file__), Path(producers.__file__)),
        input_identities=identities,
        package_names=(
            "hrgaming",
            "numpy",
            "pandas",
            *(() if args.stage == "derived" else ("lifelines",)),
            *(("statsmodels",) if args.stage == "ph" else ()),
            *(("scipy",) if args.stage in {"validation", "r2d"} else ()),
        ),
        root=ROOT,
    )
    with configure_stage_logging(
        stage.identifier,
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=validated.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        common = {"report_path": outputs["report"], "log": log.info}
        if args.stage == "derived":
            stage.producer(
                parameters,
                context,
                input_path=inputs["table"],
                table_paths={
                    name: outputs[name] for name in producers.derived._DERIVED_TABLE_COLUMNS
                },
                **common,
            )
        else:
            extra: dict[str, object] = (
                {"source_path": outputs["source"]} if args.stage == "ph" else {}
            )
            if stage.reads_fill_reports:
                extra["fill_inputs"] = load_adopted_fill_inputs(ROOT, inputs["adoption"])
            stage.producer(
                iter_analysis_frames(
                    parameters.tcga_skcm, parameters.pyaging, parameters.tcga_normal
                ),
                parameters,
                context,
                table_path=outputs["table"],
                **extra,
                **common,
            )


KNOWN_HR_STAGE = "05.calculate_known_hr_simulation"


def run_simulation_job(args: argparse.Namespace) -> None:
    """Run the data-free known-HR simulation from its exact declared sections.

    No adoption, population, frame, or table is read, so the repository scope gate does
    not apply. The worker count is logged, never recorded in the stage report.
    """
    consumed = json.loads(args.parameters)
    sections = tuple(field.name for field in fields(producers.KnownHrSimulationParams))
    if not isinstance(consumed, dict) or set(consumed) != {*sections, "run"}:
        raise ValueError("simulation rule parameters differ from its exact consumed sections")
    manifest = read_configuration_manifest(args.manifest, consumed=consumed)
    source = manifest["sources"]["analysis"]
    if any(
        canonical_json(consumed[name]) != canonical_json(source["values"][name])
        for name in consumed
    ):
        raise ValueError("simulation rule must declare the complete consumed sections")
    validated = analysis_from_values(source["values"], source_files=source["files"])
    parameters = producers.KnownHrSimulationParams(
        **{name: getattr(validated, name) for name in sections}
    )
    context = build_workflow_context(
        KNOWN_HR_STAGE,
        manifest_path=args.manifest,
        consumed=consumed,
        inputs=(),
        implementation_sources=(Path(__file__), Path(producers.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "scipy"),
        seed=parameters.known_hr_simulation.seed,
        randomness_scope="seeded",
        root=ROOT,
    )
    table_dir = args.table_dir.resolve()
    with configure_stage_logging(
        KNOWN_HR_STAGE,
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=validated.run,
        context={
            "effective_config_hash": context.effective_config_sha256,
            "parameters": consumed,
            "workers": args.workers,
        },
    ) as log:
        producers.produce_known_hr_simulation(
            parameters,
            context,
            table_paths={
                role: table_dir / name for role, name in producers.KNOWN_HR_TABLES.items()
            },
            report_path=args.report.resolve(),
            workers=args.workers,
            log=log.info,
        )


def run_figures_job(args: argparse.Namespace) -> None:
    """Render every registry asset and publish four reports as one exact transaction."""
    from hrgaming.figures.common.registry import (
        expected_publication_formats,
        publication_identifier_mapping,
    )
    from hrgaming.figures.production import render_atomic_figure_payloads

    consumed = json.loads(args.parameters)
    sections = {
        "fixed_attacks",
        "quartiles",
        "robust_hr",
        "sweeps",
        "figure_data",
        "figure_illustration",
        "martingale",
        "pyaging",
        "known_hr_simulation",
        "run",
    }
    if not isinstance(consumed, dict) or set(consumed) != sections:
        raise ValueError("figure export parameters differ from consumed sections")
    manifest = read_configuration_manifest(args.manifest, consumed=consumed)
    source = manifest["sources"]["analysis"]
    if any(
        canonical_json(consumed[name]) != canonical_json(source["values"][name])
        for name in sections
    ):
        raise ValueError("figure rule must declare complete consumed sections")
    analysis = analysis_from_values(source["values"], source_files=source["files"])
    require_repository_scope(analysis.pyaging)
    mapping = publication_identifier_mapping()
    atomic_inputs = tuple(
        ROOT / path for asset in mapping.assets for path in asset.source_data_paths
    )
    all_outputs = {ROOT / path for asset in mapping.assets for path in asset.format_paths.values()}
    stage = "07.export_all_figure_parts"
    implementation_sources = (
        Path(__file__),
        Path(render_atomic_figure_payloads.__code__.co_filename),
    )
    package_names = ("hrgaming", "matplotlib", "numpy", "pandas", "Pillow")
    context = build_workflow_context(
        stage,
        manifest_path=args.manifest,
        consumed=consumed,
        inputs=atomic_inputs,
        implementation_sources=implementation_sources,
        root=ROOT,
        package_names=package_names,
    )
    group_reports = {
        "main_figure_1": ROOT / "results/reports/stage_07_export_main_figure_1_parts.json",
        "main_figure_2": ROOT / "results/reports/stage_07_export_main_figure_2_parts.json",
        "extended_data": ROOT / "results/reports/stage_07_export_extended_data_parts.json",
    }
    with configure_stage_logging(
        stage,
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=analysis.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        payloads: dict[Path, bytes] = {}
        for family, report_path in group_reports.items():
            family_payloads = render_atomic_figure_payloads(
                analysis,
                family=family,
                figure_data_dir=FIGURE_DATA,
                output_root=FIGURES,
            )
            family_inputs = tuple(
                ROOT / path
                for asset in mapping.assets
                if (
                    asset.group == family
                    or (family == "extended_data" and asset.group.startswith("extended_data_"))
                )
                for path in asset.source_data_paths
            )
            family_context = build_workflow_context(
                f"07.export_{family}_parts",
                manifest_path=args.manifest,
                consumed=consumed,
                inputs=family_inputs,
                implementation_sources=implementation_sources,
                root=ROOT,
                package_names=package_names,
            )
            payloads.update(family_payloads)
            payloads[report_path] = render_stage_manifest(
                output_payloads(family_payloads), family_context
            )
            log.info("rendered {}: {} formats", family, len(family_payloads))
        if {
            path for path in payloads if path.suffix in {".svg", ".pdf", ".tiff", ".png"}
        } != all_outputs:
            raise ValueError("figure package output inventory differs from registry")
        if len(payloads) != expected_publication_formats() + 3:
            raise ValueError(
                f"figure package requires {expected_publication_formats()} formats and three "
                "group reports"
            )
        report = ROOT / "results/reports/stage_07_export_all_figure_parts.json"
        for path in (*payloads, report):
            path.parent.mkdir(parents=True, exist_ok=True)
        publish_stage(output_payloads(payloads), report, context)


def _validated_figure_analysis(args: argparse.Namespace, sections: set[str]):
    """Reconstruct one typed source from the exact declared rule parameter sections."""
    consumed = json.loads(args.parameters)
    expected = sections | {"run"}
    if not isinstance(consumed, dict) or set(consumed) != expected:
        raise ValueError("figure-data rule parameters differ from consumed sections")
    manifest = read_configuration_manifest(args.manifest, consumed=consumed)
    source = manifest["sources"]["analysis"]
    if any(
        canonical_json(consumed[name]) != canonical_json(source["values"][name])
        for name in expected
    ):
        raise ValueError("figure-data rule must declare complete consumed sections")
    analysis = analysis_from_values(source["values"], source_files=source["files"])
    require_repository_scope(analysis.pyaging)
    return analysis, consumed


FIGURE_SOURCE_SECTIONS = frozenset(
    {
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "cox_fit",
        "robust_hr",
        "quartiles",
        "sweeps",
        "figure_data",
        "figure_illustration",
        "pyaging",
        "known_hr_simulation",
    }
)
"""Analysis sections the figure-source stage consumes (plus ``run``)."""
MARTINGALE_SECTIONS = frozenset(
    {"tcga_skcm", "tcga_normal", "martingale", "figure_data", "pyaging"}
)
"""Analysis sections the martingale-source stage consumes (plus ``run``)."""
_ADOPTION = ROOT / "results/reports/processed_checkpoint_adoption.json"
_POPULATION = ROOT / "results/reports/analysis_population_golden.json"
STAGE06_LOGS = {
    "figure-source": ROOT / "results/logs/stage_06_calculate_figure_source_data.log",
    "martingale-source": ROOT / "results/logs/stage_06_calculate_martingale_source_data.log",
}


def figure_source_inputs() -> tuple[Path, ...]:
    """Return every file the figure-source stage reads, external deliveries included.

    The external declaration and delivered tables decide the publication frames and the
    delivered age-residualized rows, so they are bound like every other input.
    """
    import hrgaming.figure_source_data as figure_source_data
    from hrgaming.figures.main_figure_1.leaderboard import AUTHOR_ENTRIES_PATH

    return (
        *(TABLES / filename for filename in figure_source_data.INPUT_FILENAMES.values()),
        FIGURE_INTERMEDIATES / "extended_data_figure_8_ph.csv",
        AUTHOR_ENTRIES_PATH,
        _ADOPTION,
        _POPULATION,
        EXTERNAL_FRAMES_PATH,
        *delivered_table_paths(),
    )


def figure_source_context(manifest: Path, consumed: dict[str, Any]):
    """Return the figure-source stage's envelope context (the one place it is built)."""
    import hrgaming.figure_source_data as figure_source_data

    return build_workflow_context(
        "06.calculate_figure_source_data",
        manifest_path=manifest,
        consumed=consumed,
        inputs=figure_source_inputs(),
        input_identities=resolve_adopted_analysis_inputs(ROOT, _ADOPTION),
        implementation_sources=(Path(__file__), Path(figure_source_data.__file__)),
        root=ROOT,
        package_names=("hrgaming", "numpy", "pandas", "lifelines"),
    )


def martingale_source_inputs() -> tuple[Path, ...]:
    """Return every file the martingale stage reads beyond the adopted frames.

    The external declaration maps provider clocks to panels, and the delivered frame
    inventory, bins and smooths are appended as published.
    """
    return (_ADOPTION, _POPULATION, EXTERNAL_FRAMES_PATH, *delivered_table_paths())


def martingale_source_context(manifest: Path, consumed: dict[str, Any], analysis: Any):
    """Return the martingale stage's envelope context (the one place it is built).

    The bootstrap is seeded. In-repository frame k uses ``martingale.base_seed + k``, and the
    external frames' bands and seeds are the provider's (an ``external`` boundary).
    """
    import hrgaming.martingale_figure_data as martingale_figure_data

    return build_workflow_context(
        "06.calculate_martingale_source_data",
        manifest_path=manifest,
        consumed=consumed,
        inputs=martingale_source_inputs(),
        input_identities=resolve_adopted_analysis_inputs(ROOT, _ADOPTION),
        implementation_sources=(Path(__file__), Path(martingale_figure_data.__file__)),
        root=ROOT,
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "statsmodels"),
        seed=analysis.martingale.base_seed,
        randomness_scope="seeded",
        boundaries=(martingale_figure_data.EXTERNAL_BOOTSTRAP_BOUNDARY,),
    )


def run_standalone_stage06(command: str) -> None:
    """Run one Stage 06 job outside Snakemake exactly as its workflow rule does.

    The consumed sections are read from the current configuration manifest, which the
    job then authenticates against the configuration files, so a stale manifest fails;
    the job, its envelope and its report path are the rule's.
    """
    sections = {"figure-source": FIGURE_SOURCE_SECTIONS, "martingale-source": MARTINGALE_SECTIONS}
    manifest = ROOT / "results/reports/configuration_manifest.json"
    values = json.loads(manifest.read_text(encoding="utf-8"))["sources"]["analysis"]["values"]
    parameters = canonical_json({name: values[name] for name in (*sections[command], "run")})
    log = STAGE06_LOGS[command]
    log.parent.mkdir(parents=True, exist_ok=True)
    main([command, "--parameters", parameters, "--manifest", str(manifest), "--log", str(log)])


def run_figure_source_job(args: argparse.Namespace) -> None:
    """Publish the shared source tables, every non-ED9 atomic CSV, and their READMEs."""
    import pandas as pd

    import hrgaming.figure_source_data as figure_source_data
    from hrgaming.figures.common.registry import publication_identifier_mapping
    from hrgaming.source_data_contracts import render_atomic_readme_payloads

    analysis, consumed = _validated_figure_analysis(args, set(FIGURE_SOURCE_SECTIONS))
    ph = FIGURE_INTERMEDIATES / "extended_data_figure_8_ph.csv"
    tables = {
        name: TABLES / filename for name, filename in figure_source_data.INPUT_FILENAMES.items()
    }
    context = figure_source_context(args.manifest, consumed)
    mapping = publication_identifier_mapping()
    main_groups = tuple(
        group.key for group in mapping.groups if group.key != "extended_data_figure_9"
    )
    expected = (
        {FIGURE_INTERMEDIATES / name for name in figure_source_data.SOURCE_FILENAMES}
        | {
            ROOT / path
            for asset in mapping.assets
            if asset.group in main_groups
            for path in asset.source_data_paths
        }
        | {FIGURE_DATA / group / "README.md" for group in main_groups}
    )
    with configure_stage_logging(
        "06.calculate_figure_source_data",
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=analysis.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        frames = tuple(
            iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal)
        )
        input_tables = {name: pd.read_csv(path) for name, path in tables.items()}
        source_tables = figure_source_data.build_source_tables(
            input_tables["all_gaming_results"],
            input_tables["gaming_sweeps"],
            input_tables["forest_hr_ci"],
            input_tables["robust_validation"],
            input_tables["r2d_results"],
            input_tables["known_hr_summary"],
            input_tables["known_hr_truth"],
            frames,
            analysis,
            audit_current=True,
        )
        payloads = {
            **figure_source_data.serialize_source_tables(
                source_tables, analysis=analysis, source_data_dir=FIGURE_INTERMEDIATES
            ),
            **figure_source_data.serialize_main_atomic_figure_payloads(
                source_tables, pd.read_csv(ph), analysis=analysis, figure_data_dir=FIGURE_DATA
            ),
            **render_atomic_readme_payloads(root=FIGURE_DATA, groups=main_groups),
        }
        if set(payloads) != expected:
            raise ValueError("main figure-data group differs from declared output inventory")
        report = ROOT / "results/reports/stage_06_calculate_figure_source_data.json"
        for path in (*payloads, report):
            path.parent.mkdir(parents=True, exist_ok=True)
        publish_stage(output_payloads(payloads), report, context)
        log.info("published {} shared, atomic, and README files", len(payloads))


def run_martingale_source_job(args: argparse.Namespace) -> None:
    """Publish privacy-sized martingale summaries and one atomic ED9 CSV per declared frame."""
    import hrgaming.martingale_figure_data as martingale_figure_data
    from hrgaming.figures.atomic_data import serialize_atomic_figure_payloads
    from hrgaming.figures.common.registry import (
        publication_identifier_mapping,
        publication_part_registry,
    )
    from hrgaming.source_data_contracts import render_atomic_readme_payloads

    analysis, consumed = _validated_figure_analysis(args, set(MARTINGALE_SECTIONS))
    context = martingale_source_context(args.manifest, consumed, analysis)
    mapping = publication_identifier_mapping()
    ed9 = "extended_data_figure_9"
    registry = {key: spec for key, spec in publication_part_registry().items() if spec.group == ed9}
    expected = (
        {
            FIGURE_INTERMEDIATES / name
            for name in (
                martingale_figure_data.BIN_FILENAME,
                martingale_figure_data.SMOOTH_FILENAME,
                martingale_figure_data.PROVENANCE_FILENAME,
            )
        }
        | {
            ROOT / path
            for asset in mapping.assets
            if asset.group == ed9
            for path in asset.source_data_paths
        }
        | {FIGURE_DATA / ed9 / "README.md"}
    )
    with configure_stage_logging(
        "06.calculate_martingale_source_data",
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=analysis.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        bins, smooths = martingale_figure_data.build_martingale_source_tables(
            iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal),
            config=analysis.martingale,
        )
        payloads = {
            **martingale_figure_data.serialize_martingale_source_tables(
                bins, smooths, analysis=analysis, source_data_dir=FIGURE_INTERMEDIATES
            ),
            **serialize_atomic_figure_payloads(
                {
                    martingale_figure_data.BIN_FILENAME: bins,
                    martingale_figure_data.SMOOTH_FILENAME: smooths,
                },
                registry,
                analysis=analysis,
                root=FIGURE_DATA,
            ),
            **render_atomic_readme_payloads(root=FIGURE_DATA, groups=(ed9,)),
        }
        if set(payloads) != expected:
            raise ValueError("martingale figure-data group differs from declared output inventory")
        report = ROOT / "results/reports/stage_06_calculate_martingale_source_data.json"
        for path in (*payloads, report):
            path.parent.mkdir(parents=True, exist_ok=True)
        publish_stage(output_payloads(payloads), report, context)
        log.info("published {} martingale source, atomic, and README files", len(payloads))


REPEATABILITY_STAGE = "03.cpgpt_repeatability"


def run_cpgpt_repeatability_job(args: argparse.Namespace) -> None:
    """Publish the CpGPT two-seed check as a results table, its note, and a stage report.

    The source table must be the exact bytes its heavy-rule provenance record names,
    and that record must be the repeatability rule's, made under the current consumed
    configuration (the TCGA-SKCM stage-08 binding's checks).
    """
    import pandas as pd

    from hrgaming.producers import cpgpt_repeatability

    analysis, consumed = _validated_figure_analysis(args, {"cpgpt", "pyaging"})
    inputs, outputs = _paths(args.input), _paths(args.output)
    if set(inputs) != {"source", "record"} or set(outputs) != {"table", "note", "report"}:
        raise ValueError("CpGPT repeatability roles differ from the declared transaction")
    record = json.loads(inputs["record"].read_text(encoding="utf-8"))
    if record.get("stage_identifier") != REPEATABILITY_STAGE:
        raise ValueError(
            f"CpGPT repeatability record names stage {record.get('stage_identifier')}, "
            f"not {REPEATABILITY_STAGE}"
        )
    try:
        validate_recorded_configuration(record, current_consumed=consumed)
    except ValueError as error:
        raise ValueError(f"CpGPT repeatability record configuration differs: {error}") from error
    recorded = {
        item["destination"]: item["sha256"]
        for item in record.get("outputs", [])
        if isinstance(item, dict)
    }
    source_identifier = inputs["source"].relative_to(ROOT).as_posix()
    if recorded.get(source_identifier) != hashlib.sha256(inputs["source"].read_bytes()).hexdigest():
        raise ValueError(f"{source_identifier} differs from its provenance record")
    stage = "03.publish_cpgpt_repeatability"
    context = build_workflow_context(
        stage,
        manifest_path=args.manifest,
        consumed=consumed,
        inputs=inputs.values(),
        implementation_sources=(Path(__file__), Path(cpgpt_repeatability.__file__)),
        root=ROOT,
        package_names=("hrgaming", "numpy", "pandas"),
    )
    with configure_stage_logging(
        stage,
        log_dir=args.log.parent,
        log_path=args.log,
        logging_config=analysis.run,
        context={"effective_config_hash": context.effective_config_sha256, "parameters": consumed},
    ) as log:
        table = cpgpt_repeatability.build_table(
            pd.read_csv(inputs["source"]),
            analysis.cpgpt,
            analysis.pyaging.cpgpt_proxy_features.proteins,
        )
        payloads = cpgpt_repeatability.serialize(
            table, analysis.cpgpt, tables_dir=outputs["table"].parent
        )
        if set(payloads) != {outputs["table"], outputs["note"]}:
            raise ValueError("CpGPT repeatability outputs differ from the declared destinations")
        for path in (*payloads, outputs["report"]):
            path.parent.mkdir(parents=True, exist_ok=True)
        publish_stage(output_payloads(payloads), outputs["report"], context)
        log.info("published the CpGPT repeatability table: {} rows", len(table))


def main(argv: list[str] | None = None) -> None:
    """Dispatch one manifest or analysis job with no implicit configuration reload."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--analysis", type=Path, required=True)
    manifest.add_argument("--datasets", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    analysis = commands.add_parser("analysis")
    analysis.add_argument("--stage", choices=ANALYSIS_STAGES, required=True)
    analysis.add_argument("--parameters", required=True)
    analysis.add_argument("--manifest", type=Path, required=True)
    analysis.add_argument("--input", action="append", default=[])
    analysis.add_argument("--output", action="append", default=[])
    analysis.add_argument("--log", type=Path, required=True)
    simulation = commands.add_parser("simulation")
    simulation.add_argument("--parameters", required=True)
    simulation.add_argument("--manifest", type=Path, required=True)
    simulation.add_argument("--report", type=Path, required=True)
    simulation.add_argument("--table-dir", type=Path, required=True)
    simulation.add_argument("--workers", type=int, required=True)
    simulation.add_argument("--log", type=Path, required=True)
    for command in ("figures", "figure-source", "martingale-source"):
        figure_job = commands.add_parser(command)
        figure_job.add_argument("--parameters", required=True)
        figure_job.add_argument("--manifest", type=Path, required=True)
        figure_job.add_argument("--log", type=Path, required=True)
    repeatability = commands.add_parser("cpgpt-repeatability")
    repeatability.add_argument("--parameters", required=True)
    repeatability.add_argument("--manifest", type=Path, required=True)
    repeatability.add_argument("--input", action="append", default=[])
    repeatability.add_argument("--output", action="append", default=[])
    repeatability.add_argument("--log", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "manifest":
        write_configuration_manifest(args.output, args.analysis, args.datasets)
    elif args.command == "analysis":
        run_analysis_job(args)
    elif args.command == "simulation":
        run_simulation_job(args)
    elif args.command == "figures":
        run_figures_job(args)
    elif args.command == "figure-source":
        run_figure_source_job(args)
    elif args.command == "martingale-source":
        run_martingale_source_job(args)
    elif args.command == "cpgpt-repeatability":
        run_cpgpt_repeatability_job(args)


if __name__ == "__main__":
    main()
