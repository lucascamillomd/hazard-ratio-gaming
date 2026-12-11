"""Run the independent Stage 04 fits and the Stage 05 analysis transactions.

The Stage 04 and 05 per-frame producers fit the in-repository frames and publish
under ``results/tables/in_repository/``. ``merge_external_frames`` is the only
producer of the published per-frame tables under ``results/tables/``, which add the
pinned aggregate rows of the external frames (``config/external_frames.yaml``). It
also produces the Extended Data PH source.

``frame_diagnostics`` reads the pyaging fill reports and the NHANES follow-up
origins, which only a schema 3 adoption record lists. The rule plans from any
adopted checkpoint, but its worker refuses a schema 2 adoption (written before
pyaging) before hashing any input. With a schema 2 adoption, ``all`` therefore stops
with that error, and the other rules still run.

``known_hr_simulation`` reads no study data. Its only inputs are the configuration
manifest and its code. It uses every core it is given, and the worker count never
changes its tables.
"""


rule gaming:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, GAMING_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/all_gaming_results.csv"),
        report=update("results/reports/stage_04_calculate_gaming.json"),
    params:
        parameters=declared_parameters("tcga_skcm", "tcga_normal", "fixed_attacks", "cox_fit", "pyaging"),
    log:
        "results/logs/stage_04_calculate_gaming.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage gaming "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"


rule gaming_sweeps:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, SWEEPS_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/gaming_sweeps.csv"),
        report=update("results/reports/stage_04_calculate_gaming_sweeps.json"),
    params:
        parameters=sweep_parameters(),
    log:
        "results/logs/stage_04_calculate_gaming_sweeps.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage sweeps "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"


rule r2d_results:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, R2D_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/r2d_results.csv"),
        report=update("results/reports/stage_04_calculate_r2d_results.json"),
    params:
        parameters=r2d_parameters(),
    log:
        "results/logs/stage_04_calculate_r2d_results.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage r2d "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"


rule forest_hr_ci:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, FOREST_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/forest_hr_ci.csv"),
        report=update("results/reports/stage_04_calculate_forest_hr_ci.json"),
    params:
        parameters=declared_parameters("tcga_skcm", "tcga_normal", "fixed_attacks", "cox_fit", "pyaging"),
    log:
        "results/logs/stage_04_calculate_forest_hr_ci.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage forest "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"


rule ph_tests:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, PH_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/ph_assumption_tests.csv"),
        source=update("results/interim/figure_sources/in_repository/extended_data_figure_8_ph.csv"),
        report=update("results/reports/stage_04_calculate_ph_tests.json"),
    params:
        parameters=declared_parameters("tcga_skcm", "tcga_normal", "fixed_attacks", "pyaging"),
    log:
        "results/logs/stage_04_calculate_ph_tests.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage ph "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output source={output.source:q} "
        "--output report={output.report:q} --log {log:q}"


rule robust_validation:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, VALIDATION_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/in_repository/robust_validation.csv"),
        report=update("results/reports/stage_05_calculate_robust_validation.json"),
    params:
        parameters=declared_parameters(
            "tcga_skcm", "tcga_normal", "fixed_attacks", "robust_hr", "cox_fit", "pyaging"
        ),
    log:
        "results/logs/stage_05_calculate_robust_validation.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage validation "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"


rule merge_external_frames:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, MERGE_CODE),
        tables=[f"results/tables/in_repository/{name}" for name in MERGED_TABLE_NAMES],
        ph_source="results/interim/figure_sources/in_repository/extended_data_figure_8_ph.csv",
        external=EXTERNAL_FRAME_INPUTS,
    output:
        tables=[update(f"results/tables/{name}") for name in MERGED_TABLE_NAMES],
        ph_source=update("results/interim/figure_sources/extended_data_figure_8_ph.csv"),
        report=update("results/reports/stage_05_merge_external_frames.json"),
    params:
        parameters=declared_parameters("fixed_attacks", "sweeps", "robust_hr", "pyaging"),
        io_args=" ".join(
            f"--input {name}=results/tables/in_repository/{name} "
            f"--output {name}=results/tables/{name}"
            for name in MERGED_TABLE_NAMES
        ),
    log:
        "results/logs/stage_05_merge_external_frames.log"
    shell:
        ".venv/bin/python -m hrgaming.producers.external_merge "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} {params.io_args} "
        "--input extended_data_figure_8_ph.csv={input.ph_source:q} "
        "--output extended_data_figure_8_ph.csv={output.ph_source:q} "
        "--output report={output.report:q} --log {log:q}"


rule derived_tables:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, ANALYSIS_DISPATCH_CODE, DERIVED_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        table="results/tables/all_gaming_results.csv",
    output:
        tables=[update(f"results/tables/{name}") for name in _DERIVED_TABLE_COLUMNS],
        report=update("results/reports/stage_05_calculate_derived_tables.json"),
    params:
        parameters=declared_parameters("quartiles", "fixed_attacks", "pyaging"),
        output_args=" ".join(
            "--output " + name + "=results/tables/" + name
            for name in _DERIVED_TABLE_COLUMNS
        ),
    log:
        "results/logs/stage_05_calculate_derived_tables.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage derived "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--input table={input.table:q} {params.output_args} "
        "--output report={output.report:q} --log {log:q}"


rule known_hr_simulation:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, ANALYSIS_DISPATCH_CODE, KNOWN_HR_CODE),
    output:
        tables=[
            update(f"results/tables/known_hr_simulation_{role}.csv")
            for role in ("truth", "replicates", "summary")
        ],
        report=update("results/reports/stage_05_calculate_known_hr_simulation.json"),
    params:
        parameters=known_hr_parameters(),
    # Snakemake evaluates this per job, so parsing the workflow needs no core count.
    threads: lambda wildcards: workflow.cores
    resources:
        mem_mb=6000,
    log:
        "results/logs/stage_05_calculate_known_hr_simulation.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli simulation "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--report {output.report:q} --table-dir results/tables "
        "--workers {threads} --log {log:q}"


rule frame_diagnostics:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, ANALYSIS_DISPATCH_CODE, DIAGNOSTICS_CODE),
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
    output:
        table=update("results/tables/frame_diagnostics.csv"),
        report=update("results/reports/stage_05_calculate_frame_diagnostics.json"),
    params:
        parameters=declared_parameters("tcga_skcm", "tcga_normal", "fixed_attacks", "cox_fit", "pyaging"),
    log:
        "results/logs/stage_05_calculate_frame_diagnostics.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli analysis --stage diagnostics "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--input adoption={input.adoption:q} --input population={input.population:q} "
        "--output table={output.table:q} --output report={output.report:q} --log {log:q}"
