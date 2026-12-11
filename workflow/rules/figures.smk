"""Publish the figure source data and the whole figure package, each in one transaction."""


rule figure_source_data:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, FIGURE_SOURCE_CODE),
        mapping=FIGURE_MAPPING_PATH,
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
        gaming="results/tables/all_gaming_results.csv",
        sweeps="results/tables/gaming_sweeps.csv",
        forest="results/tables/forest_hr_ci.csv",
        validation="results/tables/robust_validation.csv",
        r2d="results/tables/r2d_results.csv",
        known_hr_summary="results/tables/known_hr_simulation_summary.csv",
        known_hr_truth="results/tables/known_hr_simulation_truth.csv",
        ph="results/interim/figure_sources/extended_data_figure_8_ph.csv",
        leaderboard_entries="src/hrgaming/figures/assets/leaderboard/mf1_challenge_author_entries.csv",
        external=EXTERNAL_FRAME_INPUTS,
    output:
        shared=[update(path) for path in SHARED_FIGURE_SOURCES],
        atomic=[update(path) for path in MAIN_ATOMIC_DATA],
        readmes=[update(path) for path in MAIN_READMES],
        report=update("results/reports/stage_06_calculate_figure_source_data.json"),
    params:
        parameters=declared_parameters(
            "tcga_skcm", "tcga_normal", "fixed_attacks", "cox_fit", "robust_hr", "quartiles",
            "sweeps", "figure_data", "figure_illustration", "pyaging",
            "known_hr_simulation"
        ),
    log:
        "results/logs/stage_06_calculate_figure_source_data.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli figure-source "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--log {log:q}"


rule martingale_source_data:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FRAME_CODE, MARTINGALE_CODE),
        mapping=FIGURE_MAPPING_PATH,
        adoption=ADOPTION,
        population=POPULATION,
        frames=adopted_frames,
        external=EXTERNAL_FRAME_INPUTS,
    output:
        shared=[update(path) for path in MARTINGALE_SOURCES],
        atomic=[update(path) for path in MARTINGALE_ATOMIC_DATA],
        readme=update(MARTINGALE_README),
        report=update("results/reports/stage_06_calculate_martingale_source_data.json"),
    params:
        parameters=declared_parameters("tcga_skcm", "tcga_normal", "martingale", "figure_data", "pyaging"),
    log:
        "results/logs/stage_06_calculate_martingale_source_data.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli martingale-source "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--log {log:q}"


rule export_all_figure_parts:
    input:
        manifest=authenticated_manifest,
        code=code_inputs(COMMON_CODE, FIGURE_EXPORT_CODE),
        mapping=FIGURE_MAPPING_PATH,
        atomic=(*MAIN_ATOMIC_DATA, *MARTINGALE_ATOMIC_DATA),
    output:
        figures=[update(path) for path in FIGURE_EXPORTS],
        main1=update("results/reports/stage_07_export_main_figure_1_parts.json"),
        main2=update("results/reports/stage_07_export_main_figure_2_parts.json"),
        extended=update("results/reports/stage_07_export_extended_data_parts.json"),
        report=update("results/reports/stage_07_export_all_figure_parts.json"),
    params:
        parameters=declared_parameters(
            "fixed_attacks", "quartiles", "robust_hr", "sweeps", "figure_data",
            "figure_illustration", "martingale", "pyaging", "known_hr_simulation"
        ),
    log:
        "results/logs/stage_07_export_all_figure_parts.log"
    shell:
        ".venv/bin/python -m hrgaming.workflow_cli figures "
        "--parameters {params.parameters:q} --manifest {input.manifest:q} "
        "--log {log:q}"
