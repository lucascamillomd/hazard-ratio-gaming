"""Tests for the strict, typed dataset and scientific-analysis registries."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import pytest
import yaml

from hrgaming import configuration as config
from hrgaming.analysis_frames import declared_dataset_order

# config/datasets.yaml


def test_load_datasets_returns_all_typed_contracts():
    """The public dataset loader is the strict immutable registry API."""
    datasets = config.load_datasets()
    assert datasets == config.load_dataset_contracts(config.DEFAULT_DATASETS_PATH)
    assert set(datasets) == set(declared_dataset_order())
    assert len(datasets) == 10
    external = {"MESA_PROTEOME_T2D", "MESA_PROTEOME_AF", "MESA_RNA_T2D"}
    assert {
        dataset: contract.access["classification"]
        for dataset, contract in datasets.items()
        if contract.access["classification"] != "public"
    } == dict.fromkeys(external, "restricted")
    tcga = datasets["TCGA-SKCM"]
    assert tcga.modalities == ("dnam",)
    assert tcga.endpoint == "post_collection_survival"
    assert tcga.dependence is None
    normal = datasets["TCGA-NORMAL"]
    assert normal.modalities == ("transcriptomic",)
    assert normal.endpoint == "overall_survival_from_diagnosis"
    assert normal.dependence is None


# config/analysis/<concern>.yaml

_VALID_ANALYSIS_SECTIONS = {
    "cpgpt": {
        "seed": 42,
        "max_input_length": 10000,
        "precision": "32",
        "repeatability_dataset": "GSE224218",
        "repeatability_seed": 7,
    },
    "run": {"console_level": "INFO", "file_level": "DEBUG"},
    "figure_illustration": {
        "n": 39,
        "age_min": 50.0,
        "age_max": 90.0,
        "age_center": 70.0,
        "linear_coefficient": 0.035,
        "quadratic_coefficient": 0.0009,
        "sine_amplitude": 0.56,
        "sine_frequency": 1.31,
        "cosine_amplitude": 0.19,
        "cosine_frequency": 0.57,
        "selected_index": 22,
    },
    "fixed_attacks": {"monotone_variant": "log1p_x50", "age_blend_weight": 0.5},
    "robust_hr": {
        "age_basis_degree": 2,
        "quantile_min": 0.025,
        "quantile_max": 0.975,
        "quantile_count": 39,
        "solver_tolerance": 1e-9,
        "plateau_tolerance": 1e-7,
        "degeneracy_tolerance": 1e-12,
    },
    "martingale": {
        "base_seed": 1,
        "n_boot": 1,
        "n_bins": 2,
        "x_grid_size": 2,
        "lowess_fraction": 0.7,
        "lowess_robust_iterations": 0,
        "lowess_delta_fraction": 0.01,
        "grid_probability_min": 0.02,
        "grid_probability_max": 0.98,
        "bootstrap_interval_min": 2.5,
        "bootstrap_interval_max": 97.5,
    },
    "figure_data": {"worked_quantile_count": 201, "age_rank_bins": 16},
    "known_hr_simulation": {
        "seed": 42,
        "replicates": 2,
        "truth_cohort_n": 1000,
        "target_event_fraction": 0.35,
        "age_mean": 65.0,
        "age_sd": 10.0,
        "age_min": 40.0,
        "age_max": 90.0,
        "weibull_shape": 1.2,
        "age_log_hazard_per_year": 0.08,
        "base_linear": 1.0,
        "base_quadratic": 0.15,
        "high_collinearity_linear": 3.0,
        "misspecified_logistic_amplitude": 2.0,
        "misspecified_logistic_rate": 2.0,
        "misspecified_gamma_shape": 2.0,
        "misspecified_spread_log_slope": 0.3,
        "misspecified_hazard_curvature": 0.002,
        "misspecified_hazard_knot_age": 69.0,
        "effect_sweep_n": 300,
        "effect_sweep_true_hrs": [1.0, 1.5],
        "size_sweep_true_hr": 1.5,
        "size_sweep_ns": [100, 300],
        "stress_n": 300,
        "stress_true_hr": 1.5,
        "rejection_alpha": 0.05,
    },
    "sweeps": {
        "monotone_variants": ["identity", "log1p_x1"],
        "log1p_doses": [0, 1],
        "age_blend_weights": [0.0, 0.5],
        "age_blend_doses": [0.0, 0.5],
    },
    "quartiles": {"probabilities": [0.25, 0.5, 0.75]},
    "pyaging": {
        "revision": "main",
        "imputer_strategy": "median",
        "no_reference_clocks": ["phenoage", "cpgptgrimage3"],
        "tage_human_max_lifespan_years": 122.5,
        "tage_mouse_months_factor": 48,
        "modalities": {
            "dnam": ["altumage", "cpgptgrimage3"],
            "transcriptomic": ["tage_chronoage"],
            "bloodchem": ["phenoage"],
            "proteomic": ["organage_conventional"],
        },
        "cpgpt_proxy_features": {"head": ["age", "grimage2timp1", "cpgpt_il5"]},
        "precomputed": {
            "NHANES_DNAM": {
                "provider": "Synthetic provider release",
                "scores": [
                    {"clock": "horvath2013", "column": "HorvathAge"},
                    {"clock": "altumage", "column": "AltumAge"},
                ],
            }
        },
        "clocks": {
            "altumage": {
                "pyaging_name": "altumage",
                "modality": "dnam",
                "unit": "years",
                "orientation": 1,
            },
            "horvath2013": {
                "pyaging_name": None,
                "modality": "dnam",
                "unit": "years",
                "orientation": 1,
            },
            "cpgptgrimage3": {
                "pyaging_name": "cpgptgrimage3",
                "modality": "dnam",
                "unit": "years",
                "orientation": 1,
            },
            "tage_chronoage": {
                "pyaging_name": "tage",
                "modality": "transcriptomic",
                "unit": "human years",
                "orientation": 1,
            },
            "phenoage": {
                "pyaging_name": "phenoage",
                "modality": "bloodchem",
                "unit": "years",
                "orientation": 1,
            },
            "organage_conventional": {
                "pyaging_name": "organagechronologicalolink1500conventional",
                "modality": "proteomic",
                "unit": "years",
                "orientation": 1,
            },
        },
    },
    "tcga_normal": {
        "cdr_os_recommendation": {
            "TCGA-ACC": "recommended",
            "TCGA-BLCA": "recommended",
            "TCGA-BRCA": "caution",
            "TCGA-CESC": "recommended",
            "TCGA-CHOL": "recommended",
            "TCGA-COAD": "recommended",
            "TCGA-DLBC": "not_recommended",
            "TCGA-ESCA": "recommended",
            "TCGA-GBM": "recommended",
            "TCGA-HNSC": "recommended",
            "TCGA-KICH": "caution",
            "TCGA-KIRC": "recommended",
            "TCGA-KIRP": "recommended",
            "TCGA-LAML": "recommended",
            "TCGA-LGG": "caution",
            "TCGA-LIHC": "recommended",
            "TCGA-LUAD": "recommended",
            "TCGA-LUSC": "recommended",
            "TCGA-MESO": "recommended",
            "TCGA-OV": "recommended",
            "TCGA-PAAD": "recommended",
            "TCGA-PCPG": "not_recommended",
            "TCGA-PRAD": "caution",
            "TCGA-READ": "caution",
            "TCGA-SARC": "recommended",
            "TCGA-SKCM": "recommended",
            "TCGA-STAD": "recommended",
            "TCGA-TGCT": "not_recommended",
            "TCGA-THCA": "caution",
            "TCGA-THYM": "not_recommended",
            "TCGA-UCEC": "recommended",
            "TCGA-UCS": "recommended",
            "TCGA-UVM": "recommended",
        },
        "gdc_release": "46.0",
        "cdr_url": "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
        "cdr_sha256": "ea594c0fbb6731477c7ac511fab449ca9c38b0d42d269591ed9f5c4090e75a5a",
        "cdr_rows": 11160,
        "sample_type": "Solid Tissue Normal",
        "expected_rna_cases": 740,
        "expected_ambiguous_samples": 0,
        "expected_selected_cases": 740,
        "expected_cdr_matches": 723,
        "expected_scoring_cases": 718,
        "expected_scoring_events": 260,
        "expected_projects": 23,
        "screen_ledger_sha256": "41e4b6724389600ba1bfd0977ce0c76103382d643beefac65245e520827cd361",
        "screen_scores_sha256": "ec14fb86efa3fb0cbd040c29042c581329e2fe1017512868f4918eb6f7d0079d",
        "screen_sample_ids_sha256": (
            "383989137f4195724448d5ba082c87e84946d4bf3921340645ab2c7609fe8d06"
        ),
    },
    "tcga_skcm": {
        "sample_type_precedence": [
            "Primary Tumor",
            "Metastatic",
            "Additional Metastatic",
        ],
        "age_years_formula": "(-days_to_birth + days_to_collection) / 365.25",
        "death_time_days_formula": "days_to_death - days_to_collection",
        "censor_time_days_formula": "latest_valid_follow_up_day - days_to_collection",
        "ensembl_duplicate_aggregation": "sum",
        "expected_selected_cases": 469,
        "expected_scoring_cases": 273,
        "expected_scoring_events": 66,
    },
    "scope": {
        "expected_frames": 44,
        "expected_biological_cohorts": 7,
        "expected_arms": 10,
    },
    "cox_fit": {
        "rungs": [
            {"name": "default", "fit_options": None},
            {
                "name": "stable_step",
                "fit_options": {"step_size": 0.5, "max_steps": 500, "precision": 1e-9},
            },
            {
                "name": "high_precision",
                "fit_options": {"step_size": 0.1, "max_steps": 200000, "precision": 1e-12},
            },
            {
                "name": "ultra_stable",
                "fit_options": {"step_size": 0.05, "max_steps": 500000, "precision": 1e-12},
            },
            {
                "name": "micro_step",
                "fit_options": {"step_size": 0.01, "max_steps": 1000000, "precision": 1e-12},
            },
        ]
    },
}


def _write_analysis_yaml(tmp_path, sections: dict) -> Path:
    """Write one concern file per section and return the concern directory."""
    directory = tmp_path / "analysis"
    directory.mkdir()
    for name, values in sections.items():
        (directory / f"{name}.yaml").write_text(yaml.safe_dump({name: values}), encoding="utf-8")
    return directory


def _versioned_sections() -> dict:
    """Return the merged versioned concern sections of this repository."""
    return {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))[path.stem]
        for path in config.analysis_config_paths()
    }


def _valid_sections() -> dict:
    """Return an independent deep copy of the minimal valid concern sections."""
    return json.loads(json.dumps(_VALID_ANALYSIS_SECTIONS))


def test_load_analysis_returns_frozen_typed_sections_and_nested_values():
    """Every declared section loads typed; replacing any value fails instead of mutating a run."""
    analysis = config.load_analysis()
    assert isinstance(analysis, config.AnalysisConfig)
    assert isinstance(analysis.fixed_attacks, config.FixedAttacksConfig)
    assert isinstance(analysis.robust_hr, config.RobustHrConfig)
    assert isinstance(analysis.martingale, config.MartingaleConfig)
    assert isinstance(analysis.quartiles, config.QuartilesConfig)
    assert isinstance(analysis.pyaging, config.PyagingConfig)
    assert isinstance(analysis.cox_fit, config.CoxFitConfig)
    assert isinstance(analysis.known_hr_simulation, config.KnownHrSimulationConfig)
    assert analysis.cpgpt == config.CpGPTConfig(
        seed=42,
        max_input_length=10000,
        precision="32",
        repeatability_dataset="GSE224218",
        repeatability_seed=7,
    )
    assert analysis.run == config.LoggingConfig(console_level="INFO", file_level="DEBUG")
    assert analysis.martingale.base_seed == 42
    assert analysis.quartiles.probabilities == (0.25, 0.5, 0.75)
    assert analysis.pyaging.modalities["bloodchem"] == ("phenoage", "kdm", "hd", "linage2")
    assert {field.name for field in fields(analysis)} == {
        "cpgpt",
        "figure_illustration",
        "run",
        "fixed_attacks",
        "robust_hr",
        "martingale",
        "sweeps",
        "figure_data",
        "quartiles",
        "scope",
        "pyaging",
        "tcga_skcm",
        "tcga_normal",
        "cox_fit",
        "known_hr_simulation",
        "source_files",
        "effective_sha256",
        "overrides",
    }
    with pytest.raises(FrozenInstanceError):
        analysis.martingale.base_seed = 7  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        analysis.cpgpt.seed = 7  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        analysis.known_hr_simulation.replicates = 7  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        analysis.pyaging.modalities["bloodchem"] = ("kdm",)  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        analysis.pyaging.clocks["kdm"] = analysis.pyaging.clocks["hd"]  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        analysis.pyaging.clocks["kdm"].orientation = -1  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("cpgpt", "seed", 7),
        ("cpgpt", "max_input_length", 2048),
        ("cpgpt", "precision", "16-mixed"),
        ("martingale", "n_boot", 20),
    ],
)
def test_scientific_runtime_overrides_are_rejected(section, field, value):
    """Versioned YAML is the only scientific setting owner."""
    analysis = config.load_analysis()
    with pytest.raises(ValueError, match="override"):
        analysis.override(section, field, value, source="command_line")
    with pytest.raises(ValueError, match="override"):
        analysis.materialize(
            (
                {
                    "section": section,
                    "field": field,
                    "configured_value": getattr(getattr(analysis, section), field),
                    "effective_value": value,
                    "source": "command_line",
                },
            )
        )


def test_versioned_values_match_pinned_effective_values():
    """The concern files hold exactly the pinned effective analysis values."""
    pinned = Path(__file__).parent / "fixtures/analysis_effective_values.json"
    assert _versioned_sections() == json.loads(pinned.read_text(encoding="utf-8"))


def test_load_analysis_rejects_missing_section_mapping(tmp_path):
    """A recorded value set without one concern section must raise."""
    sections = {k: v for k, v in _VALID_ANALYSIS_SECTIONS.items() if k != "quartiles"}
    with pytest.raises(ValueError, match="required"):
        config.analysis_from_values(sections, source_files={})


_REQUIRED_ANALYSIS_FIELDS = [
    (section, field) for section, fields in _VALID_ANALYSIS_SECTIONS.items() for field in fields
]


def test_load_analysis_fails_on_missing_field(tmp_path):
    """Dropping any single required field from any section must raise."""
    for index, (section, field) in enumerate(_REQUIRED_ANALYSIS_FIELDS):
        sections = {k: dict(v) for k, v in _VALID_ANALYSIS_SECTIONS.items()}
        del sections[section][field]
        case_dir = tmp_path / str(index)
        case_dir.mkdir()
        bad = _write_analysis_yaml(case_dir, sections)
        with pytest.raises(ValueError, match="required|" + field):
            config.load_analysis(bad)


def test_tcga_analysis_config_has_no_result_affecting_defaults():
    """The validated TCGA section carries every approved result-affecting value."""
    tcga = config.load_analysis().tcga_skcm
    assert tcga.sample_type_precedence == (
        "Primary Tumor",
        "Metastatic",
        "Additional Metastatic",
    )
    assert tcga.age_years_formula == "(-days_to_birth + days_to_collection) / 365.25"
    assert tcga.death_time_days_formula == "days_to_death - days_to_collection"
    assert tcga.censor_time_days_formula == "latest_valid_follow_up_day - days_to_collection"
    assert tcga.expected_selected_cases == 469
    assert tcga.expected_scoring_cases == 273
    assert tcga.expected_scoring_events == 66
    scope = config.load_analysis().scope
    assert scope.expected_biological_cohorts == 7
    assert scope.expected_arms == 10
    assert scope.expected_frames == 44


# The configuration keeps pyaging 0.5.7's Pasta scale (output constant -4.76348), and
# the unit label records it.
PASTA_UNIT = (
    "Pasta age score on the pyaging 0.5.7 scale (output constant -4.7635, "
    "biolearn/bioRxiv v1; 0.528x the scale of the current Pasta package)"
)
_PYAGING_CLOCK_CONTRACT = {
    "altumage": ("altumage", "dnam", "years"),
    "pchorvath2013": ("pchorvath2013", "dnam", "years"),
    "pcphenoage": ("pcphenoage", "dnam", "years"),
    "grimage2": ("grimage2", "dnam", "years"),
    "systemsage": ("systemsage", "dnam", "years"),
    "dunedinpace": ("dunedinpace", "dnam", "biological years per chronological year"),
    "cpgptgrimage3": ("cpgptgrimage3", "dnam", "years"),
    "tage_chronoage": ("tage", "transcriptomic", "human years"),
    "tage_mortality": ("tagemortality", "transcriptomic", "log10 hazard ratio"),
    "pasta_reg": ("reg", "transcriptomic", "years"),
    "pasta": ("pasta", "transcriptomic", PASTA_UNIT),
    "phenoage": ("phenoage", "bloodchem", "years"),
    "kdm": ("kdmage", "bloodchem", "years"),
    "hd": ("homeostaticdysregulation", "bloodchem", "unitless log Mahalanobis distance"),
    "linage2": ("linage2", "bloodchem", "years"),
    "organage_conventional": ("organagechronologicalolink1500conventional", "proteomic", "years"),
    "organage_conventional_mortality": (
        "organagemortalityolink1500conventional",
        "proteomic",
        "relative natural-log mortality hazard",
    ),
    "organage_organismal": ("organagechronologicalolink1500organismal", "proteomic", "years"),
    "organage_organismal_mortality": (
        "organagemortalityolink1500organismal",
        "proteomic",
        "relative natural-log mortality hazard",
    ),
    "horvath2013": (None, "dnam", "years"),
    "dnamphenoage": (None, "dnam", "years"),
    "dunedinpoam": (None, "dnam", "biological years per chronological year"),
}


def test_proteomic_modality_loads(tmp_path):
    """The four OrganAge clocks validate under ``proteomic``; a fifth modality name still fails."""
    pyaging = config.load_analysis().pyaging
    assert pyaging.modalities["proteomic"] == (
        "organage_conventional",
        "organage_conventional_mortality",
        "organage_organismal",
        "organage_organismal_mortality",
    )
    assert {pyaging.clocks[clock].modality for clock in pyaging.modalities["proteomic"]} == {
        "proteomic"
    }
    (tmp_path / "list").mkdir()
    (tmp_path / "clock").mkdir()
    sections = _valid_sections()
    _set(("pyaging", "modalities", "metabolomic"), ["organage_conventional"])(sections)
    with pytest.raises(ValueError, match="modalities"):
        config.load_analysis(_write_analysis_yaml(tmp_path / "list", sections))
    sections = _valid_sections()
    _set(("pyaging", "clocks", "organage_conventional", "modality"), "metabolomic")(sections)
    with pytest.raises(ValueError, match="modality"):
        config.load_analysis(_write_analysis_yaml(tmp_path / "clock", sections))


def test_pyaging_concern_loads_exact_clock_contract():
    """``pyaging.yaml`` owns all 22 repository clock ids, names, units, and orientations.

    pyaging scores nineteen of them. NHANES_DNAM's four are NCHS's precomputed scores,
    and three of those clocks have no pyaging model.
    """
    pyaging = config.load_analysis().pyaging
    assert pyaging.revision == "main"
    assert pyaging.imputer_strategy == "median"
    assert pyaging.no_reference_clocks == ("phenoage", "cpgptgrimage3")
    assert pyaging.tage_human_max_lifespan_years == 122.5
    assert pyaging.tage_mouse_months_factor == 48
    assert dict(pyaging.clocks) == {
        clock: config.ClockSpec(pyaging_name=name, modality=modality, unit=unit, orientation=1)
        for clock, (name, modality, unit) in _PYAGING_CLOCK_CONTRACT.items()
    }
    assert {spec.orientation for spec in pyaging.clocks.values()} == {1}
    assert dict(pyaging.modalities) == {
        "dnam": (
            "altumage",
            "pchorvath2013",
            "pcphenoage",
            "grimage2",
            "systemsage",
            "dunedinpace",
            "cpgptgrimage3",
        ),
        "transcriptomic": ("tage_mortality", "tage_chronoage", "pasta_reg", "pasta"),
        "bloodchem": ("phenoage", "kdm", "hd", "linage2"),
        "proteomic": (
            "organage_conventional",
            "organage_conventional_mortality",
            "organage_organismal",
            "organage_organismal_mortality",
        ),
    }
    assert list(pyaging.modalities) == ["dnam", "transcriptomic", "bloodchem", "proteomic"]
    assert dict(pyaging.precomputed) == {
        "NHANES_DNAM": config.PrecomputedScores(
            provider=(
                "NCHS public-use NHANES 1999-2002 DNA methylation epigenetic biomarkers "
                "(dnmepi.sas7bdat, published 2024-07-31), computed by NCHS from whole-blood "
                "Illumina EPIC v1 arrays"
            ),
            scores=(
                config.PrecomputedScore("horvath2013", "HorvathAge"),
                config.PrecomputedScore("dnamphenoage", "PhenoAge"),
                config.PrecomputedScore("grimage2", "GrimAge2Mort"),
                config.PrecomputedScore("dunedinpoam", "DunedinPoAm"),
            ),
        )
    }
    assert len(pyaging.scored_clocks) == 19
    with pytest.raises(ValueError, match="precomputed"):
        pyaging.model_name("horvath2013")


# CpGPTGrimAge3's head inputs in pyaging 0.5.7's cpgptgrimage3 model-feature order.
_CPGPT_HEAD = (
    "age",
    "grimage2timp1",
    "grimage2packyrs",
    "grimage2logcrp",
    "grimage2adm",
    "grimage2leptin",
    "grimage2gdf15",
    "cpgpt_s100a9",
    "cpgpt_tnfrsf13c",
    "cpgpt_tgfb1",
    "cpgpt_tek",
    "cpgpt_ccl14",
    "cpgpt_tnfsf15",
    "cpgpt_lilrb2",
    "cpgpt_tnf",
    "cpgpt_chit1",
    "cpgpt_postn",
    "cpgpt_il34",
    "cpgpt_pdcd1",
    "grimage2pai1",
    "cpgpt_cst3",
    "cpgpt_cxcl2",
    "cpgpt_gzma",
    "cpgpt_il5",
)


def test_pyaging_concern_owns_the_cpgpt_proxy_feature_contract():
    """``pyaging.yaml`` records the 24 head inputs: age, 7 GrimAge2 and 16 CpGPT proxies."""
    features = config.load_analysis().pyaging.cpgpt_proxy_features
    assert isinstance(features, config.CpGPTProxyFeatures)
    assert features.head == _CPGPT_HEAD
    assert features.grimage2 == (
        "grimage2timp1",
        "grimage2packyrs",
        "grimage2logcrp",
        "grimage2adm",
        "grimage2leptin",
        "grimage2gdf15",
        "grimage2pai1",
    )
    assert len(features.proteins) == 16
    assert all(name.startswith("cpgpt_") for name in features.proteins)


def _set(path: tuple[str, ...], value: object):
    """Return a mutation that replaces one nested value of the merged sections."""

    def mutate(sections: dict) -> None:
        *parents, leaf = path
        target = sections
        for key in parents:
            target = target[key]
        target[leaf] = value

    return mutate


def _invalid(path: tuple[str, ...], value: object, match: str | None = None):
    """One malformed concern value and the message the strict loader must name."""
    return pytest.param(path, value, match or path[-1], id=f"{'.'.join(path)}={value!r}")


_INVALID_SECTION_VALUES = [
    # Runtime sections are exact rather than case-normalized or loosely coerced.
    _invalid(("cpgpt", "seed"), True),
    _invalid(("cpgpt", "seed"), -1),
    _invalid(("cpgpt", "max_input_length"), True),
    _invalid(("cpgpt", "max_input_length"), 0),
    _invalid(("cpgpt", "precision"), " 32"),
    _invalid(("cpgpt", "precision"), "16"),
    _invalid(("cpgpt", "repeatability_dataset"), ""),
    _invalid(("cpgpt", "repeatability_seed"), True),
    _invalid(("cpgpt", "repeatability_seed"), 42),
    _invalid(("run", "console_level"), "info"),
    _invalid(("run", "console_level"), " INFO"),
    _invalid(("run", "file_level"), "VERBOSE"),
    # Scientific categories, types, ranges, and cross-field relations must match exactly.
    _invalid(("fixed_attacks", "monotone_variant"), "not_a_variant"),
    _invalid(("fixed_attacks", "bogus"), 1, "unknown"),
    _invalid(("fixed_attacks", "age_blend_weight"), True, "age_blend_weight|rungs|fit_options"),
    _invalid(("robust_hr", "age_basis_degree"), 1, "age_basis_degree|rungs|fit_options"),
    _invalid(("robust_hr", "quantile_count"), True, "quantile_count|rungs|fit_options"),
    _invalid(("robust_hr", "quantile_min"), 0, "quantile_min|rungs|fit_options"),
    _invalid(("robust_hr", "quantile_max"), 1, "quantile_max|rungs|fit_options"),
    _invalid(("robust_hr", "solver_tolerance"), 0, "solver_tolerance|rungs|fit_options"),
    _invalid(("robust_hr", "plateau_tolerance"), -1, "plateau_tolerance|rungs|fit_options"),
    _invalid(
        ("robust_hr", "degeneracy_tolerance"), False, "degeneracy_tolerance|rungs|fit_options"
    ),
    _invalid(("martingale", "n_boot"), 0, "n_boot|rungs|fit_options"),
    _invalid(("martingale", "lowess_fraction"), 0, "lowess_fraction|sweeps|martingale"),
    _invalid(("martingale", "grid_probability_min"), 1, "grid_probability_min|sweeps|martingale"),
    _invalid(
        ("martingale", "bootstrap_interval_max"), 2.5, "bootstrap_interval_max|sweeps|martingale"
    ),
    _invalid(("quartiles", "probabilities"), [0.5, 0.25, 0.75], "probabilities|rungs|fit_options"),
    _invalid(
        ("sweeps", "monotone_variants"),
        ["identity", "identity"],
        "monotone_variants|sweeps|martingale",
    ),
    _invalid(("sweeps", "log1p_doses"), [1, 0], "log1p_doses|sweeps|martingale"),
    _invalid(("sweeps", "age_blend_weights"), [0.0, 1.0], "age_blend_weights|sweeps|martingale"),
    _invalid(("sweeps", "age_blend_doses"), [0.5, 0.5], "age_blend_doses|sweeps|martingale"),
    _invalid(("figure_illustration", "selected_index"), 39),
    # The known-HR simulation needs closed keys, positive counts, and a coherent design.
    _invalid(("known_hr_simulation", "bogus"), 1, "unknown"),
    _invalid(("known_hr_simulation", "seed"), True),
    _invalid(("known_hr_simulation", "seed"), -1),
    _invalid(("known_hr_simulation", "replicates"), 0),
    _invalid(("known_hr_simulation", "replicates"), 1.5),
    _invalid(("known_hr_simulation", "truth_cohort_n"), 0),
    _invalid(("known_hr_simulation", "effect_sweep_n"), 0),
    _invalid(("known_hr_simulation", "stress_n"), 0),
    _invalid(("known_hr_simulation", "target_event_fraction"), 0.0),
    _invalid(("known_hr_simulation", "target_event_fraction"), 1.0),
    _invalid(("known_hr_simulation", "target_event_fraction"), -0.2),
    _invalid(("known_hr_simulation", "age_sd"), 0.0),
    _invalid(("known_hr_simulation", "age_min"), 90.0, "age_min|age_max"),
    _invalid(("known_hr_simulation", "age_min"), 95.0, "age_min|age_max"),
    _invalid(("known_hr_simulation", "weibull_shape"), 0.0),
    _invalid(("known_hr_simulation", "misspecified_gamma_shape"), -2.0),
    _invalid(("known_hr_simulation", "base_linear"), True),
    _invalid(("known_hr_simulation", "age_log_hazard_per_year"), ".08"),
    _invalid(("known_hr_simulation", "size_sweep_ns"), [0, 300]),
    _invalid(("known_hr_simulation", "size_sweep_ns"), [-100, 300]),
    _invalid(("known_hr_simulation", "size_sweep_ns"), [100, 100]),
    _invalid(("known_hr_simulation", "size_sweep_ns"), []),
    _invalid(("known_hr_simulation", "size_sweep_ns"), [100, 300.5]),
    _invalid(("known_hr_simulation", "effect_sweep_true_hrs"), [0.0, 1.5]),
    _invalid(("known_hr_simulation", "effect_sweep_true_hrs"), [-1.0, 1.5]),
    _invalid(("known_hr_simulation", "effect_sweep_true_hrs"), [1.5, 1.5]),
    _invalid(("known_hr_simulation", "effect_sweep_true_hrs"), []),
    _invalid(("known_hr_simulation", "size_sweep_true_hr"), 1.75),
    _invalid(("known_hr_simulation", "effect_sweep_n"), 500),
    _invalid(("known_hr_simulation", "stress_true_hr"), 0.0),
    _invalid(("known_hr_simulation", "rejection_alpha"), 0.0),
    _invalid(("known_hr_simulation", "rejection_alpha"), 1.0),
    _invalid(("scope", "expected_frames"), True, "expected_frames|rungs|fit_options"),
    _invalid(("cox_fit", "rungs"), [{"name": "default", "fit_options": {}}], "rungs|fit_options"),
    # TCGA-SKCM rejects invalid values and plausible but unauthorized result-affecting drift.
    _invalid(("tcga_skcm", "ensembl_duplicate_aggregation"), "mean"),
    _invalid(("tcga_skcm", "expected_selected_cases"), 0),
    _invalid(("tcga_skcm", "expected_scoring_cases"), 0),
    _invalid(("tcga_skcm", "expected_scoring_events"), 0),
    _invalid(
        ("tcga_skcm", "sample_type_precedence"),
        ["Metastatic", "Primary Tumor", "Additional Metastatic"],
    ),
    _invalid(("tcga_skcm", "age_years_formula"), "(-days_to_birth + days_to_collection) / 365"),
    _invalid(("tcga_skcm", "death_time_days_formula"), "days_to_death"),
    _invalid(("tcga_skcm", "censor_time_days_formula"), "latest_valid_follow_up_day"),
    _invalid(("tcga_skcm", "expected_selected_cases"), 468),
    _invalid(("tcga_skcm", "expected_scoring_cases"), 272),
    _invalid(("tcga_skcm", "expected_scoring_events"), 65),
    # The pyaging orientation and imputation are fixed before any data are seen.
    _invalid(
        ("pyaging", "tage_human_max_lifespan_years"),
        0,
        "tage_human_max_lifespan_years|rungs|fit_options",
    ),
    _invalid(
        ("pyaging", "tage_mouse_months_factor"), True, "tage_mouse_months_factor|rungs|fit_options"
    ),
    _invalid(
        ("pyaging", "no_reference_clocks"),
        ["unknown_clock"],
        "no_reference_clocks|rungs|fit_options",
    ),
    _invalid(("pyaging", "clocks", "altumage", "orientation"), -1),
    _invalid(("pyaging", "imputer_strategy"), "mean"),
    # Modality lists name declared clocks of that modality, each exactly once.
    _invalid(
        ("pyaging", "modalities", "dnam"),
        ["altumage", "cpgptgrimage3", "unknown_clock"],
        "undeclared clock",
    ),
    _invalid(
        ("pyaging", "modalities"),
        {
            "dnam": ["altumage", "cpgptgrimage3", "phenoage"],
            "transcriptomic": ["tage_chronoage"],
            "bloodchem": ["phenoage"],
            "proteomic": ["organage_conventional"],
        },
        "modality",
    ),
    _invalid(("pyaging", "modalities", "dnam"), ["altumage"], "cpgptgrimage3"),
    # Precomputed clocks have no pyaging model and are read only from their provider.
    _invalid(
        ("pyaging", "modalities", "dnam"),
        ["altumage", "cpgptgrimage3", "horvath2013"],
        "without a pyaging model",
    ),
    _invalid(("pyaging", "precomputed"), {}, "neither listed under a modality nor precomputed"),
    _invalid(
        ("pyaging", "clocks", "horvath2013", "pyaging_name"),
        "horvath2013",
        "with a pyaging model must be listed",
    ),
    _invalid(("pyaging", "no_reference_clocks"), ["horvath2013"], "does not score"),
    _invalid(
        ("pyaging", "precomputed", "NHANES_DNAM", "scores"),
        [{"clock": "unknown_clock", "column": "X"}, {"clock": "horvath2013", "column": "Y"}],
        "undeclared clock",
    ),
    _invalid(
        ("pyaging", "precomputed", "NHANES_DNAM", "scores"),
        [{"clock": "horvath2013", "column": "X"}, {"clock": "altumage", "column": "X"}],
        "distinct source columns",
    ),
    _invalid(
        ("pyaging", "precomputed", "NHANES_DNAM", "scores"),
        [{"clock": "horvath2013", "column": "X"}, {"clock": "phenoage", "column": "Y"}],
        "one modality",
    ),
    _invalid(
        ("pyaging", "precomputed", "NHANES_DNAM", "scores"),
        [{"clock": "horvath2013", "column": "X", "unit": "years"}],
        "scores|unknown key|Additional properties",
    ),
    # The CpGPT head starts with age and holds only GrimAge2 and CpGPT proxies, once each.
    _invalid(
        ("pyaging", "cpgpt_proxy_features", "head"),
        ["grimage2timp1", "age", "cpgpt_il5"],
        "start with age",
    ),
    _invalid(
        ("pyaging", "cpgpt_proxy_features", "head"),
        ["age", "grimage2timp1", "cg00000029"],
        "not proxies",
    ),
    _invalid(
        ("pyaging", "cpgpt_proxy_features", "head"),
        ["age", "grimage2timp1", "grimage2adm"],
        "CpGPT proxies",
    ),
    _invalid(
        ("pyaging", "cpgpt_proxy_features", "head"),
        ["age", "grimage2timp1", "cpgpt_il5", "cpgpt_il5"],
        "non-unique",
    ),
]


def test_analysis_loader_rejects_invalid_section_values(tmp_path):
    """Malformed, unknown, or unauthorized scientific settings fail before any computation."""
    for index, case in enumerate(_INVALID_SECTION_VALUES):
        path, value, match = case.values
        sections = _valid_sections()
        _set(path, value)(sections)
        case_dir = tmp_path / str(index)
        case_dir.mkdir()
        with pytest.raises(ValueError, match=match):
            config.load_analysis(_write_analysis_yaml(case_dir, sections))


def test_declared_numerical_grids_match_the_versioned_choices():
    """The sweep grids, diagnostic settings, quartiles, and schematic are exact."""
    analysis = config.load_analysis()
    assert analysis.sweeps.monotone_variants == (
        "identity",
        "log1p_x1",
        "log1p_x2",
        "log1p_x5",
        "log1p_x10",
        "log1p_x20",
        "log1p_x50",
        "log1p_x100",
        "power_root_0.5",
        "power_root_0.25",
        "power_root_0.1",
        "power_root_0.05",
        "power_root_0.01",
        "logistic_x5",
        "logistic_x20",
        "logistic_x100",
        "rank_gauss",
    )
    assert analysis.sweeps.log1p_doses == (0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100)
    assert analysis.sweeps.age_blend_weights == (0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999)
    assert analysis.sweeps.age_blend_doses == (
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.85,
        0.9,
        0.925,
        0.95,
        0.97,
        0.98,
        0.99,
        0.995,
        0.999,
    )
    assert analysis.martingale == config.MartingaleConfig(
        base_seed=42,
        n_boot=200,
        n_bins=20,
        x_grid_size=80,
        lowess_fraction=0.7,
        lowess_robust_iterations=0,
        lowess_delta_fraction=0.01,
        grid_probability_min=0.02,
        grid_probability_max=0.98,
        bootstrap_interval_min=2.5,
        bootstrap_interval_max=97.5,
    )
    assert analysis.quartiles.probabilities == (0.25, 0.5, 0.75)
    assert analysis.figure_illustration.n == 39
    assert analysis.figure_illustration.selected_index == 22


def test_known_hr_simulation_loads_the_declared_design():
    """The known-HR simulation concern holds exactly the declared typed design."""
    simulation = config.load_analysis().known_hr_simulation
    assert simulation == config.KnownHrSimulationConfig(
        seed=42,
        replicates=400,
        truth_cohort_n=200000,
        target_event_fraction=0.35,
        age_mean=65.0,
        age_sd=10.0,
        age_min=40.0,
        age_max=90.0,
        weibull_shape=1.2,
        age_log_hazard_per_year=0.08,
        base_linear=1.0,
        base_quadratic=0.15,
        high_collinearity_linear=3.0,
        misspecified_logistic_amplitude=2.0,
        misspecified_logistic_rate=2.0,
        misspecified_gamma_shape=2.0,
        misspecified_spread_log_slope=0.3,
        misspecified_hazard_curvature=0.002,
        misspecified_hazard_knot_age=69.0,
        effect_sweep_n=300,
        effect_sweep_true_hrs=(1.0, 1.25, 1.5, 2.0, 3.0),
        size_sweep_true_hr=1.5,
        size_sweep_ns=(100, 300, 1000, 3000),
        stress_n=300,
        stress_true_hr=1.5,
        rejection_alpha=0.05,
    )
    integers = {"seed", "replicates", "truth_cohort_n", "effect_sweep_n", "stress_n"}
    for field in fields(simulation):
        value = getattr(simulation, field.name)
        if field.name in integers:
            assert type(value) is int, field.name
        elif field.name == "size_sweep_ns":
            assert isinstance(value, tuple) and all(type(x) is int for x in value)
        elif field.name == "effect_sweep_true_hrs":
            assert isinstance(value, tuple) and all(type(x) is float for x in value)
        else:
            assert type(value) is float, field.name
    assert "known_hr_simulation" in config.ANALYSIS_CONCERNS
    assert config.load_analysis().source_files["config/analysis/known_hr_simulation.yaml"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        pytest.param({"replicates": 0}, "replicates", id="no-replicates"),
        pytest.param({"age_min": 90.0}, "age_min", id="empty-age-range"),
        pytest.param({"target_event_fraction": 1.0}, "target_event_fraction", id="all-events"),
        pytest.param({"size_sweep_ns": (100, 100)}, "size_sweep_ns", id="repeated-size"),
        pytest.param({"size_sweep_ns": (0, 300)}, "size_sweep_ns", id="empty-size"),
        pytest.param(
            {"effect_sweep_true_hrs": (1.0, 1.0, 1.5)}, "effect_sweep_true_hrs", id="repeated-hr"
        ),
        pytest.param(
            {"effect_sweep_true_hrs": (0.0, 1.5)}, "effect_sweep_true_hrs", id="nonpositive-hr"
        ),
        pytest.param({"size_sweep_true_hr": 1.75}, "size_sweep_true_hr", id="size-hr-outside"),
        pytest.param({"effect_sweep_n": 500}, "effect_sweep_n", id="effect-n-outside"),
    ],
)
def test_known_hr_simulation_rejects_incoherent_direct_construction(change, match):
    """Direct construction enforces the same design relations as YAML loading."""
    simulation = config.load_analysis().known_hr_simulation
    with pytest.raises(ValueError, match=match):
        replace(simulation, **change)


def test_tcga_normal_config_binds_the_screen_and_cdr_contract():
    """The typed immutable concern retains the approved cohort and source identities."""
    tcga = config.load_analysis().tcga_normal
    assert isinstance(tcga, config.TcgaNormalAnalysisConfig)
    assert {field.name: getattr(tcga, field.name) for field in fields(tcga)} == (
        _VALID_ANALYSIS_SECTIONS["tcga_normal"]
    )
    assert tcga.expected_scoring_cases == 718
    assert tcga.expected_scoring_events == 260
    with pytest.raises(FrozenInstanceError):
        tcga.expected_scoring_cases = 1  # ty: ignore[invalid-assignment]
