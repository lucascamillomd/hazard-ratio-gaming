"""Contracts for each figure-data owner's README, derived from the figure identifier mapping."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from hrgaming.figures.common.part_contract import load_figure_identifier_mapping

CONTRACT_BEGIN = "<!-- BEGIN MAPPING-DERIVED SOURCE DATA CONTRACT -->"
CONTRACT_END = "<!-- END MAPPING-DERIVED SOURCE DATA CONTRACT -->"

_PRODUCER_BY_ASSET = MappingProxyType(
    {
        "main_figure_1_worked_example.csv": "06.calculate_figure_source_data",
        "main_figure_1_age_blend_residual.csv": "06.calculate_figure_source_data",
        "main_figure_2_robust_schematic.csv": "06.calculate_figure_source_data",
        "main_figure_2_effects.csv": "06.calculate_figure_source_data",
        "main_figure_2_robust_summary.csv": "06.calculate_figure_source_data",
        "extended_data_figure_2_dose_detail.csv": "06.calculate_figure_source_data",
        "extended_data_figure_2_dose_summary.csv": "06.calculate_figure_source_data",
        "extended_data_figure_1_candidate_grid.csv": "06.calculate_figure_source_data",
        "extended_data_figure_7_intervals.csv": "06.calculate_figure_source_data",
        "extended_data_figure_6_estimator_comparison.csv": "06.calculate_figure_source_data",
        "extended_data_figure_3_dose_detail.csv": "06.calculate_figure_source_data",
        "extended_data_figure_3_dose_summary.csv": "06.calculate_figure_source_data",
        "extended_data_figure_3_effects.csv": "06.calculate_figure_source_data",
        "extended_data_figure_5_known_hr.csv": "06.calculate_figure_source_data",
        "extended_data_figure_8_ph.csv": "05.merge_external_frames",
        "extended_data_figure_9_martingale_bins.csv": ("06.calculate_martingale_source_data"),
        "extended_data_figure_9_martingale_smooths.csv": ("06.calculate_martingale_source_data"),
        "extended_data_figure_9_martingale_effective_config.json": (
            "06.calculate_martingale_source_data"
        ),
    }
)


def require_source_data_producer(asset: str, producer: str) -> None:
    """Require ``producer`` to be the producer this module declares for ``asset``."""
    if _PRODUCER_BY_ASSET.get(asset) != producer:
        raise ValueError("source-data producer does not match the canonical contract")


def source_data_readme_contracts() -> MappingProxyType[str, dict[str, Any]]:
    """Return each owner group's README contract, derived from the validated mapping."""
    mapping = load_figure_identifier_mapping()
    contracts: dict[str, dict[str, Any]] = {}
    for group in mapping.groups:
        owner = group.key
        references = tuple(
            dict.fromkeys(
                PurePosixPath(path).relative_to("results/figure_data").as_posix()
                for path in group.source_data_paths
            )
        )
        owned = tuple(path for path in references if PurePosixPath(path).parts[0] == owner)
        assets = tuple(asset.key for asset in mapping.assets if asset.group == owner)
        producer = (
            "06.calculate_martingale_source_data"
            if owner == "extended_data_figure_9"
            else "06.calculate_figure_source_data"
        )
        producers = {path: producer for path in owned}
        contracts[owner] = {
            "mapping_version": mapping.mapping_version,
            "group": owner,
            "selection_status": mapping.selection_status,
            "assets": list(assets),
            "owned_payloads": list(owned),
            "producers": producers,
            "shared_references": [],
        }
    if len(contracts) != 11:
        raise ValueError("source-data mapping must derive exactly eleven README contracts")
    declared_payloads = {
        path for contract in contracts.values() for path in contract["owned_payloads"]
    }
    mapped_payloads = {
        PurePosixPath(path).relative_to("results/figure_data").as_posix()
        for asset in mapping.assets
        for path in asset.source_data_paths
    }
    from hrgaming.figures.common.registry import expected_figure_data_files

    expected = expected_figure_data_files()
    if declared_payloads != mapped_payloads or len(declared_payloads) != expected:
        raise ValueError(f"atomic figure-data README declarations must cover {expected} owners")
    return MappingProxyType(contracts)


def canonical_source_readme_paths() -> frozenset[str]:
    """Return the repository-relative README path of every owner group."""
    return frozenset(
        f"results/figure_data/{group}/README.md" for group in source_data_readme_contracts()
    )


def render_contract_block(contract: dict[str, Any]) -> str:
    """Render one machine-readable README block with deterministic JSON."""
    payload = json.dumps(contract, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return f"{CONTRACT_BEGIN}\n```json\n{payload}\n```\n{CONTRACT_END}"


def parse_contract_block(text: str) -> dict[str, Any]:
    """Parse one contract block, rejecting duplicate blocks, unknown text and malformed JSON."""
    if text.count(CONTRACT_BEGIN) != 1 or text.count(CONTRACT_END) != 1:
        raise ValueError("source-data README must contain exactly one mapping contract block")
    body = text.split(CONTRACT_BEGIN, 1)[1].split(CONTRACT_END, 1)[0]
    if not body.startswith("\n```json\n") or not body.endswith("\n```\n"):
        raise ValueError("source-data README mapping contract block is malformed")
    payload = body.removeprefix("\n```json\n").removesuffix("\n```\n")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("source-data README mapping contract has duplicate keys")
            result[key] = value
        return result

    try:
        parsed = json.loads(payload, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("source-data README mapping contract is invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("source-data README mapping contract must be an object")
    return parsed


_SCIENTIFIC_NOTES: dict[str, tuple[str, str, str, str]] = {
    "main_figure_1": (
        "MF1 analytic_log_HR is natural log HR; analytic_HR is unavailable with "
        "log_only_overflow status beyond float64; analytic_p is the invariant original "
        "Wald P. Direct numerical columns are retained. Score and score quantiles "
        "retain raw units; standardized scores and age-orthogonal residuals use population SD "
        "(ddof=0); normalized_density is unitless (peak 1); age is years, rank and Harrell's C "
        "are unitless, and n/n_events are counts. Context rows include the 44 original clock "
        "HRs, public Synapse syn61832897 author entries, NHANES III PhenoAge intervals and the "
        "binary-exposure smoking reference HR (Thun et al., 2013).",
        "One context record, score-state quantile, residual KDE grid coordinate, or declared "
        "dose row per atomic asset.",
        "The declared complete-case NHANES III PhenoAge mortality frame, the 44 declared "
        "settings for context, and the frozen public Synapse syn61832897 author snapshot; no "
        "extra figure-stage exclusion.",
        "Retrospective mechanistic comparisons do not establish general validity; age "
        "blending is not rank invariant, dose grids have no selected winner, and the smoking "
        "reference is a binary-exposure HR shown beside per-SD clock HRs.",
    ),
    "main_figure_2": (
        "Standard HR is per population score SD; robust HR is per fixed "
        "Z = √12 (U \N{MINUS SIGN} 0.5) unit. C, ΔC, HR ratios, ranks and P values are "
        "unitless; age is years.",
        "One declared frame/attack or frame/state/age-block rule; the schematic contains "
        "fitted quantile and knot rows.",
        "All declared complete-case frames and every declared fit state, including weakly "
        "identified and unavailable values.",
        "Descriptive model-based comparisons do not establish calibration, superiority, "
        "external validity or simultaneous inference.",
    ),
    "extended_data_figure_1": (
        "Standard HR per population score SD; Harrell's C and P values are unitless.",
        "One NHANES III PhenoAge recoding candidate.",
        "All declared recodings, with failed estimates retained.",
        "Exploratory candidate search has no selected winner.",
    ),
    "extended_data_figure_2": (
        "HR is per population score SD; Harrell's C, quartiles and P values are unitless; dose "
        "is the declared transform parameter and n/n_events are counts.",
        "One frame/method/dose, modality/method/dose summary, or NHANES III PhenoAge candidate.",
        "All declared complete-case frames for doses and the declared worked frame for "
        "candidate search; failed estimates remain marked.",
        "Exploratory grids have no selected winner; intervals and quartiles are not "
        "simultaneous inferential guarantees.",
    ),
    "extended_data_figure_5": (
        "Each estimator has its own truth and unit: standard HR per population score SD "
        "and robust HR per fixed Z unit, so the two scales differ; ln HR "
        "ratios, bias, coverage and rejection rates are unitless; kurtosis is excess "
        "kurtosis; n and counts are participants, replicates or real frames.",
        "One simulation cell/score state/estimator summary joined to its cell truth: "
        "truth-based metrics on the original score only, ln HR ratios (attacked / "
        "original) on attacked states only; the analytic line on standard age-blend "
        "rows and the real-frame kurtosis reference on monotone rows only.",
        "One synthetic data-generating family (base, high-collinearity and misspecified "
        "scenarios), 400 replicates per cell; no study participants. The real-kurtosis "
        "reference counts monotone fixed-attack frames with n within a factor of two.",
        "Exploratory and post hoc; describes one synthetic family and is not a calibration "
        "claim. The age-blend line is an algebraic identity of the production "
        "reparameterization, numerically verified, not an empirical finding; the "
        "kurtosis comparison is descriptive, not a test.",
    ),
    "extended_data_figure_7": (
        "HR and 95% model intervals are per population score SD; P is unitless; sample and "
        "event fields are counts (events are incident treated type 2 diabetes or atrial "
        "fibrillation in the MESA cohorts, deaths elsewhere).",
        "One plotted dataset-clock score state per asset.",
        "All declared frames (the MESA frames from the co-author's aggregate tables); weakly "
        "identified and failed states remain labelled.",
        "Cohort arms can be dependent; model-based intervals are descriptive and P values are "
        "not importance rankings.",
    ),
    "extended_data_figure_4": (
        "Standard HR is per population score SD; robust HR is per fixed Z unit; raw P and "
        "BH q values are unitless.",
        "One modality-specific frame/state/estimator row; global family multiplicity fields "
        "remain attached.",
        "The exact declared complete-case population and all declared states and estimators, "
        "including unavailable marks.",
        "Matrices are descriptive; raw P values do not rank importance, and dependence and "
        "weakly identified fits remain material.",
    ),
    "extended_data_figure_6": (
        "HR and interval units follow their labelled estimator; HR ratios, ranks, residual "
        "correlations and P values are unitless; age is years.",
        "One frame/state/estimator row for the declared monotone or age-blend attack.",
        "The 32 in-repository complete-case frames and the Standard HR, residualized HR and "
        "Robust HR estimators; unavailable fits remain explicit. The external MESA frames are "
        "omitted because their delivery holds no age-residualized fits.",
        "Sensitivity describes the locked estimators and does not establish calibration, "
        "causal robustness or superiority.",
    ),
    "extended_data_figure_8": (
        "Proportional-hazards p and BH q values are unitless; multiplicity-family and "
        "sample/event fields are counts.",
        "One modality-specific frame/score state; global planned-test family accounting remains "
        "attached.",
        "All declared complete-case frames and three states; failed tests remain in family "
        "accounting.",
        "Exploratory diagnostics flag model-assumption concerns, not proof of validity or "
        "confirmatory thresholds.",
    ),
    "extended_data_figure_9": (
        "Standardized score/residual coordinates, LOWESS centers and bands are unitless; "
        "bin/bootstrap/sample/event fields are counts.",
        "One privacy-sized near-equal-frequency bin or fixed smooth-grid coordinate per frame.",
        "All declared original-score frames; no participant identifiers or row-level "
        "scores/residuals are published. The external MESA frames are the co-author's "
        "delivered aggregates: bins of at least 50 participants with each bin's extreme "
        "scores withheld (z_min and z_max missing) and the co-author's bootstrap seeds.",
        "Functional-form diagnostics use non-simultaneous bootstrap bands and do not "
        "establish model validity or causal interpretation.",
    ),
    "extended_data_figure_3": (
        "Signed R²_D is sign(D) times Royston\N{EN DASH}Sauerbrei R²_D, a unitless score-only and "
        "unadjusted measure (age is not a covariate); the null floor 1/(1 + d*pi^2/6) is "
        "unitless with d the frame's events; HR ratio is Main Figure 2's log10 HR ratio and "
        "dose is the declared transform parameter.",
        "One frame/method/dose, modality/method/dose median and IQR with non-estimable "
        "counts, or frame/attack change in signed R²_D (attacked minus original).",
        "All declared complete-case frames, ranked on each frame's final population; "
        "not-estimable states remain marked and are excluded from medians and IQRs.",
        "Exploratory and post hoc: compare values within a frame only, never pooled or "
        "ranked across cohorts; values below the null floor are uninformative; monotone "
        "invariance holds by construction; MGH COVID-19 day-28 ties make D approximate; "
        "no intervals and no inferential claim.",
    ),
}


def render_atomic_readme_payloads(
    *, root: Path, groups: tuple[str, ...] | None = None
) -> dict[Path, bytes]:
    """Render the README text of each requested manuscript group from its mapping contract."""
    contracts = source_data_readme_contracts()
    selected = tuple(contracts) if groups is None else groups
    if len(selected) != len(set(selected)) or not set(selected) <= set(contracts):
        raise ValueError("figure-data README groups must be unique declared owners")
    payloads: dict[Path, bytes] = {}
    for group in selected:
        variables, grain, population, limitations = _SCIENTIFIC_NOTES[group]
        contract = contracts[group]
        title = group.replace("_", " ").title()
        text = (
            f"# {title} figure data\n\n"
            f"Mapping version: `{contract['mapping_version']}`. "
            "One CSV is owned by each quantitative atomic asset.\n\n"
            f"- Variables and units: {variables}\n"
            f"- Row grain: {grain}\n"
            f"- Population and exclusions: {population}\n"
            f"- Producer stage: {', '.join(sorted(set(contract['producers'].values())))}.\n"
            "- Source ownership: every CSV has the same stem as its rendered asset; "
            "role-tagged rows retain multiple plotted grains without unrelated frames.\n"
            f"- Scientific limitations: {limitations}\n"
            f"- atomic inventory: {len(contract['owned_payloads'])} owned CSV payloads for "
            f"{len(contract['assets'])} registered assets.\n\n"
            f"{render_contract_block(contract)}\n"
        )
        payloads[Path(root) / group / "README.md"] = text.encode("utf-8")
    return payloads
