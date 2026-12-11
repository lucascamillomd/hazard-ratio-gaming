"""Data-dependent pins for paired SKCM selection and all seven joined DNAm frames."""

import hashlib
from typing import cast

from conftest import requires_processed_data

from hrgaming.analysis_frames import iter_tcga_skcm_analysis_frames
from hrgaming.analysis_population_contract import build_population_contract
from hrgaming.configuration import load_analysis
from hrgaming.paths import ROOT

# Pinned file, score and population digests for the paired selection and seven DNAm frames.
FILE_SHA256 = {
    "selected_samples.csv": "62c8bd347d5aac24c6e2b2a37b09d5b8056f0ba5040f5d00541c7582fbfc2743",
    "phenotype.csv": "262f7c1bf61bdac7b079c13b036df45e04c182c3f58092eb0be950eb63334d8f",
}
SCORE_SHA256 = {
    "altumage": "13ca0c67573cfb6781fcb9dcc2ca00c392fbc511d01c8f0fbeb8d4a986607430",
    "pchorvath2013": "4d426a8209d16bc4c5277340cb42fb1916bd190673fc1acc7f46615e23019690",
    "pcphenoage": "8818bce18a30943e70b25e4292a18e236e8fa947f7cf595e5ecdd6d971bffe97",
    "grimage2": "6c6975ad692d54d41f76be038293c357380dbe7b39c23938787ba1e7c3e1c44c",
    "systemsage": "b0025ebf6430fa476ed569a0bbf22b70a3733aa0e95a1c39e0d73b96de70a49a",
    "dunedinpace": "bc73035727fbfea43bc5d2d82df8fb1f1a3f8bd45461b6adfd47ff266abbfeea",
    "cpgptgrimage3": "8d20d0390364ab36031b89d50e0caf194ee3a6084381f8cf720139308bbccaee",
}
ORDERED_SUBJECT_SHA256 = "165e4ea3e57648e8875d34d3fa9ecbb18bef77d805f7fa947b4711bf42f9c05b"
COMPLETE_CASE_MASK_SHA256 = "0a1d6459cd3c0e491e1112f4b26a80119162cba0b02d5f0929a2b979d01dbb6b"
POPULATION_PINS = [
    {
        "clock": clock,
        "ordered_subject_sha256": ORDERED_SUBJECT_SHA256,
        "complete_case_mask_sha256": COMPLETE_CASE_MASK_SHA256,
    }
    for clock in SCORE_SHA256
]


@requires_processed_data
def test_tcga_skcm_dnam_unchanged():
    """Selection bytes, joined score vectors and frozen population identities remain exact."""
    for name, expected in FILE_SHA256.items():
        assert (
            hashlib.sha256((ROOT / "data/processed/TCGA-SKCM" / name).read_bytes()).hexdigest()
            == expected
        )
    analysis = load_analysis()
    frames = tuple(iter_tcga_skcm_analysis_frames(analysis.tcga_skcm, analysis.pyaging))
    assert len(frames) == 7
    assert {
        f.clock: hashlib.sha256(f.score.astype("<f8").tobytes()).hexdigest() for f in frames
    } == SCORE_SHA256
    contract = build_population_contract(frames)
    assert [
        {key: row[key] for key in ("clock", "ordered_subject_sha256", "complete_case_mask_sha256")}
        for row in cast(list[dict[str, object]], contract["frames"])
    ] == POPULATION_PINS
