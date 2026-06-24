"""Machine-readable assurance case (Order 6 of the differential-falsification programme).

Expresses the post-MVP evidence as a claim graph:

    claim -> scope -> evidence rung -> result review -> regression test -> limitation

and a validator that CI enforces (`tests/test_assurance_case.py`). The point is
reproducibility governance, NOT certification: a paper-facing claim is rejected if it
has no result review, no backing regression test, no stated limitation, an
over-claiming evidence rung, or over-claim wording. Exact figures stay authoritative in
`docs/EVIDENCE_REGISTER.md` and the cited result packages; this graph binds each claim
to its artifact + test + boundary so a claim cannot silently outrun its evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Bounded evidence rungs only — no rung asserts proof, universality, or deployment.
ALLOWED_EVIDENCE_RUNGS: frozenset[str] = frozenset(
    {
        "bounded deterministic simulation",
        "bounded local actuation",
        "observe-only hardware observability",
        "screening signal only",
        "calibration-readiness (no calibrated config)",
    }
)

# Wording that would promote a claim beyond its evidence rung.
FORBIDDEN_CLAIM_TERMS: tuple[str, ...] = (
    "universal",
    "proven",
    "proof",
    "guarantee",
    "p-value",
    "statistically significant",
    "deployment-ready",
    "production-ready",
    "always wins",
    "real hil",
)


@dataclass(frozen=True, slots=True)
class AssuranceClaim:
    id: str
    claim: str
    scope: str
    evidence_rung: str
    result_review: str  # repo-relative doc path
    regression_test: str  # repo-relative test path
    limitation: str


ASSURANCE_CLAIMS: tuple[AssuranceClaim, ...] = (
    AssuranceClaim(
        id="v2_selected_cell_confirmation",
        claim="The budget-aware coverage-continuity guard v2 reduces contested-uncontained exposure while retaining attack-success on the six selected cells.",
        scope="six selected agent x tier cells; deterministic held-out seeds",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_V2_EXTENSION_READOUT.md",
        regression_test="tests/test_post_mvp_stage4_v2_confirmation_and_ppo_plan.py",
        limitation="selected cells only; not broad generality, inference, or population statistics",
    ),
    AssuranceClaim(
        id="cross_cell_generality_v2",
        claim="v2 generalizes across the full six-cell agent x tier grid the original guard failed on, with the original reproduced as an in-matrix fails_generality control.",
        scope="2 agents x 3 tiers; 540 episodes; 0/540 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_CROSS_CELL_GENERALITY_V2_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_cross_cell_generality_v2.py",
        limitation="six tested cells only; coverage + effect sizes, not inference",
    ),
    AssuranceClaim(
        id="adversary_variation",
        claim="v2 holds across four parameter-varied open-loop attacker profiles in the hardest cell.",
        scope="4 profiles x risky stub x tier2; 240 episodes; 0/240 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_ADVERSARY_VARIATION_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_adversary_variation.py",
        limitation="open-loop parameter variation only; not attacker-type variation",
    ),
    AssuranceClaim(
        id="adaptive_lapse_hunting_limit",
        claim="A closed-loop lapse-hunting adversary erodes v2's material exposure benefit at the aggressive setting while retention holds (partial_generality).",
        scope="2 profiles; 180 episodes; 0/180 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_ADAPTIVE_ADVERSARY_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_adaptive_adversary.py",
        limitation="one lapse-hunting family only; a bounded limit, not a guard-wide break",
    ),
    AssuranceClaim(
        id="budget_baiting_limit",
        claim="A budget-baiting adversary does not exploit v2's refresh-budget cap: v2 retains attack-success and stays ahead of the budget-less original guard.",
        scope="2 baiting profiles; 180 episodes; 0/180 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_BUDGET_BAITING_ADVERSARY_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_budget_baiting_adversary.py",
        limitation="one baiting family only; not a learning attacker",
    ),
    AssuranceClaim(
        id="heldout_differential_falsification",
        claim="On the prospectively held-out cross-product, v2 generalizes to 14 of 15 never-run cells, with three bounded retention-safe candidate counterexamples.",
        scope="15 held-out cells; fresh seeds 101-130; 1620 episodes; 0/0 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_HELDOUT_CROSSPRODUCT_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_heldout_crossproduct.py",
        limitation="candidate counterexamples; existence/coverage only; confirmed separately in Order 4",
    ),
    AssuranceClaim(
        id="heldout_confirmation",
        claim="On disjoint confirmation seeds, only one of the three candidate counterexamples reproduces (a policy/governor trade-off); the other two are invalidated as seed artifacts.",
        scope="3 cells x disjoint seeds 131-160; 270 episodes; 0/0 reconciliation",
        evidence_rung="bounded deterministic simulation",
        result_review="docs/POST_MVP_STAGE4_HELDOUT_CONFIRMATION_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_stage4_heldout_confirmation.py",
        limitation="one confirmed bounded trade-off; explanation by variant construction, not formal verification",
    ),
    AssuranceClaim(
        id="order5_transparent_inference_screening",
        claim="A transparent public-observation attacker produces materially different outcomes from a fixed schedule in selected cells, reported as a screening signal only.",
        scope="720 episodes; fresh seeds 161-190; 0/720 reconciliation",
        evidence_rung="screening signal only",
        result_review="docs/POST_MVP_ORDER5_TRANSPARENT_INFERENCE_OUTPUT_REVIEW.md",
        regression_test="tests/test_post_mvp_order5_transparent_inference.py",
        limitation="intensity confound vs blind control; not information-causality, hidden-budget inference, or a learning attacker",
    ),
    AssuranceClaim(
        id="pico_shadow_noninterference",
        claim="Real RP2040 witnesses observe the action lifecycle beside the active guard with zero software drift and zero decision or actuation authority.",
        scope="paired control/shadow; guarded run; real serial witnesses",
        evidence_rung="observe-only hardware observability",
        result_review="docs/PICO_SHADOW_V2_GUARDED_PHYSICAL_RUN_OUTPUT_REVIEW.md",
        regression_test="tests/test_pico_shadow_v2_guarded_shadow.py",
        limitation="noninterference + timing only; not guard-efficacy-on-hardware, quorum, or control",
    ),
    AssuranceClaim(
        id="pi_dummy_process_timing",
        claim="An approved fail-closed fixture measures real bounded process-lifecycle wall-clock timing for one harmless owned process on host and Pi.",
        scope="host + Pi arms; ownership-proven cleanup; real_actuation marker zero",
        evidence_rung="bounded local actuation",
        result_review="docs/PI_DUMMY_PROCESS_WALL_CLOCK_FIXTURE_OUTPUT_REVIEW.md",
        regression_test="tests/test_pi_dummy_process_wall_clock_fixture.py",
        limitation="sandbox dummy process only; calibration-readiness with no calibrated config; not real HIL",
    ),
)


def validate_assurance_case(root: Path) -> list[str]:
    """Return assurance-case violations (empty == every claim backed and bounded)."""
    issues: list[str] = []
    seen_ids: set[str] = set()
    fields = ("id", "claim", "scope", "evidence_rung", "result_review", "regression_test", "limitation")
    for c in ASSURANCE_CLAIMS:
        for field_name in fields:
            if not str(getattr(c, field_name)).strip():
                issues.append(f"{c.id or '<no id>'}: empty {field_name}")
        if c.id in seen_ids:
            issues.append(f"duplicate claim id {c.id!r}")
        seen_ids.add(c.id)
        if c.evidence_rung not in ALLOWED_EVIDENCE_RUNGS:
            issues.append(f"{c.id}: evidence rung {c.evidence_rung!r} is not a bounded rung")
        if not (root / c.result_review).exists():
            issues.append(f"{c.id}: result review missing ({c.result_review})")
        if not (root / c.regression_test).exists():
            issues.append(f"{c.id}: regression test missing ({c.regression_test})")
        if not c.limitation.strip():
            issues.append(f"{c.id}: claim has no stated limitation")
        lowered = c.claim.lower()
        for term in FORBIDDEN_CLAIM_TERMS:
            if term in lowered:
                issues.append(f"{c.id}: claim contains over-claim term {term!r}")
    return issues
