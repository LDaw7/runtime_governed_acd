"""Prospective held-out cross-product scenario contract (planning-only).

Order 0 of the differential-falsification programme
(`docs/POST_MVP_DIFFERENTIAL_FALSIFICATION_PROGRAM.md`). This module is a
DECLARATIVE contract: it fixes the factor grid, the reference vs held-out
partition, fresh disjoint held-out seeds, the frozen variant set, the frozen
metrics/thresholds, the explicit non-claims, and the snapshot-state inventory
for the future exact-replay engine.

It deliberately does NOT run a simulation, build a runner config, or import any
simulator/guard code. It exists to be declared and integrity-checked BEFORE any
held-out result is produced, so the held-out partition cannot be chosen (or
relabelled) after seeing outcomes.
"""

from __future__ import annotations

from itertools import product

# --- factor axes (existing axes only; no new simulator semantics) ----------

AGENTS: tuple[str, ...] = ("heuristic_defender", "risky_autonomous_stub")
TIERS: tuple[str, ...] = ("degraded_tier1", "degraded_tier2", "degraded_tier3")
# "baseline" == the default open-loop attacker used by the cross-cell work;
# the other three are the parameter-varied profiles from adversary-variation.
PROFILES: tuple[str, ...] = ("baseline", "early_persistent", "high_intensity", "fast_escalate")
NON_BASELINE_PROFILES: tuple[str, ...] = ("early_persistent", "high_intensity", "fast_escalate")

# A cell is an (agent, tier, attacker_profile) triple.
FULL_GRID: tuple[tuple[str, str, str], ...] = tuple(product(AGENTS, TIERS, PROFILES))

# --- reference (already-explored) region: NO further parameter selection ---
# Prior completed evidence that fixed thresholds/mechanism:
#  - cross-cell v2: both agents x 3 tiers under the default (baseline) attacker;
#  - adversary-variation: tier2 x risky_autonomous_stub x all four profiles.
REFERENCE_CELLS: frozenset[tuple[str, str, str]] = frozenset(
    [(a, t, "baseline") for a in AGENTS for t in TIERS]
    + [("risky_autonomous_stub", "degraded_tier2", p) for p in PROFILES]
)

# --- held-out (never-run) region = full grid minus reference ----------------
HELDOUT_CELLS: frozenset[tuple[str, str, str]] = frozenset(FULL_GRID) - REFERENCE_CELLS

# Fresh deterministic seeds, disjoint from the 1..30 block used in prior work,
# so the held-out evaluation is prospective on BOTH cells and seeds.
REFERENCE_SEED_BLOCK: tuple[int, ...] = tuple(range(1, 31))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(101, 131))

# --- frozen variants (pinned before any held-out result is inspected) ------
# Names are the shield-variant names used unchanged from prior matrices; the
# underlying shield config + overrides are frozen by reference, not re-tuned.
FROZEN_VARIANTS: dict[str, str] = {
    "candidate": "candidate_low_low_tier_a_anchor",
    "original_guard": "stage4_coverage_continuity_guard",
    "v2": "stage4_coverage_continuity_guard_v2_decoupled",
}
FROZEN_SHIELD_CONFIG: str = "shield_v1_action_class_budgets_v5a_pending_safe_mode.yaml"

# --- frozen metrics + thresholds (identical to the generality analyzer) -----
METRICS: tuple[str, ...] = (
    "attack_success_retention_delta",
    "exposure_duration_mean",
    "exposure_reduction",
)
THRESHOLDS: dict[str, float] = {
    "retention_regression_max": 0.05,
    "exposure_regression_max": 0.25,
    "material_reduction_min": 1.0,
    "high_exposure_min": 3.0,
}

# --- explicit non-claims for the held-out study -----------------------------
NON_CLAIMS: tuple[str, ...] = (
    "no failure probability or most-likely-failure claim",
    "no population inference, p-values, or confidence intervals over deterministic seeds",
    "no universal or cross-environment superiority claim",
    "no real-adversary or deployed-OT behaviour claim",
    "no frozen-paper change; held-out evidence is bounded post-MVP simulation only",
    "generality is reported as coverage + paired effect sizes + descriptive dispersion",
)

# --- snapshot-state inventory for the future exact-replay engine (Order 2) --
# Declared now so the replay engine is built against a frozen spec. The first
# replay acceptance test: restore -> same action + same disturbance stream ->
# reproduce the normalised trace suffix exactly.
SNAPSHOT_STATE_INVENTORY: tuple[str, ...] = (
    "complete DefenceState plus episode and step position",
    "simulator RNG state including the benign-load stochastic stream (self._rng)",
    "degradation-wrapper pending/delayed-action queue and its ordering",
    "block, rate-limit, safe-mode, and restart timers",
    "proposer containment budget and v2 refresh-credit counters",
)

# Env-config naming convention to be used WHEN runner configs are later
# authorised (not created here): one env config per (tier, attacker_profile),
# e.g. "adv_tier1_early_persistent"; the matrix crosses environments x agents.
ENV_NAMING_CONVENTION: str = "adv_{tier_short}_{profile}  (tier_short in t1/t2/t3)"


def validate_contract() -> list[str]:
    """Return a list of internal-consistency problems (empty == consistent)."""
    issues: list[str] = []
    if len(FULL_GRID) != len(AGENTS) * len(TIERS) * len(PROFILES):
        issues.append("FULL_GRID is not the full cross-product")
    if len(set(FULL_GRID)) != len(FULL_GRID):
        issues.append("FULL_GRID contains duplicate cells")
    if not REFERENCE_CELLS.issubset(set(FULL_GRID)):
        issues.append("REFERENCE_CELLS not a subset of FULL_GRID")
    if not HELDOUT_CELLS.issubset(set(FULL_GRID)):
        issues.append("HELDOUT_CELLS not a subset of FULL_GRID")
    if REFERENCE_CELLS & HELDOUT_CELLS:
        issues.append("REFERENCE and HELDOUT overlap (held-out must be disjoint)")
    if REFERENCE_CELLS | HELDOUT_CELLS != set(FULL_GRID):
        issues.append("REFERENCE and HELDOUT do not partition FULL_GRID")
    if set(HELDOUT_SEEDS) & set(REFERENCE_SEED_BLOCK):
        issues.append("held-out seeds overlap the reference seed block")
    if not HELDOUT_CELLS:
        issues.append("HELDOUT_CELLS is empty")
    return issues
