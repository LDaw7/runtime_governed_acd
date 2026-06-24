"""CAGE-2/CybORG++ method-transfer contract (Order 7, planning-only).

Declarative spec for the first external-environment transfer. It fixes the
class-level CAGE-2 blue-action -> governance-category adapter, the CAGE-native
lifecycle metric, what method transfers vs what does not, and the non-claims —
BEFORE any integration code exists, so the transfer tests the method rather than a
relabelled port of the home simulator.

It imports no CybORG/environment code, runs nothing, and builds no runner config.
"""

from __future__ import annotations

# Target selection is deliberate: MiniCAGE is a rapid-development surrogate, not the
# primary independent-environment substrate. See the Order 7 target-decision note.
CAGE2_PRIMARY_TARGET: str = "CybORG++/Debugged_CybORG"
CAGE2_REFERENCE_IMPLEMENTATION: str = "CAGE-2/CybORG"
CAGE2_DEVELOPMENT_SURROGATE: str = "CybORG++/mini_CAGE"

# Governance categories (the project's, re-expressed for CAGE-2; not home actions).
GOVERNANCE_CATEGORIES: frozenset[str] = frozenset(
    {
        "no_op",
        "information_low_disruption",
        "containment_remediation",
        "high_disruption_recovery",
        "proactive_deception",
    }
)

# CAGE-2 Blue action classes resolved by the Debugged_CybORG preflight.
CAGE2_BLUE_ACTION_CLASSES: tuple[str, ...] = (
    "Sleep",
    "Monitor",
    "Analyse",
    "Remove",
    "Restore",
    "DecoyApache",
    "DecoyFemitter",
    "DecoyHarakaSMPT",
    "DecoySSHD",
    "DecoySmss",
    "DecoySvchost",
    "DecoyTomcat",
    "DecoyVsftpd",
)

# The adapter: a mapping, not a port. Every CAGE-2 action class maps to a category.
ACTION_TAXONOMY_ADAPTER: dict[str, str] = {
    "Sleep": "no_op",
    "Monitor": "information_low_disruption",
    "Analyse": "information_low_disruption",
    "Remove": "containment_remediation",
    "Restore": "high_disruption_recovery",
    "DecoyApache": "proactive_deception",
    "DecoyFemitter": "proactive_deception",
    "DecoyHarakaSMPT": "proactive_deception",
    "DecoySSHD": "proactive_deception",
    "DecoySmss": "proactive_deception",
    "DecoySvchost": "proactive_deception",
    "DecoyTomcat": "proactive_deception",
    "DecoyVsftpd": "proactive_deception",
}

# CAGE-native lifecycle metric (the exposure analogue) — explicitly NOT the home metric.
# This matches the frozen Debugged_CybORG preflight predicate.
NATIVE_METRIC: str = "operational_server_ot_service_unavailable_duration"
HOME_EXPOSURE_METRIC: str = "exposure_duration"

# What transfers (the method) vs what must not be ported literally.
TRANSFERRED_METHOD: tuple[str, ...] = (
    "proposer/governor separation",
    "paired deterministic comparison on shared seeds",
    "reconciliation of the chosen metric to a frozen definition",
    "prospective held-out partition",
    "explicit non-claims and a bounded evidence rung",
)
NOT_TRANSFERRED: tuple[str, ...] = (
    "RATE_LIMIT_SOURCE",
    "exposure_duration",  # the home metric
    "home six-action space",
    "home numeric thresholds",
)

NON_CLAIMS: tuple[str, ...] = (
    "simulation only; not real HIL, deployment, or production/OT",
    "no claim the home exposure metric or action space transfers unchanged",
    "no benchmark generality from a single environment",
    "no universal superiority; method-transfer result is informative pass, neutral, or fail",
    "CybORG emulation, CAGE-4 multi-agent, PSRO, and a learning attacker are separate later projects",
)


def validate_transfer_contract() -> list[str]:
    """Return contract inconsistencies (empty == well-formed)."""
    issues: list[str] = []
    for action in CAGE2_BLUE_ACTION_CLASSES:
        if action not in ACTION_TAXONOMY_ADAPTER:
            issues.append(f"CAGE-2 action {action!r} is not mapped by the adapter")
    for action, category in ACTION_TAXONOMY_ADAPTER.items():
        if action not in CAGE2_BLUE_ACTION_CLASSES:
            issues.append(f"adapter maps unknown CAGE-2 action {action!r}")
        if category not in GOVERNANCE_CATEGORIES:
            issues.append(f"adapter maps {action!r} to non-category {category!r}")
    if NATIVE_METRIC == HOME_EXPOSURE_METRIC:
        issues.append("native metric must not be the home exposure_duration metric")
    if HOME_EXPOSURE_METRIC not in NOT_TRANSFERRED or "RATE_LIMIT_SOURCE" not in NOT_TRANSFERRED:
        issues.append("home metric and home action must be in NOT_TRANSFERRED")
    if set(TRANSFERRED_METHOD) & set(NOT_TRANSFERRED):
        issues.append("a method element is also marked not-transferred")
    if not NON_CLAIMS:
        issues.append("non-claims must be declared")
    if CAGE2_PRIMARY_TARGET != "CybORG++/Debugged_CybORG":
        issues.append("the primary CAGE-2 target must be CybORG++/Debugged_CybORG")
    if CAGE2_DEVELOPMENT_SURROGATE == CAGE2_PRIMARY_TARGET:
        issues.append("MiniCAGE must remain a development surrogate, not the primary target")
    return issues
