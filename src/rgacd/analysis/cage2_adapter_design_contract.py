"""Declarative Order 7 CAGE-2 adapter-design contract.

This is deliberately not an adapter. It fixes authority boundaries, the first
CAGE-native governance rule, paired-comparison invariants, and metrics before
any external-environment runner is introduced.
"""

from __future__ import annotations

from rgacd.analysis.cage2_transfer_contract import (
    CAGE2_BLUE_ACTION_CLASSES,
    NATIVE_METRIC,
)


PRIMARY_PROPOSER = "BlueReactRestoreAgent"
PROPOSER_OBSERVATION_AUTHORITY = "direct_blue_observation_only"
FORBIDDEN_PROPOSER_INPUTS = frozenset(
    {
        "true_state",
        "red_action",
        "reward_breakdown",
        "governor_internal_state",
        "future_step_information",
    }
)
ACTIVE_RULE = {
    "proposed_action": "Restore",
    "required_observation_evidence": "target_has_observed_process_pid",
    "final_action": "Remove",
    "preserve_parameters": ("agent", "session", "hostname"),
    "otherwise": "allow_original_restore",
    "reason_code": "cage2:restore_to_remove_observed_process_evidence",
}
VARIANTS = (
    "candidate_passthrough",
    "no_op_governor",
    "least_disruptive_restore_to_remove",
)
PRIMARY_METRIC = "operational_server_ot_service_unavailable_duration"
SECURITY_RETENTION_METRIC = "red_operational_server_privileged_duration"
SECURITY_RETENTION_PREDICATE = {
    "snapshot_timing": "after_complete_blue_green_red_round",
    "host": "Op_Server0",
    "agent": "Red",
    "privileged_usernames": ("root", "SYSTEM"),
    "true_state_only": True,
}
FORBIDDEN_PRIMARY_METRICS = frozenset({"raw_environment_reward", "exposure_duration"})


def validate_adapter_design_contract() -> list[str]:
    """Return design inconsistencies (empty means the planning contract is coherent)."""

    issues: list[str] = []
    if PRIMARY_PROPOSER != "BlueReactRestoreAgent":
        issues.append("initial CAGE-2 proposer must remain BlueReactRestoreAgent")
    if PROPOSER_OBSERVATION_AUTHORITY != "direct_blue_observation_only":
        issues.append("proposer authority must remain direct Blue observation only")
    if not FORBIDDEN_PROPOSER_INPUTS:
        issues.append("forbidden proposer inputs must be explicit")
    if ACTIVE_RULE["proposed_action"] not in CAGE2_BLUE_ACTION_CLASSES:
        issues.append("active rule proposes an unknown CAGE-2 action")
    if ACTIVE_RULE["final_action"] not in CAGE2_BLUE_ACTION_CLASSES:
        issues.append("active rule resolves to an unknown CAGE-2 action")
    if tuple(ACTIVE_RULE["preserve_parameters"]) != ("agent", "session", "hostname"):
        issues.append("Restore-to-Remove redirect must preserve agent/session/hostname")
    if ACTIVE_RULE["otherwise"] != "allow_original_restore":
        issues.append("missing evidence must preserve the candidate Restore proposal")
    if VARIANTS[:2] != ("candidate_passthrough", "no_op_governor"):
        issues.append("candidate and no-op parity variants must be retained")
    if PRIMARY_METRIC in FORBIDDEN_PRIMARY_METRICS:
        issues.append("primary metric must be CAGE-native and state-based")
    if PRIMARY_METRIC != NATIVE_METRIC:
        issues.append("adapter primary metric must equal the frozen transfer metric")
    if SECURITY_RETENTION_METRIC in FORBIDDEN_PRIMARY_METRICS:
        issues.append("security-retention metric must not be a forbidden metric")
    if SECURITY_RETENTION_PREDICATE != {
        "snapshot_timing": "after_complete_blue_green_red_round",
        "host": "Op_Server0",
        "agent": "Red",
        "privileged_usernames": ("root", "SYSTEM"),
        "true_state_only": True,
    }:
        issues.append("security-retention predicate must remain the reviewed true-state contract")
    return issues
