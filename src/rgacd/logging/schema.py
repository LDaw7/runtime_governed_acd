"""JSONL event schema validation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


EVENT_TYPES: set[str] = {
    "state_observed",
    "action_proposed",
    "shield_evaluated",
    "human_escalation_requested",
    "human_escalation_resolved",
    "witness_queried",
    "witness_vote_received",
    "action_queued",
    "pending_action_coalesced",
    "pending_action_cancelled",
    "action_executed",
    "action_failed",
    "action_effect_applied",
    "service_state_changed",
    "reward_computed",
    "episode_finished",
    "metric_summary",
    "public_belief_evaluated",
    "belief_ground_truth_recorded",
    "hil_command_created",
    "hil_command_received",
    "hil_command_accepted",
    "hil_command_rejected",
    "hil_action_would_execute",
    "hil_action_dry_run_completed",
    "pico_discovery_started",
    "pico_port_seen",
    "pico_identity_received",
    "pico_identity_timeout",
    "pico_query_sent",
    "pico_vote_received",
    "pico_vote_timeout",
    "pico_discovery_completed",
    "pico_shadow_query_started",
    "pico_shadow_vote_received",
    "pico_shadow_vote_timeout",
    "pico_shadow_quorum_computed",
    "pico_shadow_query_completed",
    "pico_shadow_v2_query_started",
    "pico_shadow_v2_vote_received",
    "pico_shadow_v2_vote_timeout",
    "pico_shadow_v2_quorum_computed",
    "pico_shadow_v2_query_completed",
    "real_hil_guard_evaluated",
    "real_hil_guard_blocked",
    "action_authorised_noop_lifecycle_only",
    "action_started_noop_lifecycle_only",
    "action_completed_noop_lifecycle_only",
    "local_sandbox_marker_guard_evaluated",
    "local_sandbox_marker_blocked",
    "local_sandbox_marker_started",
    "local_sandbox_marker_completed",
    "local_sandbox_marker_failed",
    "local_sandbox_marker_rollback_started",
    "local_sandbox_marker_rollback_completed",
    "local_dummy_process_guard_evaluated",
    "local_dummy_process_blocked",
    "local_dummy_process_start_requested",
    "local_dummy_process_started",
    "local_dummy_process_start_failed",
    "local_dummy_process_verify_running",
    "local_dummy_process_stop_requested",
    "local_dummy_process_stopped",
    "local_dummy_process_stop_failed",
    "local_dummy_process_restart_requested",
    "local_dummy_process_cleanup_started",
    "local_dummy_process_cleanup_completed",
    "local_dummy_process_orphan_detected",
    "local_dummy_process_timeout",
    "local_dummy_process_guard_violation",
}

REQUIRED_FIELDS: tuple[str, ...] = (
    "run_id",
    "episode_id",
    "step",
    "timestamp",
    "component",
    "event_type",
    "payload",
)


def deterministic_timestamp(step: int, offset_ms: int = 0) -> str:
    """Return a deterministic ISO-8601 timestamp for reproducible logs."""

    if step < 0:
        raise ValueError("step must be non-negative")
    if offset_ms < 0:
        raise ValueError("offset_ms must be non-negative")
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    value = base + timedelta(milliseconds=100 * step + offset_ms)
    return value.isoformat().replace("+00:00", "Z")


def validate_event(event: dict[str, Any]) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in event]
    if missing:
        raise ValueError(f"Log event missing required fields: {missing}")
    if event["event_type"] not in EVENT_TYPES:
        raise ValueError(f"Unknown event_type {event['event_type']!r}")
    if not isinstance(event["run_id"], str) or not event["run_id"]:
        raise ValueError("run_id must be a non-empty string")
    if not isinstance(event["episode_id"], str) or not event["episode_id"]:
        raise ValueError("episode_id must be a non-empty string")
    if not isinstance(event["step"], int) or event["step"] < 0:
        raise ValueError("step must be a non-negative integer")
    if not isinstance(event["component"], str) or not event["component"]:
        raise ValueError("component must be a non-empty string")
    if not isinstance(event["timestamp"], str) or not event["timestamp"]:
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    if not isinstance(event["payload"], dict):
        raise ValueError("payload must be a dictionary")
