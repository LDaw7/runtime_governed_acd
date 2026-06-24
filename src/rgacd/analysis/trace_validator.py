"""Validate JSONL traces for basic causal consistency."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.sanity import parse_run_id
from rgacd.envs.actions import ActionName, get_action_spec

HIL_EVENT_TYPES: set[str] = {
    "hil_command_created",
    "hil_command_received",
    "hil_command_accepted",
    "hil_command_rejected",
    "hil_action_would_execute",
    "hil_action_dry_run_completed",
}

PICO_DISCOVERY_EVENT_TYPES: set[str] = {
    "pico_discovery_started",
    "pico_port_seen",
    "pico_identity_received",
    "pico_identity_timeout",
    "pico_query_sent",
    "pico_vote_received",
    "pico_vote_timeout",
    "pico_discovery_completed",
}

PICO_SHADOW_EVENT_TYPES: set[str] = {
    "pico_shadow_query_started",
    "pico_shadow_vote_received",
    "pico_shadow_vote_timeout",
    "pico_shadow_quorum_computed",
    "pico_shadow_query_completed",
}

# Pico shadow v2 observability schema (host-monotonic timing, cleanup records,
# fixed-identity attribution). Distinct event types so v1 validation is untouched.
PICO_SHADOW_V2_EVENT_TYPES: set[str] = {
    "pico_shadow_v2_query_started",
    "pico_shadow_v2_vote_received",
    "pico_shadow_v2_vote_timeout",
    "pico_shadow_v2_quorum_computed",
    "pico_shadow_v2_query_completed",
}

PICO_SHADOW_V2_VOTE_EVENT_TYPES: set[str] = {
    "pico_shadow_v2_vote_received",
    "pico_shadow_v2_vote_timeout",
}

PICO_SHADOW_V2_AGGREGATE_EVENT_TYPES: set[str] = {
    "pico_shadow_v2_quorum_computed",
    "pico_shadow_v2_query_completed",
}

HOST_TIMING_REQUIRED_FIELDS: tuple[str, ...] = (
    "monotonic_start_ns",
    "monotonic_completion_ns",
    "elapsed_ns",
    "clock_source",
    "clock_resolution_ns",
)

PICO_EVENT_TYPES: set[str] = (
    PICO_DISCOVERY_EVENT_TYPES | PICO_SHADOW_EVENT_TYPES | PICO_SHADOW_V2_EVENT_TYPES
)

REAL_HIL_GUARD_EVENT_TYPES: set[str] = {
    "real_hil_guard_evaluated",
    "real_hil_guard_blocked",
    "action_authorised_noop_lifecycle_only",
    "action_started_noop_lifecycle_only",
    "action_completed_noop_lifecycle_only",
}

LOCAL_SANDBOX_MARKER_EVENT_TYPES: set[str] = {
    "local_sandbox_marker_guard_evaluated",
    "local_sandbox_marker_blocked",
    "local_sandbox_marker_started",
    "local_sandbox_marker_completed",
    "local_sandbox_marker_failed",
    "local_sandbox_marker_rollback_started",
    "local_sandbox_marker_rollback_completed",
}

LOCAL_SANDBOX_MARKER_ACTIONS: set[str] = {
    "MARKER_CREATE",
    "MARKER_DELETE",
    "MARKER_TOUCH",
    "MARKER_VERIFY_ABSENT",
    "MARKER_VERIFY_PRESENT",
}

LOCAL_DUMMY_PROCESS_EVENT_TYPES: set[str] = {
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

LOCAL_DUMMY_PROCESS_ACTIONS: set[str] = {
    "DUMMY_START",
    "DUMMY_VERIFY_RUNNING",
    "DUMMY_STOP",
    "DUMMY_RESTART",
    "DUMMY_VERIFY_STOPPED",
    "DUMMY_FORCE_CLEANUP",
}

LOCAL_DUMMY_PROCESS_ACTION_EVENTS: set[str] = {
    "local_dummy_process_started",
    "local_dummy_process_stopped",
    "local_dummy_process_cleanup_completed",
}

LOCAL_SANDBOX_ACTION_EVENTS: set[str] = {
    "local_sandbox_marker_started",
    "local_sandbox_marker_completed",
    "local_sandbox_marker_failed",
}

PICO_FORBIDDEN_DEPENDENCY_KEYS: set[str] = {
    "actuation",
    "actuate",
    "action_executed",
    "action_override",
    "commanded_action",
    "real_actuation",
    "raw_command",
    "system_command",
    "sudo",
    "gpio",
    "shield_decision_id",
    "affects_shield",
    "applied_to_shield",
    "used_for_shield_decision",
}


@dataclass(slots=True)
class TraceIssue:
    severity: str
    run_id: str
    episode_id: str
    step: int | None
    title: str
    detail: str

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "severity": self.severity,
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "step": self.step,
            "title": self.title,
            "detail": self.detail,
        }


@dataclass(slots=True)
class TraceValidationResult:
    checked_files: int = 0
    checked_episodes: int = 0
    issues: list[TraceIssue] = field(default_factory=list)

    @property
    def failures(self) -> list[TraceIssue]:
        return [issue for issue in self.issues if issue.severity == "failure"]

    @property
    def warnings(self) -> list[TraceIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def infos(self) -> list[TraceIssue]:
        return [issue for issue in self.issues if issue.severity == "info"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_files": self.checked_files,
            "checked_episodes": self.checked_episodes,
            "failure_count": len(self.failures),
            "warning_count": len(self.warnings),
            "info_count": len(self.infos),
            "issue_summary": _issue_summary(self.issues),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def validate_log_path(log_path: str | Path) -> TraceValidationResult:
    result = TraceValidationResult()
    for path in iter_log_files(log_path):
        result.checked_files += 1
        events = parse_jsonl(path)
        for episode_events in _group_by_episode(events).values():
            result.checked_episodes += 1
            result.issues.extend(validate_episode(episode_events))
    return result


def validate_episode(events: list[dict[str, Any]]) -> list[TraceIssue]:
    if not events:
        return []
    issues: list[TraceIssue] = []
    run_id = events[0]["run_id"]
    episode_id = events[0]["episode_id"]
    parsed = parse_run_id(run_id)
    provenance_enabled = any(
        event["event_type"] == "action_executed"
        and event["payload"].get("execution_id")
        for event in events
    )
    shield_by_id = {
        event["payload"].get("shield_decision_id"): event["payload"].get("decision", {})
        for event in events
        if event["event_type"] == "shield_evaluated"
        and event["payload"].get("shield_decision_id")
    }
    queued_by_id = {
        event["payload"].get("queued_action_id"): event
        for event in events
        if event["event_type"] == "action_queued"
        and event["payload"].get("queued_action_id")
    }
    cancelled_by_id = {
        event["payload"].get("queued_action_id"): event
        for event in events
        if event["event_type"] == "pending_action_cancelled"
        and event["payload"].get("queued_action_id")
    }
    effect_by_execution = {
        event["payload"].get("execution_id"): event
        for event in events
        if event["event_type"] == "action_effect_applied"
        and event["payload"].get("execution_id")
    }
    failed_execution_ids = {
        event["payload"].get("execution_id")
        for event in events
        if event["event_type"] == "action_failed"
        and event["payload"].get("execution_id")
    }
    by_step: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        by_step.setdefault(int(event["step"]), []).append(event)

    _check_monotonic(events, issues, run_id, episode_id)
    if any(event["event_type"] in HIL_EVENT_TYPES for event in events):
        _validate_hil_events(events, issues, run_id, episode_id)
    if any(event["event_type"] in PICO_EVENT_TYPES for event in events):
        _validate_pico_events(events, issues, run_id, episode_id)
    if any(event["event_type"] in PICO_SHADOW_V2_EVENT_TYPES for event in events):
        _validate_pico_shadow_v2_events(events, issues, run_id, episode_id)
    if any(event["event_type"] in REAL_HIL_GUARD_EVENT_TYPES for event in events):
        _validate_real_hil_guard_events(events, issues, run_id, episode_id)
    if any(event["event_type"] in LOCAL_SANDBOX_MARKER_EVENT_TYPES for event in events):
        _validate_local_sandbox_marker_events(events, issues, run_id, episode_id)
    if any(event["event_type"] in LOCAL_DUMMY_PROCESS_EVENT_TYPES for event in events):
        _validate_local_dummy_process_events(events, issues, run_id, episode_id)
    if not any(event["event_type"] == "episode_finished" for event in events):
        issues.append(_issue("failure", run_id, episode_id, None, "Missing episode_finished", "Episode has no finish event."))

    for step, step_events in sorted(by_step.items()):
        proposals = [event for event in step_events if event["event_type"] == "action_proposed"]
        shields = [event for event in step_events if event["event_type"] == "shield_evaluated"]
        executions = [event for event in step_events if event["event_type"] == "action_executed"]
        failures = [event for event in step_events if event["event_type"] == "action_failed"]
        witnesses = [event for event in step_events if event["event_type"] == "witness_queried"]
        witness_votes = [event for event in step_events if event["event_type"] == "witness_vote_received"]
        human_requests = [
            event for event in step_events if event["event_type"] == "human_escalation_requested"
        ]
        human_resolved = [
            event for event in step_events if event["event_type"] == "human_escalation_resolved"
        ]

        if proposals and not shields:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing shield decision", "Action proposal has no corresponding shield/pass-through decision."))
        if shields and not executions:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing action execution", "Shield final action has no execution/stub event."))
        if len(executions) > 1:
            issues.append(_issue("warning", run_id, episode_id, step, "Multiple action executions", "More than one action_executed event appears at this step."))

        for shield_event in shields:
            decision = shield_event["payload"].get("decision", {})
            original = decision.get("original_action")
            final = decision.get("final_action")
            decision_type = decision.get("decision_type")
            if decision_type == "downgrade" and (not original or not final or original == final):
                issues.append(_issue("failure", run_id, episode_id, step, "Invalid downgrade log", "Downgraded actions must record distinct original and final actions."))
            if not provenance_enabled and decision_type == "block" and executions:
                executed_action = executions[0]["payload"].get("action")
                commanded_action = executions[0]["payload"].get("commanded_action", executed_action)
                if original and _is_high_regret(original) and executed_action == original:
                    if commanded_action == original:
                        issues.append(_issue("failure", run_id, episode_id, step, "Blocked high-regret action executed", "A blocked high-regret original action was still commanded."))
                    else:
                        issues.append(_issue("warning", run_id, episode_id, step, "Delayed high-regret action became effective", "The current high-regret action was blocked, but a previously queued delayed action with the same name became effective."))
            if decision.get("witness_quorum_requested") and not witnesses:
                issues.append(_issue("failure", run_id, episode_id, step, "Missing witness query", "Shield requested witness quorum but no witness_queried event exists."))
            if decision.get("witness_quorum_requested") and witnesses and not witness_votes:
                issues.append(_issue("warning", run_id, episode_id, step, "Missing witness vote details", "Witness quorum was queried but no per-witness vote events were logged."))
            if decision.get("human_approval_requested"):
                if not human_requests or not human_resolved:
                    issues.append(_issue("failure", run_id, episode_id, step, "Missing HiTL events", "Shield requested human approval but request/resolution events are incomplete."))

        for failure in failures:
            failed_action = failure["payload"].get("failed_action")
            execution = executions[0]["payload"] if executions else {}
            if execution.get("action_success", True):
                issues.append(_issue("failure", run_id, episode_id, step, "Action failure marked successful", "action_failed event conflicts with action_executed success flag."))
            if failed_action and execution.get("action") == failed_action:
                issues.append(_issue("failure", run_id, episode_id, step, "Failed action executed as effective action", "A failed degraded action should not appear as the effective executed action."))

        if executions:
            execution = executions[0]
            payload = execution["payload"]
            action = payload.get("action")
            commanded = execution["payload"].get("commanded_action")
            if step == 0 and parsed.environment in {"degraded_tier2", "degraded_tier3"}:
                if commanded not in (None, ActionName.NO_OP.value) and action == commanded:
                    issues.append(_issue("warning", run_id, episode_id, step, "Delayed action may have applied immediately", "Tier has action delay, but step-zero commanded action equals effective action."))
            if provenance_enabled:
                _validate_provenance_execution(
                    issues=issues,
                    run_id=run_id,
                    episode_id=episode_id,
                    step=step,
                    execution_payload=payload,
                    shield_by_id=shield_by_id,
                    queued_by_id=queued_by_id,
                    cancelled_by_id=cancelled_by_id,
                    effect_by_execution=effect_by_execution,
                    failed_execution_ids=failed_execution_ids,
                )
            else:
                commanded = execution["payload"].get("commanded_action", action)
                if commanded == ActionName.SAFE_MODE.value and execution["payload"].get("action_success", True):
                    if not _safe_mode_transition_logged(step_events):
                        issues.append(_issue("warning", run_id, episode_id, step, "Safe mode state change not visible", "SAFE_MODE executed but no service_state_changed event shows safe_mode_active becoming true."))

    if any(event["event_type"] == "shield_evaluated" for event in events):
        # Order 1 lifecycle/shadow trace-contract invariants (extension module;
        # lazy import avoids a module-load cycle).
        from rgacd.analysis.lifecycle_trace_contract import validate_lifecycle_contract

        issues.extend(validate_lifecycle_contract(events))
    return issues


def write_validation_outputs(
    result: TraceValidationResult, output_dir: str | Path
) -> tuple[Path, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "trace_validation.json"
    report_path = target / "trace_validation_report.md"
    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_render_report(result), encoding="utf-8")
    return report_path, json_path


def _render_report(result: TraceValidationResult) -> str:
    lines = [
        "# Trace Validation Report",
        "",
        f"Checked files: {result.checked_files}",
        f"Checked episodes: {result.checked_episodes}",
        f"Failures: {len(result.failures)}",
        f"Warnings: {len(result.warnings)}",
        f"Info: {len(result.infos)}",
        "",
        "## Failures",
        "",
    ]
    if result.failures:
        for issue in result.failures:
            lines.append(f"- `{issue.run_id}` step {issue.step}: **{issue.title}** - {issue.detail}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    if result.warnings:
        for issue in result.warnings:
            lines.append(f"- `{issue.run_id}` step {issue.step}: **{issue.title}** - {issue.detail}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Info", ""])
    if result.infos:
        for issue in result.infos:
            lines.append(f"- `{issue.run_id}` step {issue.step}: **{issue.title}** - {issue.detail}")
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- HiTL and HIL events are only required when the shield decision requests them.",
            "- Fresh logs use action provenance IDs; older logs are parsed in compatibility mode when IDs are absent.",
            "- Repeated SAFE_MODE and previously allowed delayed actions are reported as info when provenance is valid.",
            "",
        ]
    )
    summary = _issue_summary(result.issues)
    if summary:
        lines.extend(["## Issue Summary", ""])
        for key, count in sorted(summary.items()):
            lines.append(f"- {key}: {count}")
        lines.append("")
    return "\n".join(lines)


def _issue_summary(issues: list[TraceIssue]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for issue in issues:
        key = f"{issue.severity}:{issue.title}"
        summary[key] = summary.get(key, 0) + 1
    return summary


def _group_by_episode(events: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events:
        key = (event["run_id"], event["episode_id"])
        grouped.setdefault(key, []).append(event)
    return grouped


def _check_monotonic(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    last_step = -1
    last_timestamp: datetime | None = None
    for event in events:
        step = int(event["step"])
        timestamp = _parse_timestamp(str(event["timestamp"]))
        if step < last_step:
            issues.append(_issue("failure", run_id, episode_id, step, "Non-monotonic step", "Step decreased within one episode trace."))
        if step == last_step and last_timestamp is not None and timestamp < last_timestamp:
            issues.append(_issue("failure", run_id, episode_id, step, "Non-monotonic timestamp", "Timestamp decreased within one step."))
        last_step = step
        last_timestamp = timestamp


def _validate_hil_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    by_command: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event["event_type"] not in HIL_EVENT_TYPES:
            continue
        payload = event["payload"]
        command_id = payload.get("command_id")
        if not command_id:
            issues.append(_issue("failure", run_id, episode_id, event["step"], "Missing HIL command ID", "HIL events must include command_id."))
            continue
        if payload.get("dry_run") is not True:
            issues.append(_issue("failure", run_id, episode_id, event["step"], "HIL dry_run false", "HIL dry-run validation rejects any dry_run=false event."))
        if payload.get("run_id") not in (None, run_id):
            issues.append(_issue("failure", run_id, episode_id, event["step"], "HIL run ID mismatch", "HIL event payload run_id conflicts with top-level run_id."))
        if payload.get("episode_id") not in (None, episode_id):
            issues.append(_issue("failure", run_id, episode_id, event["step"], "HIL episode ID mismatch", "HIL event payload episode_id conflicts with top-level episode_id."))
        by_command.setdefault(str(command_id), []).append(event)

    for command_id, command_events in by_command.items():
        types = {event["event_type"] for event in command_events}
        steps = [int(event["step"]) for event in command_events]
        step = min(steps) if steps else None
        accepted = "hil_command_accepted" in types
        rejected = "hil_command_rejected" in types
        would_execute = "hil_action_would_execute" in types
        completed = "hil_action_dry_run_completed" in types

        if accepted and rejected:
            issues.append(_issue("failure", run_id, episode_id, step, "HIL command both accepted and rejected", f"Command {command_id} has conflicting lifecycle events."))
        if accepted and not completed:
            issues.append(_issue("failure", run_id, episode_id, step, "Accepted HIL command missing completion", f"Command {command_id} was accepted but has no dry-run completion event."))
        if accepted and not would_execute:
            issues.append(_issue("failure", run_id, episode_id, step, "Accepted HIL command missing would-execute", f"Command {command_id} was accepted but has no would-execute event."))
        if rejected and would_execute:
            issues.append(_issue("failure", run_id, episode_id, step, "Rejected HIL command would execute", f"Command {command_id} was rejected but has a would-execute event."))
        if rejected and completed:
            issues.append(_issue("failure", run_id, episode_id, step, "Rejected HIL command completed", f"Command {command_id} was rejected but has a completion event."))
        if not accepted and not rejected:
            issues.append(_issue("failure", run_id, episode_id, step, "HIL command unresolved", f"Command {command_id} is neither accepted nor rejected."))
        _check_hil_command_timestamps(command_events, issues, run_id, episode_id, command_id)


def _check_hil_command_timestamps(
    events: list[dict[str, Any]],
    issues: list[TraceIssue],
    run_id: str,
    episode_id: str,
    command_id: str,
) -> None:
    order = {
        "hil_command_created": 0,
        "hil_command_received": 1,
        "hil_command_accepted": 2,
        "hil_command_rejected": 2,
        "hil_action_would_execute": 3,
        "hil_action_dry_run_completed": 4,
    }
    ordered = sorted(events, key=lambda event: order.get(event["event_type"], 99))
    last_timestamp: datetime | None = None
    for event in ordered:
        timestamp = _parse_timestamp(str(event["timestamp"]))
        if last_timestamp is not None and timestamp < last_timestamp:
            issues.append(_issue("failure", run_id, episode_id, event["step"], "Non-monotonic HIL command timestamp", f"Command {command_id} lifecycle timestamps decreased."))
        last_timestamp = timestamp


def _validate_pico_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    expected_roles: set[str] = set()
    identity_roles: set[str] = set()
    identity_timeout_roles: set[str] = set()
    query_outcomes: dict[str, set[str]] = {}
    shadow_outcomes: dict[str, set[str]] = {}

    for event in events:
        if event["event_type"] not in PICO_EVENT_TYPES:
            continue
        payload = event["payload"]
        step = int(event["step"])
        if payload.get("dry_run") is not True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico dry_run false", "Pico witness validation rejects any dry_run=false event."))
        if payload.get("shield_dependency") is True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shield dependency present", "Pico dry-run witness events must not claim shield-decision dependency."))
        if _contains_forbidden_pico_dependency(payload):
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shield dependency present", "Pico dry-run witness events must not claim actuation or shield-decision dependency."))
        if event["event_type"] in PICO_SHADOW_EVENT_TYPES:
            shadow_key = _pico_shadow_query_key(event)
            shadow_outcomes.setdefault(shadow_key, set()).add(event["event_type"])
            if payload.get("quorum_used_for_decision") is not False:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow quorum used for decision", "Pico shadow quorum events must record quorum_used_for_decision=false."))
            if payload.get("shield_dependency") is not False:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow shield dependency", "Pico shadow witness events must record shield_dependency=false."))
            if payload.get("affects_action") is True:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow affected action", "Pico shadow witness events must not affect final actions."))
            if payload.get("final_action_changed") is True:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow changed final action", "Pico shadow quorum computation must not alter final action."))
            if event["event_type"] == "pico_shadow_quorum_computed":
                if payload.get("shadow_only") is not True:
                    issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow missing shadow_only flag", "Pico shadow quorum events must explicitly mark shadow_only=true."))
                if payload.get("action_unchanged") is not True:
                    issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow action not marked unchanged", "Pico shadow quorum events must record action_unchanged=true."))
            continue

        if event["event_type"] == "pico_discovery_started":
            expected_roles.update(str(role) for role in payload.get("expected_witnesses", []) if role)
        if event["event_type"] == "pico_identity_received":
            role = payload.get("role")
            if role:
                identity_roles.add(str(role))
        if event["event_type"] == "pico_identity_timeout":
            role = payload.get("role")
            if role:
                identity_timeout_roles.add(str(role))
        if event["event_type"] in {"pico_query_sent", "pico_vote_received", "pico_vote_timeout"}:
            query_key = _pico_query_key(event)
            query_outcomes.setdefault(query_key, set()).add(event["event_type"])

    for role in sorted(expected_roles):
        if role not in identity_roles and role not in identity_timeout_roles:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico identity outcome", f"Configured Pico witness role {role!r} has no identity_received or identity_timeout event."))

    for query_key, types in sorted(query_outcomes.items()):
        if "pico_query_sent" in types and not ({"pico_vote_received", "pico_vote_timeout"} & types):
            issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico vote outcome", f"Pico query {query_key} has no vote_received or vote_timeout event."))

    for query_key, types in sorted(shadow_outcomes.items()):
        if "pico_shadow_query_started" in types and "pico_shadow_query_completed" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico shadow completion", f"Pico shadow query {query_key} has no completion event."))
        if "pico_shadow_query_started" in types and "pico_shadow_quorum_computed" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico shadow quorum", f"Pico shadow query {query_key} has no quorum computation event."))


def _validate_pico_shadow_v2_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    by_query: dict[str, set[str]] = {}
    vote_counts: dict[str, int] = {}
    witness_counts: dict[str, int] = {}

    for event in events:
        event_type = event["event_type"]
        if event_type not in PICO_SHADOW_V2_EVENT_TYPES:
            continue
        payload = event["payload"]
        step = int(event["step"])
        query_key = str(payload.get("shadow_query_id") or f"{payload.get('action', '')}|{step}")
        by_query.setdefault(query_key, set()).add(event_type)

        if payload.get("observability_schema") != "pico_shadow_v2":
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing schema marker", "Shadow v2 events must record observability_schema='pico_shadow_v2'."))
        if payload.get("dry_run") is not True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 dry_run false", "Shadow v2 events must record dry_run=true."))
        if payload.get("shadow_only") is not True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing shadow_only", "Shadow v2 events must record shadow_only=true."))
        if payload.get("quorum_used_for_decision") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 quorum used for decision", "Shadow v2 events must record quorum_used_for_decision=false."))
        if payload.get("shield_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 shield dependency", "Shadow v2 events must record shield_dependency=false."))
        if payload.get("affects_action") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 affected action", "Shadow v2 events must record affects_action=false."))
        if payload.get("action_unchanged") is not True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 action not unchanged", "Shadow v2 events must record action_unchanged=true."))
        if payload.get("final_action_changed") is True:
            issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 changed final action", "Shadow v2 events must not change the final action."))

        if event_type in PICO_SHADOW_V2_VOTE_EVENT_TYPES:
            vote_counts[query_key] = vote_counts.get(query_key, 0) + 1
            for identity_field in ("role", "node_id", "port"):
                if identity_field not in payload:
                    issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing identity field", f"Shadow v2 vote events must include {identity_field}."))
            if not payload.get("role"):
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing role", "Shadow v2 vote events must attribute a witness role."))
            _check_host_timing(payload.get("host_timing"), issues, run_id, episode_id, step)
            if "device_reported_latency_ms" not in payload:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing device latency field", "Shadow v2 vote events must include device_reported_latency_ms (may be null)."))
            timing = payload.get("host_timing")
            if isinstance(timing, dict) and ("device_reported_latency_ms" in timing or "latency_ms" in timing):
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 device latency in host timing", "Device-reported latency must be labelled separately from host timing."))
            if payload.get("cleanup_attempted") is not True:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing cleanup attempt", "Shadow v2 vote events must record cleanup_attempted=true."))
            if not payload.get("cleanup_status"):
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing cleanup status", "Shadow v2 vote events must record a cleanup_status."))

        if event_type in PICO_SHADOW_V2_AGGREGATE_EVENT_TYPES:
            if payload.get("quorum_observational_only") is not True:
                issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 quorum not observational", "Shadow v2 quorum/completion events must record quorum_observational_only=true."))
            _check_host_timing(payload.get("aggregate_host_timing"), issues, run_id, episode_id, step)
            witness_count = payload.get("witness_count")
            if isinstance(witness_count, int):
                witness_counts[query_key] = witness_count

        if event_type == "pico_shadow_v2_query_started":
            for started_field in ("monotonic_start_ns", "clock_source", "clock_resolution_ns"):
                if started_field not in payload:
                    issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing start timing", f"Shadow v2 query-started events must include {started_field}."))

    for query_key, types in sorted(by_query.items()):
        if "pico_shadow_v2_query_started" in types:
            if "pico_shadow_v2_quorum_computed" not in types:
                issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico shadow v2 quorum", f"Shadow v2 query {query_key} has no quorum computation event."))
            if "pico_shadow_v2_query_completed" not in types:
                issues.append(_issue("failure", run_id, episode_id, None, "Missing Pico shadow v2 completion", f"Shadow v2 query {query_key} has no completion event."))

    for query_key, witness_count in sorted(witness_counts.items()):
        observed_votes = vote_counts.get(query_key)
        if observed_votes is not None and observed_votes != witness_count:
            issues.append(_issue("failure", run_id, episode_id, None, "Pico shadow v2 incomplete witness accounting", f"Shadow v2 query {query_key} logged {observed_votes} vote events for {witness_count} witnesses."))


def _check_host_timing(
    timing: Any,
    issues: list[TraceIssue],
    run_id: str,
    episode_id: str,
    step: int,
) -> None:
    if not isinstance(timing, dict) or not set(HOST_TIMING_REQUIRED_FIELDS) <= set(timing):
        issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing host timing", "Shadow v2 timing must include monotonic start, completion, elapsed, clock source, and resolution."))
        return
    start = timing.get("monotonic_start_ns")
    completion = timing.get("monotonic_completion_ns")
    elapsed = timing.get("elapsed_ns")
    if isinstance(start, (int, float)) and isinstance(completion, (int, float)) and completion < start:
        issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 non-monotonic host timing", "Host-monotonic completion must not precede start."))
    if isinstance(elapsed, (int, float)) and elapsed < 0:
        issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 negative elapsed", "Host-monotonic elapsed time must be non-negative."))
    if not timing.get("clock_source"):
        issues.append(_issue("failure", run_id, episode_id, step, "Pico shadow v2 missing clock source", "Host timing must record a clock_source."))


def _validate_real_hil_guard_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    by_command: dict[str, set[str]] = {}
    for event in events:
        if event["event_type"] not in REAL_HIL_GUARD_EVENT_TYPES:
            continue
        payload = event["payload"]
        step = int(event["step"])
        command_id = payload.get("command_id")
        if not command_id:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing real-HIL command ID", "Guard events must include command_id."))
            continue
        by_command.setdefault(str(command_id), set()).add(event["event_type"])
        if payload.get("real_actuation") is True:
            issues.append(_issue("failure", run_id, episode_id, step, "Real-HIL actuation not approved", "Guarded no-op traces must not contain real_actuation=true."))
        if "real_actuation" not in payload:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing real-HIL actuation field", "Guard events must include real_actuation."))
        if payload.get("shield_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Real-HIL shield dependency present", "Guard events must record shield_dependency=false."))
        if payload.get("pico_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Real-HIL Pico dependency present", "Guard events must record pico_dependency=false."))
        if not payload.get("actor"):
            issues.append(_issue("failure", run_id, episode_id, step, "Missing real-HIL actor", "Guard events must include actor."))
        if not payload.get("target_scope"):
            issues.append(_issue("failure", run_id, episode_id, step, "Missing real-HIL target scope", "Guard events must include target_scope."))

    for command_id, types in by_command.items():
        if "real_hil_guard_evaluated" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing real-HIL guard evaluation", f"Command {command_id} has no guard evaluation event."))
        noop_types = {
            "action_authorised_noop_lifecycle_only",
            "action_started_noop_lifecycle_only",
            "action_completed_noop_lifecycle_only",
        }
        if types & noop_types and not noop_types <= types:
            issues.append(_issue("failure", run_id, episode_id, None, "Incomplete NO_OP lifecycle", f"Command {command_id} has incomplete NO_OP lifecycle-only events."))
        if "real_hil_guard_blocked" not in types and not noop_types <= types:
            issues.append(_issue("failure", run_id, episode_id, None, "Unresolved real-HIL guard command", f"Command {command_id} is neither blocked nor lifecycle-only complete."))


def _validate_local_sandbox_marker_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    by_command: dict[str, set[str]] = {}
    for event in events:
        if event["event_type"] not in LOCAL_SANDBOX_MARKER_EVENT_TYPES:
            continue
        payload = event["payload"]
        step = int(event["step"])
        command_id = payload.get("command_id")
        if not command_id:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local sandbox command ID", "Marker events must include command_id."))
            continue
        by_command.setdefault(str(command_id), set()).add(event["event_type"])
        marker_action = payload.get("marker_action")
        marker_path = payload.get("marker_path")
        sandbox_root = payload.get("sandbox_root")
        if marker_action not in LOCAL_SANDBOX_MARKER_ACTIONS:
            issues.append(_issue("failure", run_id, episode_id, step, "Invalid local sandbox marker action", "Marker event action is outside the allowed marker command set."))
        if not marker_path:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local sandbox marker path", "Marker events must include marker_path."))
        if not sandbox_root:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local sandbox root", "Marker events must include sandbox_root."))
        if payload.get("real_actuation") is True:
            issues.append(_issue("failure", run_id, episode_id, step, "Local sandbox real_actuation true", "Marker backend traces must not contain real_actuation=true."))
        if payload.get("shield_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Local sandbox shield dependency present", "Marker events must record shield_dependency=false."))
        if payload.get("pico_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Local sandbox Pico dependency present", "Marker events must record pico_dependency=false."))
        if _contains_forbidden_marker_command_field(payload):
            issues.append(_issue("failure", run_id, episode_id, step, "Forbidden command field in marker event", "Marker events must not include system, sudo, network, hardware, or shell command fields."))
        if marker_path and Path(str(marker_path)).is_absolute():
            issues.append(_issue("failure", run_id, episode_id, step, "Absolute marker path", "Marker paths must be relative to sandbox_root."))
        if marker_path and any(part == ".." for part in Path(str(marker_path)).parts):
            issues.append(_issue("failure", run_id, episode_id, step, "Marker path traversal", "Marker paths must not contain traversal."))
        if sandbox_root and marker_path and not Path(str(marker_path)).is_absolute() and not any(part == ".." for part in Path(str(marker_path)).parts):
            root_path = Path(str(sandbox_root)).resolve(strict=False)
            marker_resolved = root_path.joinpath(str(marker_path)).resolve(strict=False)
            if not _path_relative_to(marker_resolved, root_path):
                issues.append(_issue("failure", run_id, episode_id, step, "Marker path outside sandbox", "Resolved marker path must remain under sandbox_root."))
        if payload.get("local_sandbox_action") is True and event["event_type"] not in LOCAL_SANDBOX_ACTION_EVENTS:
            issues.append(_issue("failure", run_id, episode_id, step, "Invalid local sandbox action event", "local_sandbox_action=true is only valid on marker lifecycle action events."))
        if marker_action in {"MARKER_CREATE", "MARKER_DELETE", "MARKER_TOUCH"}:
            if "rollback_available" not in payload or "rollback_status" not in payload:
                issues.append(_issue("failure", run_id, episode_id, step, "Missing marker rollback metadata", "Create/delete/touch marker events require rollback fields."))

    for command_id, types in by_command.items():
        if "local_sandbox_marker_guard_evaluated" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing marker guard evaluation", f"Marker command {command_id} has no guard evaluation event."))
        if "local_sandbox_marker_started" in types and not ({"local_sandbox_marker_completed", "local_sandbox_marker_failed"} & types):
            issues.append(_issue("failure", run_id, episode_id, None, "Incomplete marker lifecycle", f"Marker command {command_id} started but did not complete or fail."))
        if "local_sandbox_marker_blocked" not in types and "local_sandbox_marker_started" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Unresolved marker command", f"Marker command {command_id} is neither blocked nor started."))


def _contains_forbidden_marker_command_field(value: Any) -> bool:
    forbidden_keys = {
        "executable_command",
        "raw_command",
        "system_command",
        "sudo",
        "sudo_command",
        "shell",
        "shell_command",
        "network_command",
        "firewall_command",
        "traffic_control_command",
        "service_command",
        "gpio_command",
        "pico_command",
    }
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key) in forbidden_keys:
                return True
            if _contains_forbidden_marker_command_field(nested):
                return True
        return False
    if isinstance(value, list):
        return any(_contains_forbidden_marker_command_field(item) for item in value)
    return False


def _validate_local_dummy_process_events(
    events: list[dict[str, Any]], issues: list[TraceIssue], run_id: str, episode_id: str
) -> None:
    by_command: dict[str, set[str]] = {}
    start_commands: set[str] = set()
    cleanup_seen = False
    stop_or_cleanup_seen = False
    orphan_commands: set[str] = set()
    for event in events:
        if event["event_type"] not in LOCAL_DUMMY_PROCESS_EVENT_TYPES:
            continue
        payload = event["payload"]
        step = int(event["step"])
        command_id = payload.get("command_id")
        if not command_id:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy command ID", "Dummy process events must include command_id."))
            continue
        command_id = str(command_id)
        by_command.setdefault(command_id, set()).add(event["event_type"])
        dummy_action = payload.get("dummy_action")
        sandbox_root = payload.get("sandbox_root")
        process_token = payload.get("process_token")
        timeout_seconds = payload.get("timeout_seconds")
        cleanup_status = payload.get("cleanup_status")
        cwd = payload.get("cwd")
        executable_path = payload.get("executable_path")
        if dummy_action not in LOCAL_DUMMY_PROCESS_ACTIONS:
            issues.append(_issue("failure", run_id, episode_id, step, "Invalid local dummy action", "Dummy process event action is outside the allowed dummy command set."))
        if not sandbox_root:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy sandbox root", "Dummy process events must include sandbox_root."))
        if "process_token" not in payload:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy ownership token", "Dummy process events must include process_token, even when null for blocked commands."))
        if "timeout_seconds" not in payload or not isinstance(timeout_seconds, (int, float)) or timeout_seconds < 0:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy timeout", "Dummy process events must include non-negative timeout_seconds."))
        if cleanup_status is None:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy cleanup status", "Dummy process events must include cleanup_status."))
        if payload.get("real_actuation") is True:
            issues.append(_issue("failure", run_id, episode_id, step, "Local dummy real_actuation true", "Dummy process backend traces must not contain real_actuation=true."))
        if payload.get("shield_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Local dummy shield dependency present", "Dummy process events must record shield_dependency=false."))
        if payload.get("pico_dependency") is not False:
            issues.append(_issue("failure", run_id, episode_id, step, "Local dummy Pico dependency present", "Dummy process events must record pico_dependency=false."))
        if _contains_forbidden_marker_command_field(payload):
            issues.append(_issue("failure", run_id, episode_id, step, "Forbidden command field in dummy event", "Dummy process events must not include system, sudo, network, hardware, or shell command fields."))
        if sandbox_root and cwd:
            root_path = Path(str(sandbox_root)).resolve(strict=False)
            cwd_path = Path(str(cwd)).resolve(strict=False)
            if not _path_relative_to(cwd_path, root_path):
                issues.append(_issue("failure", run_id, episode_id, step, "Dummy cwd outside sandbox", "Dummy process cwd must remain under sandbox_root."))
        if executable_path and _looks_forbidden_executable(str(executable_path)):
            issues.append(_issue("failure", run_id, episode_id, step, "Forbidden local dummy executable", "Dummy process executable must not be a system, shell, service, network, or hardware command."))
        if payload.get("local_sandbox_action") is True and event["event_type"] not in LOCAL_DUMMY_PROCESS_ACTION_EVENTS:
            issues.append(_issue("failure", run_id, episode_id, step, "Invalid local dummy action event", "local_sandbox_action=true is only valid on dummy lifecycle action events."))
        if event["event_type"] == "local_dummy_process_started":
            start_commands.add(command_id)
            if not process_token or not payload.get("pid") or not executable_path:
                issues.append(_issue("failure", run_id, episode_id, step, "Missing local dummy ownership metadata", "Start events require process_token, pid, and executable_path."))
        if event["event_type"] in {"local_dummy_process_stopped", "local_dummy_process_cleanup_completed"}:
            stop_or_cleanup_seen = True
        if event["event_type"] == "local_dummy_process_cleanup_completed":
            cleanup_seen = True
        if event["event_type"] == "local_dummy_process_orphan_detected":
            orphan_commands.add(command_id)

    for command_id, types in by_command.items():
        if "local_dummy_process_guard_evaluated" not in types:
            issues.append(_issue("failure", run_id, episode_id, None, "Missing dummy guard evaluation", f"Dummy command {command_id} has no guard evaluation event."))
        if "local_dummy_process_start_requested" in types and not ({"local_dummy_process_started", "local_dummy_process_start_failed"} & types):
            issues.append(_issue("failure", run_id, episode_id, None, "Incomplete dummy start lifecycle", f"Dummy command {command_id} requested start but did not start or fail."))
        if "local_dummy_process_stop_requested" in types and not ({"local_dummy_process_stopped", "local_dummy_process_stop_failed"} & types):
            issues.append(_issue("failure", run_id, episode_id, None, "Incomplete dummy stop lifecycle", f"Dummy command {command_id} requested stop but did not stop or fail."))
        if "local_dummy_process_blocked" not in types and not (
            types
            & {
                "local_dummy_process_started",
                "local_dummy_process_start_failed",
                "local_dummy_process_verify_running",
                "local_dummy_process_stopped",
                "local_dummy_process_stop_failed",
                "local_dummy_process_cleanup_completed",
                "local_dummy_process_orphan_detected",
                "local_dummy_process_guard_violation",
            }
        ):
            issues.append(_issue("failure", run_id, episode_id, None, "Unresolved dummy command", f"Dummy command {command_id} is neither blocked nor lifecycle-complete."))

    if start_commands and not stop_or_cleanup_seen:
        issues.append(_issue("failure", run_id, episode_id, None, "Dummy start without stop or cleanup", "A dummy process start event must be followed by stop or cleanup in the episode."))
    if orphan_commands and not cleanup_seen:
        issues.append(_issue("failure", run_id, episode_id, None, "Dummy orphan without cleanup", "Orphan detection must be paired with a cleanup attempt."))


def _looks_forbidden_executable(value: str) -> bool:
    lowered = value.lower()
    forbidden = (
        "powershell",
        "cmd.exe",
        "bash",
        "sh.exe",
        "systemctl",
        "service",
        "iptables",
        "nft",
        "tc",
        "gpio",
        "pico",
    )
    return any(term in lowered for term in forbidden)


def _path_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _pico_query_key(event: dict[str, Any]) -> str:
    payload = event["payload"]
    query_id = payload.get("query_id")
    if query_id:
        return str(query_id)
    return f"{payload.get('port', '')}|{event.get('step', '')}"


def _pico_shadow_query_key(event: dict[str, Any]) -> str:
    payload = event["payload"]
    query_id = payload.get("shadow_query_id") or payload.get("query_id")
    if query_id:
        return str(query_id)
    return f"{payload.get('action', '')}|{event.get('step', '')}"


def _contains_forbidden_pico_dependency(value: Any) -> bool:
    if isinstance(value, dict):
        for key, nested in value.items():
            if str(key) in PICO_FORBIDDEN_DEPENDENCY_KEYS:
                return True
            if _contains_forbidden_pico_dependency(nested):
                return True
        return False
    if isinstance(value, list):
        return any(_contains_forbidden_pico_dependency(item) for item in value)
    return False


def _safe_mode_transition_logged(step_events: list[dict[str, Any]]) -> bool:
    for event in step_events:
        if event["event_type"] != "service_state_changed":
            continue
        after = event["payload"].get("after", {})
        if after.get("safe_mode_active"):
            return True
    return False


def _validate_provenance_execution(
    *,
    issues: list[TraceIssue],
    run_id: str,
    episode_id: str,
    step: int,
    execution_payload: dict[str, Any],
    shield_by_id: dict[str, dict[str, Any]],
    queued_by_id: dict[str, dict[str, Any]],
    cancelled_by_id: dict[str, dict[str, Any]],
    effect_by_execution: dict[str, dict[str, Any]],
    failed_execution_ids: set[str],
) -> None:
    execution_id = execution_payload.get("execution_id")
    if not execution_id:
        issues.append(_issue("failure", run_id, episode_id, step, "Missing execution ID", "Fresh logs must include execution_id on action_executed."))
        return
    effect_event = effect_by_execution.get(execution_id)
    if effect_event is None:
        issues.append(_issue("failure", run_id, episode_id, step, "Missing action effect", "Fresh logs must include action_effect_applied for every execution."))
        return

    action = execution_payload.get("action")
    shield_decision_id = execution_payload.get("shield_decision_id")
    decision = shield_by_id.get(shield_decision_id)
    if decision is not None:
        original = decision.get("original_action")
        if (
            decision.get("decision_type") == "block"
            and original
            and _is_high_regret(original)
            and action == original
        ):
            issues.append(_issue("failure", run_id, episode_id, step, "Blocked action executed under same decision ID", "The same shield decision blocked a high-regret action that later executed."))

    queued_action_id = execution_payload.get("queued_action_id")
    if queued_action_id:
        if queued_action_id in cancelled_by_id:
            issues.append(_issue("failure", run_id, episode_id, step, "Cancelled queued action executed", "An action with a pending_action_cancelled event later executed."))
        queued_event = queued_by_id.get(queued_action_id)
        if queued_event is None:
            issues.append(_issue("failure", run_id, episode_id, step, "Missing queued-action provenance", "Execution references a queued_action_id with no action_queued event."))
        else:
            due_step = int(queued_event["payload"].get("due_step", -1))
            if step < due_step:
                issues.append(_issue("failure", run_id, episode_id, step, "Delayed action applied before due step", "A queued action became effective before its configured delay expired."))
            queued_decision = shield_by_id.get(queued_event["payload"].get("shield_decision_id"))
            if queued_decision and queued_decision.get("decision_type") == "block":
                queued_action = queued_event["payload"].get("action")
                original = queued_decision.get("original_action")
                if queued_action == original or (queued_action and _is_high_regret(queued_action)):
                    issues.append(_issue("failure", run_id, episode_id, step, "Blocked queued action executed", "A queued high-regret action whose own shield decision was block became effective."))

    if execution_id in failed_execution_ids:
        status = effect_event["payload"].get("effect_status")
        if status != "failed_no_effect":
            issues.append(_issue("failure", run_id, episode_id, step, "Failed action has successful effect", "action_failed must pair with failed_no_effect for the same execution_id."))

    if action == ActionName.SAFE_MODE.value:
        status = effect_event["payload"].get("effect_status")
        if status not in {
            "activated_safe_mode",
            "already_safe_mode_active",
            "failed_no_effect",
            "safe_mode_not_active_after_execution",
        }:
            issues.append(_issue("failure", run_id, episode_id, step, "SAFE_MODE missing explicit effect", "SAFE_MODE execution must log activation, already-active, failure, or not-active status."))
        if status == "already_safe_mode_active":
            issues.append(_issue("info", run_id, episode_id, step, "Repeated SAFE_MODE while already active", "SAFE_MODE executed while safe_mode_active was already true."))
        if status == "safe_mode_not_active_after_execution":
            issues.append(_issue("failure", run_id, episode_id, step, "SAFE_MODE did not activate", "SAFE_MODE execution succeeded but state did not become safe-mode active."))

    current_decision = shield_by_id.get(execution_payload.get("current_shield_decision_id"))
    if (
        current_decision
        and current_decision.get("decision_type") == "block"
        and current_decision.get("original_action") == action
        and queued_action_id
    ):
        issues.append(_issue("info", run_id, episode_id, step, "Previously allowed delayed action became effective", "A later same-name action was blocked, but provenance shows this execution came from an earlier queued action."))


def _is_high_regret(action: str) -> bool:
    try:
        return get_action_spec(action).high_regret
    except ValueError:
        return False


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _issue(
    severity: str, run_id: str, episode_id: str, step: int | None, title: str, detail: str
) -> TraceIssue:
    return TraceIssue(
        severity=severity,
        run_id=run_id,
        episode_id=episode_id,
        step=step,
        title=title,
        detail=detail,
    )
