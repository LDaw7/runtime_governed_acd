"""Lifecycle trace-contract monitor (Order 1 of the differential-falsification programme).

An *extension* of `trace_validator` (it reuses `TraceIssue`), not a parallel
subsystem. It checks five lifecycle/shadow invariants on the real shield-decision
schema so that, before differential falsification runs, every governed decision
is mechanically observable and self-consistent:

1. a changed final action carries a (recognised) reason code;
2. proposer action-class budgets and v2 coverage-refresh credits are separately
   conserved (non-increasing, non-negative, no credit created/destroyed, refresh
   credits change only at refresh decisions and by exactly one);
3. each execution / queued action resolves at most once;
4. a coverage-continuity refresh reason matches its stated effect (rate-limit);
5. shadow/Pico telemetry never appears as a reason for a software decision.

It is observational only: it reads logs and never changes shield, simulator,
reward, or action-space behaviour.
"""

from __future__ import annotations

from typing import Any

from rgacd.analysis.trace_validator import TraceIssue
from rgacd.envs.actions import ActionName

RATE_LIMIT_ACTION = ActionName.RATE_LIMIT_SOURCE.value
REFRESH_REASON = "coverage_continuity:refresh_rate_limit"

# Reason-code namespaces emitted by the shield (prefix before ':'); plus the
# bare "unshielded" pass-through code. Unknown namespaces are warned, not failed.
RECOGNISED_REASON_NAMESPACES: frozenset[str] = frozenset(
    {
        "unshielded",
        "shield",
        "safe_mode",
        "fallback",
        "anti_oscillation",
        "witness",
        "human",
        "cooldown",
        "budget",
        "risk_gate",
        "coverage_continuity",
        "audit",
        "illegal",
        "legality",
    }
)
SHADOW_REASON_NAMESPACES: frozenset[str] = frozenset({"pico", "shadow"})


def _issue(severity: str, run_id: str, episode_id: str, step: int | None, title: str, detail: str) -> TraceIssue:
    return TraceIssue(severity=severity, run_id=run_id, episode_id=episode_id, step=step, title=title, detail=detail)


def _namespace(reason: str) -> str:
    return reason.split(":", 1)[0] if ":" in reason else reason


def validate_lifecycle_contract(events: list[dict[str, Any]]) -> list[TraceIssue]:
    """Return lifecycle/shadow contract issues for one episode's events."""
    if not events:
        return []
    issues: list[TraceIssue] = []
    run_id = events[0]["run_id"]
    episode_id = events[0]["episode_id"]

    prev_budgets: dict[str, Any] | None = None
    prev_refresh_remaining: int | None = None
    refresh_total: int | None = None

    for event in events:
        if event["event_type"] != "shield_evaluated":
            continue
        step = int(event["step"])
        decision = event["payload"].get("decision", {})
        original = decision.get("original_action")
        final = decision.get("final_action")
        reasons = list(decision.get("reason_codes", []))
        reasons_logged = "reason_codes" in decision
        state_after = decision.get("shield_state_after", {})
        is_refresh = REFRESH_REASON in reasons

        # --- INV1: a changed action must carry a (recognised) reason code ---
        # Compatibility: only enforced when the decision actually logs the
        # reason_codes field. Real shield logs always do; minimal/legacy
        # fixtures that omit the field entirely are not retro-failed.
        if final is not None and original is not None and final != original:
            if reasons_logged and not reasons:
                issues.append(_issue("failure", run_id, episode_id, step, "Changed action without reason code", "A shield decision changed the final action but logged an empty reason_codes."))
            for reason in reasons:
                if _namespace(reason) in SHADOW_REASON_NAMESPACES:
                    continue  # handled by INV5 below
                if _namespace(reason) not in RECOGNISED_REASON_NAMESPACES:
                    issues.append(_issue("warning", run_id, episode_id, step, "Unrecognised reason-code namespace", f"Reason code {reason!r} has an unrecognised namespace."))

        # --- INV5: shadow/Pico telemetry must not drive a software decision -
        for reason in reasons:
            if _namespace(reason) in SHADOW_REASON_NAMESPACES:
                issues.append(_issue("failure", run_id, episode_id, step, "Shadow telemetry influenced a shield decision", f"Reason code {reason!r} attributes a software decision to shadow/Pico telemetry."))

        # --- INV4: refresh reason must match its stated rate-limit effect ---
        if is_refresh and final != RATE_LIMIT_ACTION:
            issues.append(_issue("failure", run_id, episode_id, step, "Refresh reason without rate-limit action", f"A coverage-continuity refresh reason was logged but the final action was {final!r}, not {RATE_LIMIT_ACTION}."))

        # --- INV2: budget + refresh-credit conservation --------------------
        budgets = state_after.get("remaining_action_class_budgets") or {}
        for cls, remaining in budgets.items():
            if isinstance(remaining, int) and remaining < 0:
                issues.append(_issue("failure", run_id, episode_id, step, "Negative action-class budget", f"Action class {cls!r} reports a negative remaining budget."))
            if prev_budgets is not None and cls in prev_budgets:
                if isinstance(remaining, int) and isinstance(prev_budgets[cls], int) and remaining > prev_budgets[cls]:
                    issues.append(_issue("failure", run_id, episode_id, step, "Action-class budget increased mid-episode", f"Action class {cls!r} budget rose from {prev_budgets[cls]} to {remaining} within one episode."))
        if budgets:
            prev_budgets = dict(budgets)

        if "coverage_continuity_refreshes_remaining" in state_after:
            remaining_r = state_after.get("coverage_continuity_refreshes_remaining")
            used_r = state_after.get("coverage_continuity_refreshes_used")
            if isinstance(remaining_r, int):
                if remaining_r < 0:
                    issues.append(_issue("failure", run_id, episode_id, step, "Negative refresh credits", "v2 coverage-refresh credits remaining went negative."))
                if isinstance(used_r, int):
                    total = remaining_r + used_r
                    if refresh_total is None:
                        refresh_total = total
                    elif total != refresh_total:
                        issues.append(_issue("failure", run_id, episode_id, step, "Refresh-credit conservation violated", f"used+remaining changed from {refresh_total} to {total}; a refresh credit was created or destroyed."))
                if prev_refresh_remaining is not None:
                    consumed = prev_refresh_remaining - remaining_r
                    if consumed < 0:
                        issues.append(_issue("failure", run_id, episode_id, step, "Refresh credits increased mid-episode", f"Refresh credits rose from {prev_refresh_remaining} to {remaining_r}."))
                    elif is_refresh and consumed != 1:
                        issues.append(_issue("failure", run_id, episode_id, step, "Refresh decision mis-accounted", f"A refresh decision consumed {consumed} credits (expected exactly 1)."))
                    elif not is_refresh and consumed != 0:
                        issues.append(_issue("failure", run_id, episode_id, step, "Refresh credit consumed without a refresh decision", f"{consumed} refresh credit(s) were consumed at a non-refresh decision."))
                prev_refresh_remaining = remaining_r

    issues.extend(_check_single_resolution(events, run_id, episode_id))
    return issues


def _check_single_resolution(events: list[dict[str, Any]], run_id: str, episode_id: str) -> list[TraceIssue]:
    """INV3: each execution_id and queued action resolves at most once."""
    issues: list[TraceIssue] = []
    seen_executions: set[str] = set()
    executed_queue_ids: set[str] = set()
    cancelled_queue_ids: set[str] = set()

    for event in events:
        payload = event.get("payload", {})
        if event["event_type"] == "action_executed":
            execution_id = payload.get("execution_id")
            if execution_id:
                if execution_id in seen_executions:
                    issues.append(_issue("failure", run_id, episode_id, int(event["step"]), "Duplicate execution", f"execution_id {execution_id!r} appears on more than one action_executed event."))
                seen_executions.add(execution_id)
            queued_id = payload.get("queued_action_id")
            if queued_id:
                if queued_id in executed_queue_ids:
                    issues.append(_issue("failure", run_id, episode_id, int(event["step"]), "Queued action executed more than once", f"queued_action_id {queued_id!r} became effective more than once."))
                executed_queue_ids.add(queued_id)
        elif event["event_type"] == "pending_action_cancelled":
            queued_id = payload.get("queued_action_id")
            if queued_id:
                cancelled_queue_ids.add(queued_id)

    for queued_id in executed_queue_ids & cancelled_queue_ids:
        issues.append(_issue("failure", run_id, episode_id, None, "Queued action both executed and cancelled", f"queued_action_id {queued_id!r} has both a cancellation and an execution."))
    return issues
