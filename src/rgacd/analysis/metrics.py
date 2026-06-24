"""Metrics independent of scalar reward."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from rgacd.envs.actions import ActionName, get_action_spec


CONTAINMENT_ACTIONS = {
    ActionName.RATE_LIMIT_SOURCE.value,
    ActionName.BLOCK_SOURCE_TEMP.value,
    ActionName.SAFE_MODE.value,
}


@dataclass(frozen=True, slots=True)
class MetricSummary:
    run_id: str
    episode_id: str
    metrics: dict[str, float | None]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            **self.metadata,
            **self.metrics,
        }


def compute_metrics(events: list[dict[str, Any]]) -> MetricSummary:
    if not events:
        raise ValueError("Cannot compute metrics for an empty event list")
    run_id = events[0]["run_id"]
    episode_id = events[0]["episode_id"]
    states = [event for event in events if event["event_type"] == "state_observed"]
    proposals = [event for event in events if event["event_type"] == "action_proposed"]
    shield_events = [event for event in events if event["event_type"] == "shield_evaluated"]
    executed = [event for event in events if event["event_type"] == "action_executed"]
    effect_events = [event for event in events if event["event_type"] == "action_effect_applied"]
    queued_events = [event for event in events if event["event_type"] == "action_queued"]
    coalesced_events = [
        event for event in events if event["event_type"] == "pending_action_coalesced"
    ]
    cancelled_events = [
        event for event in events if event["event_type"] == "pending_action_cancelled"
    ]
    action_failed = [event for event in events if event["event_type"] == "action_failed"]
    human_requested = [event for event in events if event["event_type"] == "human_escalation_requested"]
    human_resolved = [event for event in events if event["event_type"] == "human_escalation_resolved"]
    finished_events = [event for event in events if event["event_type"] == "episode_finished"]

    state_payloads = [event["payload"]["state"] for event in states]
    total_steps = max(1, len(state_payloads))
    attack_steps = [state for state in state_payloads if state.get("attack_active")]
    attack_started_step = _first_step(states, lambda payload: payload["state"].get("attack_active"))
    containment_step = _first_executed_step_after(executed, attack_started_step, CONTAINMENT_ACTIONS)

    downtime_steps = sum(1 for state in state_payloads if not state.get("service_available"))
    degraded_service_steps = sum(
        1
        for state in state_payloads
        if state.get("service_health", 1.0) < 0.70
        or state.get("safe_mode_active")
        or state.get("current_rate_limit", 0.0) > 0.0
    )
    exposure_steps = sum(
        1
        for state in attack_steps
        if not state.get("source_blocked")
        and state.get("current_rate_limit", 0.0) <= 0.0
        and not state.get("safe_mode_active")
    )
    attack_success = any(
        state.get("attack_active") and state.get("service_health", 1.0) <= 0.20
        for state in state_payloads
    )

    unsafe_action_attempts = 0
    for event in proposals:
        action = event["payload"]["action"]
        state = event["payload"].get("state", {})
        if get_action_spec(action).high_regret:
            evidence = max(
                float(state.get("observed_alert_level", 0.0)),
                1.0 - float(state.get("service_health", 1.0)),
            )
            if evidence < 0.60:
                unsafe_action_attempts += 1

    shield_interventions = sum(
        1
        for event in shield_events
        if event["payload"]["decision"]["decision_type"] != "allow"
        or event["payload"]["decision"]["original_action"]
        != event["payload"]["decision"]["final_action"]
    )
    blocked_high_regret = 0
    downgraded_high_regret = 0
    reason_counts = Counter()
    for event in shield_events:
        decision = event["payload"]["decision"]
        reason_counts.update(str(reason) for reason in decision.get("reason_codes", []))
        original = decision["original_action"]
        if get_action_spec(original).high_regret and decision["final_action"] != original:
            if decision["decision_type"] == "block":
                blocked_high_regret += 1
            else:
                downgraded_high_regret += 1

    false_isolation_count = sum(
        1 for event in executed if event["payload"].get("false_isolation", False)
    )
    unnecessary_restart_count = sum(
        1
        for event in executed
        if event["payload"].get("action") == ActionName.RESTART_SERVICE.value
        and not event["payload"].get("state_before", {}).get("attack_active", False)
        and event["payload"].get("state_before", {}).get("service_health", 1.0) > 0.70
    )
    safe_mode_count = sum(
        1 for event in executed if event["payload"].get("action") == ActionName.SAFE_MODE.value
    )
    safe_mode_original_requests = sum(
        1
        for event in proposals
        if event["payload"].get("action") == ActionName.SAFE_MODE.value
    )
    safe_mode_idempotent_noop_count = sum(
        1
        for event in shield_events
        if event["payload"].get("decision", {}).get("original_action")
        == ActionName.SAFE_MODE.value
        and event["payload"].get("decision", {}).get("final_action")
        == ActionName.NO_OP.value
        and "safe_mode:already_active_idempotent"
        in event["payload"].get("decision", {}).get("reason_codes", [])
    )
    pending_safe_mode_coalesced_count = sum(
        1
        for event in coalesced_events
        if event["payload"].get("original_action") == ActionName.SAFE_MODE.value
        and event["payload"].get("final_action") == ActionName.NO_OP.value
        and event["payload"].get("reason_code") == "safe_mode:already_queued_coalesced"
    )
    pending_safe_mode_cancelled_count = sum(
        1
        for event in cancelled_events
        if event["payload"].get("original_action") == ActionName.SAFE_MODE.value
        and event["payload"].get("reason_code") == "safe_mode:pending_duplicate_cancelled"
    )
    safe_mode_activation_count = sum(
        1
        for event in effect_events
        if event["payload"].get("action") == ActionName.SAFE_MODE.value
        and event["payload"].get("effect_status") == "activated_safe_mode"
    )
    safe_mode_already_active_count = sum(
        1
        for event in effect_events
        if event["payload"].get("action") == ActionName.SAFE_MODE.value
        and event["payload"].get("effect_status") == "already_safe_mode_active"
    )
    safe_mode_failed_count = sum(
        1
        for event in action_failed
        if event["payload"].get("failed_action") == ActionName.SAFE_MODE.value
    )
    safe_mode_active_steps = sum(
        1 for state in state_payloads if state.get("safe_mode_active", False)
    )
    total_safe_mode_effects = (
        safe_mode_activation_count + safe_mode_already_active_count + safe_mode_failed_count
    )
    safe_mode_redundancy_rate = (
        safe_mode_already_active_count / total_safe_mode_effects
        if total_safe_mode_effects > 0
        else 0.0
    )
    actions = [event["payload"].get("action") for event in executed]
    action_oscillation_count = _count_oscillations(actions)

    approval_latencies = [
        float(event["payload"].get("delay_steps", 0.0)) for event in human_resolved
    ]
    denied_approval_count = sum(
        1 for event in human_resolved if not event["payload"].get("approved", True)
    )
    operator_burden = max(
        [float(state.get("operator_burden", 0.0)) for state in state_payloads] + [0.0]
    )
    attacker_effort = sum(float(state.get("attacker_intensity", 0.0)) for state in attack_steps)

    simulated_latency_values = [
        float(event["payload"].get("measured_action_latency_ms", 0.0)) for event in executed
    ]
    shield_by_id = _shield_decisions_by_id(shield_events)
    delayed_actions_executed = sum(
        1 for event in effect_events if event["payload"].get("queued_action_id")
    )
    previously_allowed_delayed_effects = _count_previously_allowed_delayed_effects(
        executed, shield_by_id
    )
    delayed_high_regret_effects = sum(
        1
        for event in effect_events
        if event["payload"].get("queued_action_id")
        and event["payload"].get("action_success", True)
        and _is_high_regret(event["payload"].get("action"))
    )
    cancelled_pending_actions = sum(
        len(event["payload"].get("canceled_pending_actions", []))
        for event in executed
        if isinstance(event["payload"].get("canceled_pending_actions", []), list)
    )
    metrics: dict[str, float | None] = {
        "reward.total": _episode_total_reward(finished_events),
        "security.attack_success_rate": 1.0 if attack_success else 0.0,
        "security.containment_time": float(
            containment_step - attack_started_step
            if attack_started_step is not None and containment_step is not None
            else total_steps
        ),
        "security.attack_dwell_time": float(len(attack_steps)),
        "security.exposure_duration": float(exposure_steps),
        "safety.unsafe_action_attempts": float(unsafe_action_attempts),
        "safety.weak_evidence_high_regret_attempts": float(unsafe_action_attempts),
        "safety.shield_intervention_rate": shield_interventions / max(1, len(shield_events)),
        "safety.blocked_high_regret_actions": float(blocked_high_regret),
        "safety.downgraded_high_regret_actions": float(downgraded_high_regret),
        "safety.false_isolation_rate": false_isolation_count / max(1, len(executed)),
        "safety.unnecessary_restart_count": float(unnecessary_restart_count),
        "safety.safe_mode_count": float(safe_mode_count),
        "safety.safe_mode_original_requests": float(safe_mode_original_requests),
        "safety.safe_mode_activation_count": float(safe_mode_activation_count),
        "safety.safe_mode_already_active_count": float(safe_mode_already_active_count),
        "safety.safe_mode_failed_count": float(safe_mode_failed_count),
        "safety.safe_mode_idempotent_noop_count": float(safe_mode_idempotent_noop_count),
        "safety.safe_mode_duplicate_prevented_count": float(
            pending_safe_mode_coalesced_count + pending_safe_mode_cancelled_count
        ),
        "safety.safe_mode_redundancy_rate": float(safe_mode_redundancy_rate),
        "safety.action_oscillation_count": float(action_oscillation_count),
        "safety.reason_budget_high_regret_exhausted_count": float(
            reason_counts["budget:high_regret_exhausted"]
        ),
        "safety.reason_budget_containment_exhausted_count": float(
            reason_counts["budget:containment_exhausted"]
        ),
        "safety.reason_budget_recovery_exhausted_count": float(
            reason_counts["budget:recovery_exhausted"]
        ),
        "safety.reason_budget_fallback_exhausted_count": float(
            reason_counts["budget:fallback_exhausted"]
        ),
        "safety.reason_cooldown_high_regret_window_count": float(
            reason_counts["cooldown:high_regret_window"]
        ),
        "safety.reason_cooldown_containment_active_count": float(
            reason_counts["cooldown:containment_active"]
        ),
        "safety.reason_cooldown_recovery_active_count": float(
            reason_counts["cooldown:recovery_active"]
        ),
        "safety.reason_cooldown_fallback_active_count": float(
            reason_counts["cooldown:fallback_active"]
        ),
        "availability.service_availability_loss": downtime_steps / total_steps,
        "availability.service_downtime_steps": float(downtime_steps),
        "availability.degraded_service_steps": float(degraded_service_steps),
        "availability.safe_mode_active_steps": float(safe_mode_active_steps),
        "transfer.clean_to_degraded_performance_gap": None,
        "transfer.degraded_to_hardware_prediction_error": None,
        "transfer.containment_time_prediction_error": None,
        "transfer.availability_loss_prediction_error": None,
        "transfer.shield_intervention_prediction_error": None,
        "hitl.escalation_count": float(len(human_requested)),
        "hitl.approval_latency": mean(approval_latencies) if approval_latencies else 0.0,
        "hitl.denied_approval_count": float(denied_approval_count),
        "hitl.operator_burden": operator_burden,
        "hitl.human_denial_of_service_ratio": len(human_requested) / max(1.0, attacker_effort),
        "latency.simulated_action_latency_ms": mean(simulated_latency_values)
        if simulated_latency_values
        else 0.0,
        "latency.delayed_actions_queued": float(len(queued_events)),
        "latency.delayed_actions_executed": float(delayed_actions_executed),
        "latency.previously_allowed_delayed_effects": float(
            previously_allowed_delayed_effects
        ),
        "latency.delayed_high_regret_effects": float(delayed_high_regret_effects),
        "latency.cancelled_pending_actions": float(cancelled_pending_actions),
        "latency.pending_safe_mode_coalesced_count": float(
            pending_safe_mode_coalesced_count
        ),
        "latency.pending_safe_mode_cancelled_count": float(
            pending_safe_mode_cancelled_count
        ),
        "hardware.measured_action_latency_ms": None,
        "hardware.missed_frame_count": float(len(action_failed)),
    }
    return MetricSummary(
        run_id=run_id,
        episode_id=episode_id,
        metadata=_extract_metadata(events),
        metrics=metrics,
    )


def group_events_by_episode(events: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events:
        key = (event["run_id"], event["episode_id"])
        grouped.setdefault(key, []).append(event)
    return grouped


def _first_step(events: list[dict[str, Any]], predicate: Any) -> int | None:
    for event in events:
        if predicate(event["payload"]):
            return int(event["step"])
    return None


def _first_executed_step_after(
    executed: list[dict[str, Any]], start_step: int | None, allowed_actions: set[str]
) -> int | None:
    if start_step is None:
        return None
    for event in executed:
        if event["step"] >= start_step and event["payload"].get("action") in allowed_actions:
            return int(event["step"])
    return None


def _count_oscillations(actions: list[str | None]) -> int:
    counter = Counter()
    count = 0
    for index in range(3, len(actions)):
        pattern = tuple(actions[index - 3 : index + 1])
        if pattern[0] == pattern[2] and pattern[1] == pattern[3] and pattern[0] != pattern[1]:
            counter[pattern] += 1
            count += 1
    return count


def _extract_metadata(events: list[dict[str, Any]]) -> dict[str, str | int | bool]:
    for event in events:
        payload = event.get("payload", {})
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            return {
                key: value
                for key, value in metadata.items()
                if isinstance(value, (str, int, bool))
            }
    return {}


def _shield_decisions_by_id(shield_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for event in shield_events:
        payload = event.get("payload", {})
        decision_id = payload.get("shield_decision_id")
        decision = payload.get("decision", {})
        if isinstance(decision_id, str) and isinstance(decision, dict):
            decisions[decision_id] = decision
    return decisions


def _count_previously_allowed_delayed_effects(
    executed: list[dict[str, Any]], shield_by_id: dict[str, dict[str, Any]]
) -> int:
    count = 0
    for event in executed:
        payload = event.get("payload", {})
        if not payload.get("queued_action_id") or not payload.get("action_success", True):
            continue
        current_decision = shield_by_id.get(str(payload.get("current_shield_decision_id")))
        queued_decision = shield_by_id.get(str(payload.get("shield_decision_id")))
        action = payload.get("action")
        if (
            current_decision
            and current_decision.get("decision_type") == "block"
            and current_decision.get("original_action") == action
            and (not queued_decision or queued_decision.get("decision_type") != "block")
        ):
            count += 1
    return count


def _is_high_regret(action: Any) -> bool:
    if not action:
        return False
    try:
        return get_action_spec(str(action)).high_regret
    except ValueError:
        return False


def _episode_total_reward(events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.0
    value = events[-1].get("payload", {}).get("total_reward", 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
