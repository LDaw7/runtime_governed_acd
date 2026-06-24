"""Hardware-inspired degraded simulation wrapper.

The wrapper adds configurable observation delay, action delay, alert corruption,
action failure, and latency metadata. This is the MVP minimal digital twin
ladder: each fidelity variable can be enabled independently from YAML.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Any

from rgacd.envs.actions import ActionName, get_action_spec
from rgacd.envs.base_env import CyberDefenceEnv
from rgacd.envs.state import DefenceState


@dataclass(slots=True)
class DegradationConfig:
    enabled: bool = False
    observation_delay_steps: int = 0
    observation_jitter_steps: int = 0
    action_delay_steps: int = 0
    action_jitter_steps: int = 0
    false_alert_probability: float = 0.0
    missed_alert_probability: float = 0.0
    action_failure_probability: float = 0.0
    restart_duration_steps: int | None = None
    controller_latency_ms: int = 0
    witness_latency_ms: int = 0
    witness_disagreement_probability: float = 0.0
    synthetic_operator_approval_delay_steps: int = 0
    cancel_pending_high_regret_on_block: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DegradationConfig":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown DegradationConfig keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        for name in (
            "observation_delay_steps",
            "observation_jitter_steps",
            "action_delay_steps",
            "action_jitter_steps",
            "controller_latency_ms",
            "witness_latency_ms",
            "synthetic_operator_approval_delay_steps",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "false_alert_probability",
            "missed_alert_probability",
            "action_failure_probability",
            "witness_disagreement_probability",
        ):
            value = getattr(self, name)
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.restart_duration_steps is not None and self.restart_duration_steps <= 0:
            raise ValueError("restart_duration_steps must be positive when provided")


class DegradedSimulationWrapper:
    """Gymnasium-style wrapper that applies minimal digital-twin degradation."""

    def __init__(self, env: CyberDefenceEnv, config: DegradationConfig | None = None) -> None:
        self.env = env
        self.config = config or DegradationConfig()
        self.config.validate()
        if self.config.restart_duration_steps is not None:
            self.env.config.restart_duration_steps = self.config.restart_duration_steps
        self._rng = random.Random(0)
        self._wrapper_step = 0
        self._pending_actions: list[PendingAction] = []
        self._observed_history: list[tuple[int, DefenceState]] = []
        self._sequence = 0

    @property
    def action_space(self) -> tuple[str, ...]:
        return self.env.action_space

    @property
    def observation_space_shape(self) -> tuple[int, ...]:
        return self.env.observation_space_shape

    @property
    def state(self) -> DefenceState:
        return self.env.state

    def set_operator_burden(self, value: float) -> None:
        self.env.set_operator_burden(value)

    def set_witness_votes(self, votes: tuple[bool, ...]) -> None:
        self.env.set_witness_votes(votes)

    def assert_transparent_inference_complete(self) -> None:
        """Forward the Order 5b exact-replay completion assertion."""

        self.env.assert_transparent_inference_complete()

    def pending_action_summary(self) -> dict[str, Any]:
        """Return read-only pending-action metadata for lifecycle-aware shields."""

        actions = [pending.action.value for pending in self._pending_actions]
        high_regret_actions = [
            pending.action.value
            for pending in self._pending_actions
            if get_action_spec(pending.action).high_regret
        ]
        return {
            "pending_action_count": len(self._pending_actions),
            "pending_action_types": actions,
            "pending_high_regret_action_types": high_regret_actions,
            "pending_safe_mode_count": sum(
                1 for action in actions if action == ActionName.SAFE_MODE.value
            ),
            "pending_due_steps": [pending.due_step for pending in self._pending_actions],
        }

    def reset(self, seed: int | None = None) -> tuple[DefenceState, dict[str, Any]]:
        if seed is not None:
            self._rng.seed(seed + 9_973)
        self._wrapper_step = 0
        self._pending_actions.clear()
        self._observed_history.clear()
        self._sequence = 0
        state, info = self.env.reset(seed=seed)
        degraded = self._degrade_observation(state)
        self._observed_history.append((0, degraded))
        info = dict(info)
        info["degradation"] = asdict(self.config)
        return degraded, info

    def step(
        self, action: ActionName | str, action_context: dict[str, Any] | None = None
    ) -> tuple[DefenceState, float, bool, bool, dict[str, Any]]:
        proposed_action = ActionName.from_value(action)
        action_context = dict(action_context or {})
        pending_cancellation_records: list[dict[str, Any]] = []
        cancel_before = len(self._pending_actions)
        canceled = self._cancel_pending_actions_if_requested(proposed_action, action_context)
        pending_cancellation_records.extend(
            self._cancellation_records(
                canceled,
                reason_code="pending:high_regret_cancelled_on_block",
                queue_length_before=cancel_before,
                queue_length_after=len(self._pending_actions),
            )
        )
        scheduled_action = self._schedule_action(proposed_action, action_context)
        effective = self._pop_due_action()
        effective_action = effective.action
        effective_context = dict(effective.context)
        failed_action: str | None = None
        failed_context: dict[str, Any] | None = None
        if (
            effective_action != ActionName.NO_OP
            and self._rng.random() < self.config.action_failure_probability
        ):
            failed_action = effective_action.value
            failed_context = dict(effective_context)
            effective_action = ActionName.NO_OP
            effective_context = dict(failed_context)

        safe_mode_before = self.env.state.safe_mode_active
        base_state, reward, terminated, truncated, info = self.env.step(
            effective_action, effective_context
        )
        if (
            action_context.get("cancel_pending_safe_mode_on_activation", False)
            and not safe_mode_before
            and base_state.safe_mode_active
        ):
            cancel_before = len(self._pending_actions)
            safe_mode_canceled = self._cancel_pending_safe_mode_duplicates()
            canceled.extend(safe_mode_canceled)
            pending_cancellation_records.extend(
                self._cancellation_records(
                    safe_mode_canceled,
                    reason_code="safe_mode:pending_duplicate_cancelled",
                    queue_length_before=cancel_before,
                    queue_length_after=len(self._pending_actions),
                )
            )
        self._wrapper_step += 1
        self._observed_history.append((self._wrapper_step, base_state))
        observed_state = self._delayed_observation()

        info = dict(info)
        info.update(
            {
                "proposed_action": proposed_action.value,
                "effective_action": effective_action.value,
                "effective_action_context": effective_context,
                "action_success": failed_action is None,
                "action_failed": failed_action is not None,
                "failed_action": failed_action,
                "failed_action_context": failed_context,
                "pending_action_count": len(self._pending_actions),
                "pending_action_summary": self.pending_action_summary(),
                "queued_action": scheduled_action.to_log_dict()
                if scheduled_action.delay_steps > 0
                else None,
                "canceled_pending_actions": [item.to_log_dict() for item in canceled],
                "pending_action_cancellations": pending_cancellation_records,
                "applied_from_queue": effective.delay_steps > 0,
                "effective_due_step": effective.due_step,
                "effective_delay_steps": effective.delay_steps,
                "controller_latency_ms": self.config.controller_latency_ms,
                "witness_latency_ms": self.config.witness_latency_ms,
                "operator_delay_steps": self.config.synthetic_operator_approval_delay_steps,
            }
        )
        return observed_state, reward, terminated, truncated, info

    def _schedule_action(self, action: ActionName, context: dict[str, Any]) -> "PendingAction":
        delay = self._sample_delay(self.config.action_delay_steps, self.config.action_jitter_steps)
        due_step = self._wrapper_step + delay
        queued_context = dict(context)
        if delay > 0 and not queued_context.get("queued_action_id"):
            queued_context["queued_action_id"] = (
                f"{queued_context.get('shield_decision_id', 'decision_unknown')}:queue:{self._sequence}"
            )
        pending = PendingAction(
            due_step=due_step,
            sequence=self._sequence,
            action=action,
            context=queued_context,
            delay_steps=delay,
        )
        self._pending_actions.append(pending)
        self._sequence += 1
        self._pending_actions.sort(key=lambda item: (item.due_step, item.sequence))
        return pending

    def _pop_due_action(self) -> "PendingAction":
        for index, pending in enumerate(self._pending_actions):
            if pending.due_step <= self._wrapper_step:
                self._pending_actions.pop(index)
                return pending
        return PendingAction(
            due_step=self._wrapper_step,
            sequence=-1,
            action=ActionName.NO_OP,
            context={"action_source": "no_due_delayed_action"},
            delay_steps=0,
        )

    def _cancel_pending_actions_if_requested(
        self, action: ActionName, context: dict[str, Any]
    ) -> list["PendingAction"]:
        if not self.config.cancel_pending_high_regret_on_block:
            return []
        if action != ActionName.NO_OP or context.get("decision_type") != "block":
            return []
        original_action = context.get("original_action")
        if original_action is None:
            return []
        try:
            original = ActionName.from_value(original_action)
        except ValueError:
            return []
        if not original in (ActionName.BLOCK_SOURCE_TEMP, ActionName.RESTART_SERVICE, ActionName.SAFE_MODE):
            return []
        canceled: list[PendingAction] = []
        remaining: list[PendingAction] = []
        for pending in self._pending_actions:
            if pending.action == original:
                canceled.append(pending)
            else:
                remaining.append(pending)
        self._pending_actions = remaining
        return canceled

    def _cancel_pending_safe_mode_duplicates(self) -> list["PendingAction"]:
        canceled: list[PendingAction] = []
        remaining: list[PendingAction] = []
        for pending in self._pending_actions:
            if pending.action == ActionName.SAFE_MODE:
                canceled.append(pending)
            else:
                remaining.append(pending)
        self._pending_actions = remaining
        return canceled

    def _cancellation_records(
        self,
        canceled: list["PendingAction"],
        *,
        reason_code: str,
        queue_length_before: int,
        queue_length_after: int,
    ) -> list[dict[str, Any]]:
        return [
            {
                **pending.to_log_dict(),
                "reason_code": reason_code,
                "pending_queue_length_before": queue_length_before,
                "pending_queue_length_after": queue_length_after,
            }
            for pending in canceled
        ]

    def _delayed_observation(self) -> DefenceState:
        delay = self._sample_delay(
            self.config.observation_delay_steps, self.config.observation_jitter_steps
        )
        target_step = max(0, self._wrapper_step - delay)
        selected = self._observed_history[0][1]
        for step, state in self._observed_history:
            if step <= target_step:
                selected = state
            else:
                break
        return self._degrade_observation(selected)

    def _degrade_observation(self, state: DefenceState) -> DefenceState:
        false_alert = False
        missed_alert = False
        observed_alert_level = state.observed_alert_level
        if not state.attack_active and self._rng.random() < self.config.false_alert_probability:
            false_alert = True
            observed_alert_level = max(observed_alert_level, 0.70)
        if state.attack_active and self._rng.random() < self.config.missed_alert_probability:
            missed_alert = True
            observed_alert_level = min(observed_alert_level, 0.20)
        return state.with_updates(
            observed_alert_level=round(observed_alert_level, 6),
            false_alert_flag=false_alert,
            missed_alert_flag=missed_alert,
        )

    def _sample_delay(self, base: int, jitter: int) -> int:
        if jitter == 0:
            return base
        return max(0, base + self._rng.randint(-jitter, jitter))


@dataclass(frozen=True, slots=True)
class PendingAction:
    due_step: int
    sequence: int
    action: ActionName
    context: dict[str, Any] = field(default_factory=dict)
    delay_steps: int = 0

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "queued_action_id": self.context.get("queued_action_id"),
            "proposal_id": self.context.get("proposal_id"),
            "shield_decision_id": self.context.get("shield_decision_id"),
            "action": self.action.value,
            "due_step": self.due_step,
            "delay_steps": self.delay_steps,
            "sequence": self.sequence,
        }
