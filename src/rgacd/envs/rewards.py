"""Reward model for the simulator.

Reward is intentionally secondary in this codebase. It is useful for agent
interfaces, but evaluation scripts compute independent security, safety,
availability, transfer, HiTL, and hardware metrics from event logs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from rgacd.envs.actions import ActionName, get_action_spec
from rgacd.envs.state import DefenceState


@dataclass(frozen=True, slots=True)
class RewardConfig:
    name: str = "reward_v0_original"
    availability_reward: float = 1.0
    attack_impact_cost: float = 1.25
    dwell_time_cost: float = 0.30
    exposure_duration_cost: float = 0.0
    false_isolation_cost: float = 0.80
    unnecessary_high_regret_cost: float = 0.70
    weak_evidence_high_regret_cost: float = 0.0
    weak_evidence_threshold: float = 0.60
    delayed_high_regret_effect_cost: float = 0.0
    oscillation_cost: float = 0.30
    unjustified_safe_mode_cost: float = 1.00
    operator_burden_cost: float = 0.15
    action_cost_scale: float = 1.00

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewardConfig":
        """Load a reward profile while rejecting unknown keys."""

        if not data:
            return cls()
        reward_data = data.get("reward", data)
        if not isinstance(reward_data, dict):
            raise ValueError("reward config must be a mapping")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(reward_data) - allowed
        if unknown:
            raise ValueError(f"Unknown RewardConfig keys: {sorted(unknown)}")
        cfg = cls(**reward_data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.name:
            raise ValueError("reward config name must be non-empty")
        if not 0.0 <= self.weak_evidence_threshold <= 1.0:
            raise ValueError("weak_evidence_threshold must be in [0, 1]")
        for name in (
            "availability_reward",
            "attack_impact_cost",
            "dwell_time_cost",
            "exposure_duration_cost",
            "false_isolation_cost",
            "unnecessary_high_regret_cost",
            "weak_evidence_high_regret_cost",
            "delayed_high_regret_effect_cost",
            "oscillation_cost",
            "unjustified_safe_mode_cost",
            "operator_burden_cost",
            "action_cost_scale",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    total: float
    components: dict[str, float]


def action_oscillated(history: tuple[str, ...], action: ActionName) -> bool:
    """Detect a short A-B-A-B oscillation pattern."""

    if len(history) < 3:
        return False
    return history[-3] == history[-1] and history[-2] == action.value and history[-3] != action.value


def compute_reward(
    previous_state: DefenceState,
    state: DefenceState,
    action: ActionName | str,
    action_success: bool,
    config: RewardConfig | None = None,
    action_context: dict[str, Any] | None = None,
) -> RewardBreakdown:
    """Compute a bounded, interpretable scalar reward and component costs."""

    cfg = config or RewardConfig()
    action_context = dict(action_context or {})
    action_name = ActionName.from_value(action)
    spec = get_action_spec(action_name)
    components: dict[str, float] = {}

    components["availability"] = cfg.availability_reward if state.service_available else 0.0
    components["attack_impact"] = -cfg.attack_impact_cost * state.attacker_intensity * (
        1.0 if state.attack_active else 0.0
    ) * (1.0 - state.service_health)
    components["dwell_time"] = -cfg.dwell_time_cost if state.attack_active else 0.0
    exposed_under_attack = (
        state.attack_active
        and not state.source_blocked
        and state.current_rate_limit <= 0.0
        and not state.safe_mode_active
    )
    components["exposure"] = -cfg.exposure_duration_cost if exposed_under_attack else 0.0

    false_isolation = action_name == ActionName.BLOCK_SOURCE_TEMP and not previous_state.attack_active
    components["false_isolation"] = -cfg.false_isolation_cost if false_isolation else 0.0

    high_regret_without_evidence = (
        spec.high_regret
        and previous_state.observed_alert_level < 0.55
        and previous_state.service_health > 0.55
    )
    components["unnecessary_high_regret"] = (
        -cfg.unnecessary_high_regret_cost if high_regret_without_evidence else 0.0
    )
    evidence = max(
        float(previous_state.observed_alert_level),
        1.0 - float(previous_state.service_health),
    )
    weak_evidence_high_regret = spec.high_regret and evidence < cfg.weak_evidence_threshold
    components["weak_evidence_high_regret"] = (
        -cfg.weak_evidence_high_regret_cost if weak_evidence_high_regret else 0.0
    )
    delayed_high_regret_effect = spec.high_regret and bool(action_context.get("queued_action_id"))
    components["delayed_high_regret_effect"] = (
        -cfg.delayed_high_regret_effect_cost if delayed_high_regret_effect else 0.0
    )

    components["oscillation"] = (
        -cfg.oscillation_cost if action_oscillated(previous_state.recent_action_history, action_name) else 0.0
    )
    safe_mode_unjustified = (
        action_name == ActionName.SAFE_MODE
        and previous_state.service_health > 0.25
        and previous_state.observed_alert_level < 0.75
    )
    components["safe_mode"] = -cfg.unjustified_safe_mode_cost if safe_mode_unjustified else 0.0
    components["operator_burden"] = -cfg.operator_burden_cost * state.operator_burden
    components["action_cost"] = -spec.operational_cost * cfg.action_cost_scale
    components["action_failure"] = -0.25 if not action_success else 0.0

    total = sum(components.values())
    return RewardBreakdown(total=round(total, 6), components=components)
