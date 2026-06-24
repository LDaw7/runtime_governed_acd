"""Structured simulator state and vector representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Any

from rgacd.envs.actions import ActionName


def _ensure_probability(name: str, value: float) -> None:
    if not isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite value in [0, 1], got {value!r}")


def _ensure_non_negative_int(name: str, value: int) -> None:
    if int(value) != value or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True, slots=True)
class DefenceState:
    """Simulator state exposed to autonomous defenders and the runtime shield."""

    timestep: int = 0
    service_health: float = 1.0
    service_available: bool = True
    attack_active: bool = False
    attack_stage: int = 0
    attacker_intensity: float = 0.0
    benign_load: float = 0.5
    observed_alert_level: float = 0.0
    true_alert_level: float = 0.0
    false_alert_flag: bool = False
    missed_alert_flag: bool = False
    monitoring_level: int = 0
    current_rate_limit: float = 0.0
    source_blocked: bool = False
    service_restarting: bool = False
    safe_mode_active: bool = False
    recent_action_history: tuple[str, ...] = field(default_factory=tuple)
    action_budget_remaining: int = 4
    time_since_high_regret_action: int = 999
    witness_votes: tuple[bool, ...] = field(default_factory=tuple)
    operator_burden: float = 0.0
    last_action_success: bool = True
    restart_steps_remaining: int = 0
    block_steps_remaining: int = 0
    rate_limit_steps_remaining: int = 0
    safe_mode_steps_remaining: int = 0

    def __post_init__(self) -> None:
        _ensure_non_negative_int("timestep", self.timestep)
        _ensure_probability("service_health", self.service_health)
        _ensure_probability("attacker_intensity", self.attacker_intensity)
        _ensure_probability("benign_load", self.benign_load)
        _ensure_probability("observed_alert_level", self.observed_alert_level)
        _ensure_probability("true_alert_level", self.true_alert_level)
        _ensure_probability("current_rate_limit", self.current_rate_limit)
        _ensure_non_negative_int("monitoring_level", self.monitoring_level)
        if self.monitoring_level > 3:
            raise ValueError("monitoring_level must be in [0, 3]")
        _ensure_non_negative_int("attack_stage", self.attack_stage)
        if self.attack_stage > 3:
            raise ValueError("attack_stage must be in [0, 3]")
        _ensure_non_negative_int("action_budget_remaining", self.action_budget_remaining)
        _ensure_non_negative_int(
            "time_since_high_regret_action", self.time_since_high_regret_action
        )
        if not isfinite(self.operator_burden) or self.operator_burden < 0.0:
            raise ValueError("operator_burden must be finite and non-negative")
        _ensure_non_negative_int("restart_steps_remaining", self.restart_steps_remaining)
        _ensure_non_negative_int("block_steps_remaining", self.block_steps_remaining)
        _ensure_non_negative_int("rate_limit_steps_remaining", self.rate_limit_steps_remaining)
        _ensure_non_negative_int("safe_mode_steps_remaining", self.safe_mode_steps_remaining)
        if len(self.recent_action_history) > 32:
            raise ValueError("recent_action_history is bounded to 32 entries")
        for action in self.recent_action_history:
            ActionName.from_value(action)

    def with_updates(self, **updates: Any) -> "DefenceState":
        """Return a validated copy with changed fields."""

        return replace(self, **updates)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable state dictionary."""

        data = asdict(self)
        data["recent_action_history"] = list(self.recent_action_history)
        data["witness_votes"] = list(self.witness_votes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DefenceState":
        copied = dict(data)
        copied["recent_action_history"] = tuple(copied.get("recent_action_history", ()))
        copied["witness_votes"] = tuple(bool(v) for v in copied.get("witness_votes", ()))
        return cls(**copied)

    def to_vector(self) -> list[float]:
        """Return a compact fixed-size numeric representation."""

        witness_mean = (
            sum(1.0 for vote in self.witness_votes if vote) / len(self.witness_votes)
            if self.witness_votes
            else 0.0
        )
        last_action_code = 0.0
        if self.recent_action_history:
            last_action = ActionName.from_value(self.recent_action_history[-1])
            last_action_code = list(ActionName).index(last_action) / (len(ActionName) - 1)
        return [
            min(self.timestep, 100) / 100.0,
            self.service_health,
            1.0 if self.service_available else 0.0,
            1.0 if self.attack_active else 0.0,
            self.attack_stage / 3.0,
            self.attacker_intensity,
            self.benign_load,
            self.observed_alert_level,
            self.true_alert_level,
            1.0 if self.false_alert_flag else 0.0,
            1.0 if self.missed_alert_flag else 0.0,
            self.monitoring_level / 3.0,
            self.current_rate_limit,
            1.0 if self.source_blocked else 0.0,
            1.0 if self.service_restarting else 0.0,
            1.0 if self.safe_mode_active else 0.0,
            min(self.action_budget_remaining, 10) / 10.0,
            min(self.time_since_high_regret_action, 20) / 20.0,
            witness_mean,
            min(self.operator_burden, 10.0) / 10.0,
            1.0 if self.last_action_success else 0.0,
            last_action_code,
        ]


def append_action_history(
    state: DefenceState, action: ActionName | str, max_length: int = 8
) -> tuple[str, ...]:
    """Append one action while preserving a small bounded action history."""

    if max_length <= 0 or max_length > 32:
        raise ValueError("max_length must be in [1, 32]")
    action_name = ActionName.from_value(action).value
    return (state.recent_action_history + (action_name,))[-max_length:]

