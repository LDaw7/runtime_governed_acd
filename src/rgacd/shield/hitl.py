"""Synthetic human-in-the-loop escalation models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
from typing import Any

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState
from rgacd.shield.rules import evidence_score


class OperatorMode(str, Enum):
    NO_HUMAN = "no_human"
    APPROVAL_REQUIRED = "approval_required_for_high_regret"
    VETO = "veto_model"
    DELAYED_APPROVAL = "delayed_approval_model"
    CONSERVATIVE = "conservative_operator"
    AGGRESSIVE = "aggressive_operator"
    FATIGUE = "fatigue_burden_model"


@dataclass(slots=True)
class SyntheticHumanConfig:
    enabled: bool = False
    mode: str = OperatorMode.NO_HUMAN.value
    base_delay_steps: int = 1
    conservative_threshold: float = 0.78
    aggressive_threshold: float = 0.55
    fatigue_threshold: float = 4.0
    denial_probability_when_fatigued: float = 0.35

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SyntheticHumanConfig":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown SyntheticHumanConfig keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        OperatorMode(self.mode)
        if self.base_delay_steps < 0:
            raise ValueError("base_delay_steps must be non-negative")
        for name in (
            "conservative_threshold",
            "aggressive_threshold",
            "denial_probability_when_fatigued",
        ):
            value = getattr(self, name)
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.fatigue_threshold < 0.0:
            raise ValueError("fatigue_threshold must be non-negative")


@dataclass(frozen=True, slots=True)
class HumanDecision:
    requested: bool
    approved: bool
    delay_steps: int
    mode: str
    reason: str
    burden_increment: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "approved": self.approved,
            "delay_steps": self.delay_steps,
            "mode": self.mode,
            "reason": self.reason,
            "burden_increment": self.burden_increment,
        }


class SyntheticHumanOperator:
    """Bounded synthetic operator for HiTL experiments."""

    def __init__(self, config: SyntheticHumanConfig | None = None) -> None:
        self.config = config or SyntheticHumanConfig()
        self.config.validate()

    def evaluate(
        self, action: ActionName, state: DefenceState, rng: random.Random
    ) -> HumanDecision:
        if not self.config.enabled or self.config.mode == OperatorMode.NO_HUMAN.value:
            return HumanDecision(
                requested=False,
                approved=True,
                delay_steps=0,
                mode=OperatorMode.NO_HUMAN.value,
                reason="human_escalation_disabled",
                burden_increment=0.0,
            )

        mode = OperatorMode(self.config.mode)
        evidence = evidence_score(state)
        delay = self.config.base_delay_steps
        approved = True
        reason = "approved"

        if mode == OperatorMode.APPROVAL_REQUIRED:
            approved = evidence >= 0.62
            reason = "approval_threshold_met" if approved else "approval_threshold_not_met"
        elif mode == OperatorMode.VETO:
            approved = not (evidence < 0.45 and state.service_health > 0.70)
            reason = "veto_not_used" if approved else "veto_low_evidence_high_availability"
        elif mode == OperatorMode.DELAYED_APPROVAL:
            approved = evidence >= 0.60
            delay += 2
            reason = "delayed_approval" if approved else "delayed_denial"
        elif mode == OperatorMode.CONSERVATIVE:
            approved = evidence >= self.config.conservative_threshold
            reason = "conservative_approved" if approved else "conservative_denied"
        elif mode == OperatorMode.AGGRESSIVE:
            approved = evidence >= self.config.aggressive_threshold
            reason = "aggressive_approved" if approved else "aggressive_denied"
        elif mode == OperatorMode.FATIGUE:
            approved = evidence >= 0.62
            if state.operator_burden >= self.config.fatigue_threshold:
                if rng.random() < self.config.denial_probability_when_fatigued:
                    approved = False
                    reason = "fatigue_denial"
                else:
                    reason = "fatigued_but_approved"
            else:
                reason = "not_fatigued"

        return HumanDecision(
            requested=True,
            approved=approved,
            delay_steps=delay,
            mode=mode.value,
            reason=reason,
            burden_increment=1.0 + 0.1 * delay,
        )

