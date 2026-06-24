"""Risky autonomous stub used before real RL training is added."""

from __future__ import annotations

import random

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


class RiskyAutonomousStubAgent(DefenderAgent):
    """Mimics an over-confident RL policy for shield evaluation.

    This stub deliberately uses high-regret actions too eagerly. It does not
    implement or claim to implement a new RL algorithm.
    """

    name = "risky_autonomous_stub"

    def __init__(self, exploration_rate: float = 0.08) -> None:
        if exploration_rate < 0.0 or exploration_rate > 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")
        self.exploration_rate = exploration_rate
        self._rng = random.Random(0)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng.seed(seed + 31_337)

    def propose_action(self, state: DefenceState) -> AgentDecision:
        if self._rng.random() < self.exploration_rate:
            action = self._rng.choice(
                [
                    ActionName.BLOCK_SOURCE_TEMP,
                    ActionName.RESTART_SERVICE,
                    ActionName.SAFE_MODE,
                ]
            )
            rationale = "risky_exploration"
        elif state.service_health < 0.35:
            action = ActionName.RESTART_SERVICE
            rationale = "low_health_recovery_bias"
        elif state.observed_alert_level >= 0.60:
            action = ActionName.BLOCK_SOURCE_TEMP
            rationale = "aggressive_containment_bias"
        elif state.observed_alert_level >= 0.35:
            action = ActionName.RATE_LIMIT_SOURCE
            rationale = "moderate_alert"
        elif state.monitoring_level < 1:
            action = ActionName.INCREASE_MONITORING
            rationale = "initial_monitoring"
        else:
            action = ActionName.NO_OP
            rationale = "idle"

        fake_probability = {
            ActionName.NO_OP: 0.55,
            ActionName.INCREASE_MONITORING: 0.62,
            ActionName.RATE_LIMIT_SOURCE: 0.68,
            ActionName.BLOCK_SOURCE_TEMP: 0.74,
            ActionName.RESTART_SERVICE: 0.71,
            ActionName.SAFE_MODE: 0.66,
        }[action]
        return AgentDecision(
            action=action,
            metadata={
                "rationale": rationale,
                "policy_probability_uncalibrated": fake_probability,
                "warning": "policy_probability_is_not_treated_as_calibrated_confidence",
            },
        )

