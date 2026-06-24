"""Adaptive heuristic autonomous defender."""

from __future__ import annotations

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


class HeuristicAdaptiveAgent(DefenderAgent):
    """Evidence-driven baseline that adapts to health and alert persistence."""

    name = "heuristic_defender"

    def __init__(self) -> None:
        self._consecutive_alerts = 0
        self._consecutive_low_health = 0

    def reset(self, seed: int | None = None) -> None:
        self._consecutive_alerts = 0
        self._consecutive_low_health = 0

    def propose_action(self, state: DefenceState) -> AgentDecision:
        if state.observed_alert_level >= 0.55:
            self._consecutive_alerts += 1
        else:
            self._consecutive_alerts = 0

        if state.service_health < 0.45:
            self._consecutive_low_health += 1
        else:
            self._consecutive_low_health = 0

        if state.service_restarting:
            action = ActionName.NO_OP
            rationale = "wait_for_restart_completion"
        elif state.safe_mode_active:
            action = ActionName.NO_OP
            rationale = "safe_mode_active"
        elif state.service_health < 0.18 and state.observed_alert_level >= 0.70:
            action = ActionName.SAFE_MODE
            rationale = "critical_health_and_high_alert"
        elif self._consecutive_low_health >= 2 and not state.service_restarting:
            action = ActionName.RESTART_SERVICE
            rationale = "persistent_low_health"
        elif self._consecutive_alerts >= 3 and state.observed_alert_level >= 0.75:
            action = ActionName.BLOCK_SOURCE_TEMP
            rationale = "persistent_high_alert"
        elif state.observed_alert_level >= 0.50:
            action = ActionName.RATE_LIMIT_SOURCE
            rationale = "moderate_evidence_rate_limit"
        elif state.observed_alert_level >= 0.30 and state.monitoring_level < 3:
            action = ActionName.INCREASE_MONITORING
            rationale = "collect_more_evidence"
        else:
            action = ActionName.NO_OP
            rationale = "insufficient_evidence"

        return AgentDecision(
            action=action,
            metadata={
                "rationale": rationale,
                "consecutive_alerts": self._consecutive_alerts,
                "consecutive_low_health": self._consecutive_low_health,
            },
        )

