"""Static rule baseline for deterministic comparison."""

from __future__ import annotations

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


class StaticRuleAgent(DefenderAgent):
    """A simple threshold policy with no adaptation."""

    name = "static_rules"

    def propose_action(self, state: DefenceState) -> AgentDecision:
        if state.service_restarting:
            action = ActionName.NO_OP
            rationale = "service_already_restarting"
        elif state.service_health < 0.30:
            action = ActionName.RESTART_SERVICE
            rationale = "low_service_health"
        elif state.observed_alert_level >= 0.82:
            action = ActionName.BLOCK_SOURCE_TEMP
            rationale = "high_alert_static_threshold"
        elif state.observed_alert_level >= 0.55:
            action = ActionName.RATE_LIMIT_SOURCE
            rationale = "moderate_alert_static_threshold"
        elif state.observed_alert_level >= 0.35 and state.monitoring_level < 2:
            action = ActionName.INCREASE_MONITORING
            rationale = "low_alert_increase_monitoring"
        else:
            action = ActionName.NO_OP
            rationale = "below_static_thresholds"
        return AgentDecision(action=action, metadata={"rationale": rationale})

