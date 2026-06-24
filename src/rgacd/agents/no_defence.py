"""No-defence baseline."""

from __future__ import annotations

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


class NoDefenceAgent(DefenderAgent):
    name = "no_defence"

    def propose_action(self, state: DefenceState) -> AgentDecision:
        return AgentDecision(
            action=ActionName.NO_OP,
            metadata={"rationale": "baseline_no_defensive_intervention"},
        )

