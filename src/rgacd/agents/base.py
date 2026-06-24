"""Agent interfaces for autonomous defender policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


@dataclass(frozen=True, slots=True)
class AgentDecision:
    """Action proposal emitted by an autonomous defender."""

    action: ActionName
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action.value, "metadata": self.metadata}


class DefenderAgent(ABC):
    """Base class for all autonomous defender policies."""

    name: str = "base"

    def reset(self, seed: int | None = None) -> None:
        """Reset any episode-local policy state."""

    @abstractmethod
    def propose_action(self, state: DefenceState) -> AgentDecision:
        """Propose one defensive action for the current observed state."""


class ShieldedAgent(DefenderAgent):
    """Wrapper that evaluates another agent through a runtime shield.

    Most experiments use the shield in the runner so every decision is logged
    uniformly. This wrapper exists for code that wants a policy-like object.
    """

    name = "shielded_agent"

    def __init__(self, agent: DefenderAgent, shield: Any) -> None:
        self.agent = agent
        self.shield = shield
        self.name = f"shielded_{agent.name}"

    def reset(self, seed: int | None = None) -> None:
        self.agent.reset(seed=seed)
        self.shield.reset()

    def propose_action(self, state: DefenceState) -> AgentDecision:
        proposed = self.agent.propose_action(state)
        decision = self.shield.evaluate(proposed.action, state, proposed.metadata)
        return AgentDecision(
            action=decision.final_action,
            metadata={
                "wrapped_agent": self.agent.name,
                "proposed_action": proposed.action.value,
                "shield_decision": decision.to_dict(),
            },
        )

