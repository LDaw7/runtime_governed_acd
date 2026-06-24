"""Hardware abstraction boundary for defensive action actuation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


@dataclass(frozen=True, slots=True)
class ActuatorResult:
    action: ActionName
    success: bool
    dry_run: bool
    command: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "success": self.success,
            "dry_run": self.dry_run,
            "command": self.command,
            "metadata": self.metadata,
        }


class ActuatorBase(ABC):
    """Interface for simulated, Raspberry Pi, and later HIL actuators."""

    name = "actuator_base"

    @abstractmethod
    def execute(self, action: ActionName | str, state: DefenceState) -> ActuatorResult:
        """Issue an action command without mutating simulator state."""

