"""Simulated actuator used by the desktop MVP."""

from __future__ import annotations

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState
from rgacd.hardware.actuator_base import ActuatorBase, ActuatorResult


class SimulatedActuator(ActuatorBase):
    name = "simulated_actuator"

    def execute(self, action: ActionName | str, state: DefenceState) -> ActuatorResult:
        action_name = ActionName.from_value(action)
        return ActuatorResult(
            action=action_name,
            success=True,
            dry_run=True,
            command=f"SIMULATED:{action_name.value}",
            metadata={
                "state_timestep": state.timestep,
                "note": "simulator_applies_action_semantics_after_command_logging",
            },
        )

