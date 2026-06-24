"""Raspberry Pi actuator boundary with safe dry-run defaults."""

from __future__ import annotations

from dataclasses import dataclass

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState
from rgacd.hardware.actuator_base import ActuatorBase, ActuatorResult


@dataclass(frozen=True, slots=True)
class PiActuatorConfig:
    dry_run: bool = True
    allow_real_commands: bool = False


class PiActuator(ActuatorBase):
    """Placeholder for later local Raspberry Pi firewall/service controls.

    Real commands are intentionally not implemented in the MVP. Future work
    must keep allow lists, dry-run defaults, explicit operator opt-in, and local
    HIL-only scope.
    """

    name = "pi_actuator"

    def __init__(self, config: PiActuatorConfig | None = None) -> None:
        self.config = config or PiActuatorConfig()

    def execute(self, action: ActionName | str, state: DefenceState) -> ActuatorResult:
        action_name = ActionName.from_value(action)
        command = self._dry_run_command(action_name)
        if not self.config.dry_run and not self.config.allow_real_commands:
            return ActuatorResult(
                action=action_name,
                success=False,
                dry_run=True,
                command=command,
                metadata={
                    "reason": "real_hardware_commands_require_explicit_allow_real_commands",
                    "requested_dry_run": False,
                    "real_command_executed": False,
                },
            )
        if not self.config.dry_run and self.config.allow_real_commands:
            return ActuatorResult(
                action=action_name,
                success=False,
                dry_run=True,
                command=command,
                metadata={
                    "reason": "real_pi_commands_are_not_implemented_in_mvp",
                    "requested_dry_run": False,
                    "real_command_executed": False,
                },
            )
        return ActuatorResult(
            action=action_name,
            success=True,
            dry_run=True,
            command=command,
            metadata={"state_timestep": state.timestep},
        )

    @staticmethod
    def _dry_run_command(action: ActionName) -> str:
        commands = {
            ActionName.NO_OP: "noop",
            ActionName.INCREASE_MONITORING: "increase_local_monitoring",
            ActionName.RATE_LIMIT_SOURCE: "dry-run nftables rate-limit local synthetic source",
            ActionName.BLOCK_SOURCE_TEMP: "dry-run nftables temp-block local synthetic source",
            ActionName.RESTART_SERVICE: "dry-run systemctl restart local-victim.service",
            ActionName.SAFE_MODE: "dry-run enter local safe-mode profile",
        }
        return commands[action]
