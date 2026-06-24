"""Dry-run HIL controller.

This controller records what would happen during HIL actuation. It never
executes system commands.
"""

from __future__ import annotations

from dataclasses import dataclass

from rgacd.envs.actions import ActionName
from rgacd.hil.command_schema import HILCommand, HILCommandResult
from rgacd.hil.timestamping import deterministic_hil_timestamp


@dataclass(slots=True)
class DryRunLatencyConfig:
    command_receive_ms: int = 5
    would_execute_ms: int = 25
    completion_ms: int = 60


class DryRunHILController:
    """Accept HIL commands and return dry-run results without side effects."""

    def __init__(self, latency: DryRunLatencyConfig | None = None) -> None:
        self.latency = latency or DryRunLatencyConfig()

    def handle_command(self, command: HILCommand) -> HILCommandResult:
        received_at = deterministic_hil_timestamp(command.step, self.latency.command_receive_ms)
        accepted_at = deterministic_hil_timestamp(command.step, self.latency.command_receive_ms + 5)
        would_execute_at = deterministic_hil_timestamp(command.step, self.latency.would_execute_ms)
        completed_at = deterministic_hil_timestamp(command.step, self.latency.completion_ms)
        simulated_latency = max(0, self.latency.completion_ms - self.latency.command_receive_ms)

        return HILCommandResult(
            command_id=command.command_id,
            accepted=True,
            rejected_reason=None,
            action=command.action,
            target=command.target,
            dry_run=True,
            received_at=received_at,
            accepted_at=accepted_at,
            would_execute_at=would_execute_at,
            completed_at=completed_at,
            simulated_latency_ms=simulated_latency,
            effect_summary=_effect_summary(command.action),
            metadata={
                "controller": "dry_run",
                "no_real_command_executed": True,
                "input_metadata": dict(command.metadata),
            },
        )


def _effect_summary(action: str) -> str:
    if action == ActionName.NO_OP.value:
        return "No effect would be applied."
    if action == ActionName.INCREASE_MONITORING.value:
        return "Would increase local monitoring level for the lab service."
    if action == ActionName.RATE_LIMIT_SOURCE.value:
        return "Would apply a local lab-only rate limit to the synthetic source."
    if action == ActionName.BLOCK_SOURCE_TEMP.value:
        return "Would apply a temporary local lab-only block to the synthetic source."
    if action == ActionName.RESTART_SERVICE.value:
        return "Would restart the local synthetic lab service."
    if action == ActionName.SAFE_MODE.value:
        return "Would enter local safe mode for the lab service."
    return "Unsupported action would be rejected before controller handling."
