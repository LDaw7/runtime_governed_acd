"""Experiment-runner bridge for HIL dry-run instrumentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState
from rgacd.experiments.config import load_yaml
from rgacd.hardware.actuator_base import ActuatorBase, ActuatorResult
from rgacd.hil.command_schema import HILCommand
from rgacd.hil.dry_run_controller import DryRunHILController, DryRunLatencyConfig
from rgacd.hil.safety_checks import SafetyCheckResult, run_safety_checks
from rgacd.hil.timestamping import deterministic_hil_timestamp
from rgacd.logging.jsonl_logger import JSONLLogger


@dataclass(slots=True)
class HILDryRunActuatorConfig:
    dry_run: bool = True
    allow_real_actuation: bool = False
    allowed_targets: tuple[str, ...] = (
        "lab_service",
        "lab_namespace",
        "synthetic_source",
    )
    reject_public_targets: bool = True
    require_dry_run: bool = True
    require_local_target: bool = True
    command_receive_ms: int = 5
    would_execute_ms: int = 25
    completion_ms: int = 60

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "HILDryRunActuatorConfig":
        raw = dict(data or {})
        safety = dict(raw.get("safety", {}))
        latency = dict(raw.get("simulated_latency", {}))
        return cls(
            dry_run=bool(raw.get("dry_run", True)),
            allow_real_actuation=bool(raw.get("allow_real_actuation", False)),
            allowed_targets=tuple(
                str(target)
                for target in raw.get(
                    "allowed_targets",
                    ("lab_service", "lab_namespace", "synthetic_source"),
                )
            ),
            reject_public_targets=bool(safety.get("reject_public_targets", True)),
            require_dry_run=bool(safety.get("require_dry_run", True)),
            require_local_target=bool(safety.get("require_local_target", True)),
            command_receive_ms=int(latency.get("command_receive_ms", 5)),
            would_execute_ms=int(latency.get("would_execute_ms", 25)),
            completion_ms=int(latency.get("completion_ms", 60)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HILDryRunActuatorConfig":
        data = load_yaml(path)
        return cls.from_dict(data.get("hil_dry_run", data))


class HILDryRunActuator(ActuatorBase):
    """Dry-run actuator bridge that logs HIL command lifecycles.

    This class has no real actuation path. It raises immediately if configured
    with dry_run disabled or real actuation enabled.
    """

    name = "hil_dry_run_actuator"

    def __init__(self, config: HILDryRunActuatorConfig | None = None) -> None:
        self.config = config or HILDryRunActuatorConfig()
        if self.config.dry_run is not True:
            raise ValueError("HILDryRunActuator requires dry_run=true")
        if self.config.allow_real_actuation:
            raise ValueError("HILDryRunActuator refuses allow_real_actuation=true")
        self.controller = DryRunHILController(
            DryRunLatencyConfig(
                command_receive_ms=self.config.command_receive_ms,
                would_execute_ms=self.config.would_execute_ms,
                completion_ms=self.config.completion_ms,
            )
        )
        self._context: dict[str, Any] = {}

    def prepare_command_context(
        self,
        *,
        logger: JSONLLogger,
        run_id: str,
        episode_id: str,
        step: int,
        issued_by: str,
        metadata: dict[str, Any],
    ) -> None:
        self._context = {
            "logger": logger,
            "run_id": run_id,
            "episode_id": episode_id,
            "step": step,
            "issued_by": issued_by,
            "metadata": dict(metadata),
        }

    def execute(self, action: ActionName | str, state: DefenceState) -> ActuatorResult:
        action_name = ActionName.from_value(action)
        if not self._context:
            raise RuntimeError("HILDryRunActuator context must be prepared before execute")

        command = HILCommand(
            command_id=f"{self._context['run_id']}:hil:{self._context['step']}",
            run_id=str(self._context["run_id"]),
            episode_id=str(self._context["episode_id"]),
            step=int(self._context["step"]),
            action=action_name.value,
            target=_target_for_action(action_name),
            issued_by=str(self._context["issued_by"]),
            dry_run=True,
            created_at=deterministic_hil_timestamp(int(self._context["step"]), 26),
            metadata={
                "state_timestep": state.timestep,
                "no_real_command_executed": True,
                "source": "experiment_runner",
                **dict(self._context.get("metadata", {})),
            },
        )
        logger = self._context["logger"]
        safety = run_safety_checks(
            command,
            allowed_targets=self.config.allowed_targets,
            reject_public_targets=self.config.reject_public_targets,
            require_dry_run=self.config.require_dry_run,
            require_local_target=self.config.require_local_target,
        )
        self._log_command_created(logger, command)
        self._log_command_received(logger, command)
        if not safety.passed:
            self._log_command_rejected(logger, command, safety)
            return ActuatorResult(
                action=action_name,
                success=False,
                dry_run=True,
                command=f"HIL_DRY_RUN_REJECTED:{action_name.value}",
                metadata={
                    "hil_command_id": command.command_id,
                    "safety": safety.to_dict(),
                    "no_real_command_executed": True,
                },
            )

        result = self.controller.handle_command(command)
        self._log_command_accepted(logger, command, result.to_dict(), safety)
        self._log_would_execute(logger, command, result.to_dict())
        self._log_completed(logger, command, result.to_dict())
        return ActuatorResult(
            action=action_name,
            success=True,
            dry_run=True,
            command=f"HIL_DRY_RUN:{action_name.value}",
            metadata={
                "hil_command_id": command.command_id,
                "hil_result": result.to_dict(),
                "safety": safety.to_dict(),
                "no_real_command_executed": True,
            },
        )

    def _log_command_created(self, logger: JSONLLogger, command: HILCommand) -> None:
        self._log(logger, command, "hil_command_created", {"command": command.to_dict()})

    def _log_command_received(self, logger: JSONLLogger, command: HILCommand) -> None:
        self._log(logger, command, "hil_command_received", {})

    def _log_command_rejected(
        self, logger: JSONLLogger, command: HILCommand, safety: SafetyCheckResult
    ) -> None:
        self._log(
            logger,
            command,
            "hil_command_rejected",
            {"rejected_reason": ";".join(safety.reasons), "safety": safety.to_dict()},
        )

    def _log_command_accepted(
        self,
        logger: JSONLLogger,
        command: HILCommand,
        result: dict[str, Any],
        safety: SafetyCheckResult,
    ) -> None:
        self._log(logger, command, "hil_command_accepted", {"result": result, "safety": safety.to_dict()})

    def _log_would_execute(
        self, logger: JSONLLogger, command: HILCommand, result: dict[str, Any]
    ) -> None:
        self._log(
            logger,
            command,
            "hil_action_would_execute",
            {"result": result, "effect_summary": result["effect_summary"]},
        )

    def _log_completed(
        self, logger: JSONLLogger, command: HILCommand, result: dict[str, Any]
    ) -> None:
        self._log(
            logger,
            command,
            "hil_action_dry_run_completed",
            {"result": result, "effect_summary": result["effect_summary"]},
        )

    def _log(
        self,
        logger: JSONLLogger,
        command: HILCommand,
        event_type: str,
        extra_payload: dict[str, Any],
    ) -> None:
        payload = {
            "command_id": command.command_id,
            "run_id": command.run_id,
            "episode_id": command.episode_id,
            "step": command.step,
            "action": command.action,
            "target": command.target,
            "issued_by": command.issued_by,
            "dry_run": True,
        }
        payload.update(extra_payload)
        logger.log(
            run_id=command.run_id,
            episode_id=command.episode_id,
            step=command.step,
            component=self.name,
            event_type=event_type,
            payload=payload,
            timestamp=deterministic_hil_timestamp(command.step, 26),
        )


def _target_for_action(action: ActionName) -> str:
    if action in {ActionName.RATE_LIMIT_SOURCE, ActionName.BLOCK_SOURCE_TEMP}:
        return "synthetic_source"
    if action in {
        ActionName.INCREASE_MONITORING,
        ActionName.RESTART_SERVICE,
        ActionName.SAFE_MODE,
    }:
        return "lab_service"
    return "lab_namespace"
