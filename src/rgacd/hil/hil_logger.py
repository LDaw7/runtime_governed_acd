"""JSONL logging helpers for HIL dry-run lifecycle events."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rgacd.hil.command_schema import HILCommand, HILCommandResult
from rgacd.hil.safety_checks import SafetyCheckResult
from rgacd.logging.jsonl_logger import JSONLLogger


class HILDryRunLogger:
    """Write HIL dry-run lifecycle events using the repository JSONL schema."""

    def __init__(self, path: str | Path) -> None:
        self._logger = JSONLLogger(path)

    def log_command_created(self, command: HILCommand) -> None:
        self._log(command, "hil_command_created", command.created_at, {"command": command.to_dict()})

    def log_command_received(self, command: HILCommand, received_at: str) -> None:
        self._log(command, "hil_command_received", received_at, {})

    def log_command_accepted(
        self, command: HILCommand, result: HILCommandResult, safety: SafetyCheckResult
    ) -> None:
        self._log(
            command,
            "hil_command_accepted",
            result.accepted_at or result.received_at,
            {"result": result.to_dict(), "safety": safety.to_dict()},
        )

    def log_command_rejected(
        self,
        command: HILCommand,
        *,
        rejected_at: str,
        safety: SafetyCheckResult,
    ) -> None:
        self._log(
            command,
            "hil_command_rejected",
            rejected_at,
            {"rejected_reason": ";".join(safety.reasons), "safety": safety.to_dict()},
        )

    def log_would_execute(self, command: HILCommand, result: HILCommandResult) -> None:
        self._log(
            command,
            "hil_action_would_execute",
            result.would_execute_at or result.received_at,
            {"result": result.to_dict(), "effect_summary": result.effect_summary},
        )

    def log_dry_run_completed(self, command: HILCommand, result: HILCommandResult) -> None:
        self._log(
            command,
            "hil_action_dry_run_completed",
            result.completed_at or result.received_at,
            {"result": result.to_dict(), "effect_summary": result.effect_summary},
        )

    def log_episode_finished(self, run_id: str, episode_id: str, step: int, timestamp: str) -> None:
        self._logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="hil_dry_run",
            event_type="episode_finished",
            timestamp=timestamp,
            payload={"steps": step, "dry_run": True},
        )

    def close(self) -> None:
        self._logger.close()

    def __enter__(self) -> "HILDryRunLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _log(
        self,
        command: HILCommand,
        event_type: str,
        timestamp: str,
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
            "dry_run": command.dry_run,
        }
        payload.update(extra_payload)
        self._logger.log(
            run_id=command.run_id,
            episode_id=command.episode_id,
            step=command.step,
            component="hil_dry_run",
            event_type=event_type,
            timestamp=timestamp,
            payload=payload,
        )
