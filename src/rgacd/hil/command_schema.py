"""Schema objects for HIL dry-run commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rgacd.envs.actions import ActionName


SUPPORTED_HIL_ACTIONS: tuple[str, ...] = tuple(action.value for action in ActionName)
DEFAULT_ALLOWED_TARGETS: tuple[str, ...] = (
    "lab_service",
    "lab_namespace",
    "synthetic_source",
)


@dataclass(slots=True)
class HILCommand:
    """A dry-run HIL command request.

    The command is an auditable intent record only. It must not contain a raw
    shell command or any executable system instruction.
    """

    command_id: str
    run_id: str
    episode_id: str
    step: int
    action: str
    target: str
    issued_by: str
    dry_run: bool
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.command_id:
            raise ValueError("command_id must be non-empty")
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if not self.episode_id:
            raise ValueError("episode_id must be non-empty")
        if self.step < 0:
            raise ValueError("step must be non-negative")
        if self.action not in SUPPORTED_HIL_ACTIONS:
            raise ValueError(f"Unknown HIL action {self.action!r}")
        if self.dry_run is not True:
            raise ValueError("HILCommand dry_run must be true in this branch")
        if not _is_local_target_name(self.target):
            raise ValueError(f"HIL target must be explicit local/lab target, got {self.target!r}")
        if _contains_raw_command_field(self.metadata):
            raise ValueError("HILCommand metadata must not contain raw command fields")

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "step": self.step,
            "action": self.action,
            "target": self.target,
            "issued_by": self.issued_by,
            "dry_run": self.dry_run,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class HILCommandResult:
    """Result of accepting or rejecting a HIL dry-run command."""

    command_id: str
    accepted: bool
    rejected_reason: str | None
    action: str
    target: str
    dry_run: bool
    received_at: str
    accepted_at: str | None
    would_execute_at: str | None
    completed_at: str | None
    simulated_latency_ms: int
    effect_summary: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "accepted": self.accepted,
            "rejected_reason": self.rejected_reason,
            "action": self.action,
            "target": self.target,
            "dry_run": self.dry_run,
            "received_at": self.received_at,
            "accepted_at": self.accepted_at,
            "would_execute_at": self.would_execute_at,
            "completed_at": self.completed_at,
            "simulated_latency_ms": self.simulated_latency_ms,
            "effect_summary": self.effect_summary,
            "metadata": dict(self.metadata),
        }


RAW_COMMAND_KEYS: set[str] = {
    "cmd",
    "command",
    "command_template",
    "shell",
    "shell_command",
    "subprocess",
    "argv",
}


def _is_local_target_name(target: str) -> bool:
    if target in DEFAULT_ALLOWED_TARGETS:
        return True
    return target.startswith(("lab_", "local_", "synthetic_"))


def _contains_raw_command_field(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in RAW_COMMAND_KEYS:
                return True
            if _contains_raw_command_field(item):
                return True
    elif isinstance(value, list):
        return any(_contains_raw_command_field(item) for item in value)
    return False
