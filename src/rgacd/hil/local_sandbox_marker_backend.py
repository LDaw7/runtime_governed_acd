"""Bounded local sandbox marker-file backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from rgacd.experiments.config import load_yaml
from rgacd.hil.readiness_gate import READY_FOR_SEPARATE_REAL_HIL_REVIEW, run_hil_readiness_gate
from rgacd.logging.schema import deterministic_timestamp


MARKER_ACTIONS: tuple[str, ...] = (
    "MARKER_CREATE",
    "MARKER_DELETE",
    "MARKER_TOUCH",
    "MARKER_VERIFY_ABSENT",
    "MARKER_VERIFY_PRESENT",
)

REASON_MARKER_CREATED = "sandbox_marker_created"
REASON_MARKER_DELETED = "sandbox_marker_deleted"
REASON_MARKER_TOUCHED = "sandbox_marker_touched"
REASON_MARKER_PRESENT = "marker_verified_present"
REASON_MARKER_ABSENT = "marker_verified_absent"
REASON_PATH_ABSOLUTE = "path_rejected_absolute"
REASON_PATH_TRAVERSAL = "path_rejected_traversal"
REASON_PATH_OUTSIDE = "path_rejected_outside_sandbox"
REASON_PATH_SYMLINK = "path_rejected_symlink"
REASON_ACTION_NOT_ALLOWED = "marker_action_not_allowed"
REASON_MAX_ACTIONS_ZERO = "max_marker_actions_zero"
REASON_DRY_RUN_ENABLED = "dry_run_enabled"
REASON_APPROVAL_MISSING = "approval_missing"
REASON_READINESS_NOT_READY = "readiness_not_real_hil_ready"
REASON_BLOCKED = "blocked_by_guard"
REASON_REAL_HIL_DISABLED = "real_hil_disabled"
REASON_EMERGENCY_STOP = "emergency_stop_active"
REASON_DIRECTORY_REJECTED = "path_rejected_directory"
REASON_VERIFY_FAILED = "marker_verify_failed"


@dataclass(frozen=True, slots=True)
class LocalSandboxMarkerConfig:
    real_hil_enabled: bool
    dry_run: bool
    actuator: str
    real_actuator_backend: str
    approval_required: bool
    approval_file: Path
    readiness_gate_required: bool
    readiness_gate_config: Path
    sandbox_root: Path
    log_output_dir: Path
    emergency_stop_file: Path
    allowed_marker_actions: list[str]
    max_marker_actions: int
    max_run_seconds: int
    allow_test_local_sandbox_approval: bool


@dataclass(frozen=True, slots=True)
class LocalSandboxMarkerCommand:
    command_id: str
    marker_action: str
    marker_path: str
    actor: str
    target_scope: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def synthetic(
        cls, marker_action: str, marker_path: str = "marker.txt", *, index: int = 0
    ) -> "LocalSandboxMarkerCommand":
        return cls(
            command_id=f"local-sandbox-marker-{index}-{uuid4().hex[:12]}",
            marker_action=marker_action,
            marker_path=marker_path,
            actor="local_sandbox_marker_cli",
            target_scope="project_owned_local_sandbox",
            metadata={"synthetic": True},
        )


@dataclass(frozen=True, slots=True)
class LocalSandboxMarkerResult:
    command_id: str
    marker_action: str
    marker_path: str
    sandbox_root: str
    allowed: bool
    blocked: bool
    reason_codes: list[str]
    dry_run: bool
    real_hil_enabled: bool
    local_sandbox_action: bool
    real_actuation: bool
    lifecycle_events: list[dict[str, Any]]
    rollback_available: bool
    rollback_status: str
    message: str
    approval_status: str
    readiness_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "marker_action": self.marker_action,
            "marker_path": self.marker_path,
            "sandbox_root": self.sandbox_root,
            "allowed": self.allowed,
            "blocked": self.blocked,
            "reason_codes": list(self.reason_codes),
            "dry_run": self.dry_run,
            "real_hil_enabled": self.real_hil_enabled,
            "local_sandbox_action": self.local_sandbox_action,
            "real_actuation": self.real_actuation,
            "lifecycle_events": list(self.lifecycle_events),
            "rollback_available": self.rollback_available,
            "rollback_status": self.rollback_status,
            "message": self.message,
            "approval_status": self.approval_status,
            "readiness_status": self.readiness_status,
        }


class MarkerPathError(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def load_marker_config(path: str | Path) -> LocalSandboxMarkerConfig:
    config_path = Path(path)
    raw = load_yaml(config_path)
    base = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()

    def resolve(value: str | Path) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    return LocalSandboxMarkerConfig(
        real_hil_enabled=bool(raw.get("real_hil_enabled", False)),
        dry_run=bool(raw.get("dry_run", True)),
        actuator=str(raw.get("actuator", "local_sandbox_marker_guarded")),
        real_actuator_backend=str(raw.get("real_actuator_backend", "local_sandbox_marker")),
        approval_required=bool(raw.get("approval_required", True)),
        approval_file=resolve(str(raw.get("approval_file", "docs/HIL_REAL_ACTUATION_APPROVAL.md"))),
        readiness_gate_required=bool(raw.get("readiness_gate_required", True)),
        readiness_gate_config=resolve(str(raw.get("readiness_gate_config", "configs/hil_readiness_gate.yaml"))),
        sandbox_root=resolve(str(raw.get("sandbox_root", "results/local_sandbox_marker_backend/sandbox/"))),
        log_output_dir=resolve(str(raw.get("log_output_dir", "results/local_sandbox_marker_backend/"))),
        emergency_stop_file=resolve(str(raw.get("emergency_stop_file", "results/local_sandbox_marker_backend/EMERGENCY_STOP"))),
        allowed_marker_actions=[str(action) for action in raw.get("allowed_marker_actions", [])],
        max_marker_actions=int(raw.get("max_marker_actions", 0)),
        max_run_seconds=int(raw.get("max_run_seconds", 0)),
        allow_test_local_sandbox_approval=bool(raw.get("allow_test_local_sandbox_approval", False)),
    )


def resolve_sandbox_path(sandbox_root: str | Path, relative_marker_path: str | Path) -> Path:
    root = Path(sandbox_root).resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)
    rel = Path(relative_marker_path)
    if rel.is_absolute():
        raise MarkerPathError(REASON_PATH_ABSOLUTE, "Marker path must be relative.")
    if any(part == ".." for part in rel.parts):
        raise MarkerPathError(REASON_PATH_TRAVERSAL, "Marker path must not contain traversal.")
    candidate = root.joinpath(rel)
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise MarkerPathError(REASON_PATH_SYMLINK, "Marker path must not include symlinks.")
    for existing in _existing_path_chain(root, candidate):
        if existing.is_symlink():
            raise MarkerPathError(REASON_PATH_SYMLINK, "Marker path must not include symlinks.")
    resolved = candidate.resolve(strict=False)
    if not _is_relative_to(resolved, root):
        raise MarkerPathError(REASON_PATH_OUTSIDE, "Marker path resolved outside sandbox.")
    if candidate.exists() and candidate.is_symlink():
        raise MarkerPathError(REASON_PATH_SYMLINK, "Marker target must not be a symlink.")
    return candidate


def execute_marker_command(
    command: LocalSandboxMarkerCommand,
    config: LocalSandboxMarkerConfig,
    *,
    step: int = 0,
) -> LocalSandboxMarkerResult:
    readiness_status, approval_status = _readiness_and_approval(config)
    reason_codes: list[str] = []
    marker_target: Path | None = None

    if not config.allow_test_local_sandbox_approval:
        if not config.real_hil_enabled:
            reason_codes.append(REASON_REAL_HIL_DISABLED)
        if config.dry_run:
            reason_codes.append(REASON_DRY_RUN_ENABLED)
        if config.approval_required and _approval_missing_or_template(config.approval_file):
            reason_codes.append(REASON_APPROVAL_MISSING)
        if config.readiness_gate_required and readiness_status != READY_FOR_SEPARATE_REAL_HIL_REVIEW:
            reason_codes.append(REASON_READINESS_NOT_READY)
    if command.marker_action not in set(config.allowed_marker_actions):
        reason_codes.append(REASON_ACTION_NOT_ALLOWED)
    if command.marker_action not in MARKER_ACTIONS:
        reason_codes.append(REASON_ACTION_NOT_ALLOWED)
    if config.max_marker_actions <= 0:
        reason_codes.append(REASON_MAX_ACTIONS_ZERO)
    if config.max_run_seconds <= 0:
        reason_codes.append(REASON_BLOCKED)
    if config.emergency_stop_file.exists():
        reason_codes.append(REASON_EMERGENCY_STOP)
    if not command.actor or not command.target_scope:
        reason_codes.append(REASON_BLOCKED)
    try:
        marker_target = resolve_sandbox_path(config.sandbox_root, command.marker_path)
    except MarkerPathError as exc:
        reason_codes.append(exc.reason)

    if reason_codes:
        reason_codes = _dedupe(reason_codes + [REASON_BLOCKED])
        events = _blocked_events(command, config, readiness_status, approval_status, reason_codes, step)
        return _result(
            command=command,
            config=config,
            allowed=False,
            blocked=True,
            reason_codes=reason_codes,
            lifecycle_events=events,
            local_sandbox_action=False,
            rollback_available=False,
            rollback_status="not_available",
            message="Local sandbox marker command blocked.",
            approval_status=approval_status,
            readiness_status=readiness_status,
        )

    assert marker_target is not None
    return _execute_allowed_marker(command, config, marker_target, readiness_status, approval_status, step)


def _execute_allowed_marker(
    command: LocalSandboxMarkerCommand,
    config: LocalSandboxMarkerConfig,
    target: Path,
    readiness_status: str,
    approval_status: str,
    step: int,
) -> LocalSandboxMarkerResult:
    started = _event("local_sandbox_marker_started", command, config, readiness_status, approval_status, [], step, 1, target)
    rollback_available = command.marker_action in {"MARKER_CREATE", "MARKER_DELETE", "MARKER_TOUCH"}
    rollback_status = "available" if rollback_available else "not_required"
    local_action = command.marker_action in {"MARKER_CREATE", "MARKER_DELETE", "MARKER_TOUCH"}
    reason_codes: list[str] = []
    try:
        if command.marker_action == "MARKER_CREATE":
            _reject_directory_target(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f".{target.name}.tmp")
            temp.write_text("local sandbox marker\n", encoding="utf-8")
            temp.replace(target)
            reason_codes.append(REASON_MARKER_CREATED)
        elif command.marker_action == "MARKER_TOUCH":
            _reject_directory_target(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
            reason_codes.append(REASON_MARKER_TOUCHED)
        elif command.marker_action == "MARKER_DELETE":
            if target.exists() and target.is_dir():
                raise MarkerPathError(REASON_DIRECTORY_REJECTED, "Marker delete refuses directories.")
            if target.exists():
                target.unlink()
            reason_codes.append(REASON_MARKER_DELETED)
        elif command.marker_action == "MARKER_VERIFY_PRESENT":
            if not target.exists() or not target.is_file():
                raise MarkerPathError(REASON_VERIFY_FAILED, "Marker was not present.")
            reason_codes.append(REASON_MARKER_PRESENT)
        elif command.marker_action == "MARKER_VERIFY_ABSENT":
            if target.exists():
                raise MarkerPathError(REASON_VERIFY_FAILED, "Marker was not absent.")
            reason_codes.append(REASON_MARKER_ABSENT)
        completed = _event(
            "local_sandbox_marker_completed",
            command,
            config,
            readiness_status,
            approval_status,
            reason_codes,
            step,
            2,
            target,
            local_sandbox_action=local_action,
            rollback_available=rollback_available,
            rollback_status=rollback_status,
        )
        return _result(
            command=command,
            config=config,
            allowed=True,
            blocked=False,
            reason_codes=reason_codes,
            lifecycle_events=[
                _event("local_sandbox_marker_guard_evaluated", command, config, readiness_status, approval_status, [], step, 0, target),
                started,
                completed,
            ],
            local_sandbox_action=local_action,
            rollback_available=rollback_available,
            rollback_status=rollback_status,
            message="Local sandbox marker command completed.",
            approval_status=approval_status,
            readiness_status=readiness_status,
        )
    except MarkerPathError as exc:
        reason_codes = [exc.reason, REASON_BLOCKED]
        failed = _event(
            "local_sandbox_marker_failed",
            command,
            config,
            readiness_status,
            approval_status,
            reason_codes,
            step,
            2,
            target,
            rollback_available=rollback_available,
            rollback_status="not_performed",
        )
        return _result(
            command=command,
            config=config,
            allowed=False,
            blocked=True,
            reason_codes=reason_codes,
            lifecycle_events=[
                _event("local_sandbox_marker_guard_evaluated", command, config, readiness_status, approval_status, [], step, 0, target),
                started,
                failed,
            ],
            local_sandbox_action=False,
            rollback_available=rollback_available,
            rollback_status="not_performed",
            message=str(exc),
            approval_status=approval_status,
            readiness_status=readiness_status,
        )


def _result(
    *,
    command: LocalSandboxMarkerCommand,
    config: LocalSandboxMarkerConfig,
    allowed: bool,
    blocked: bool,
    reason_codes: list[str],
    lifecycle_events: list[dict[str, Any]],
    local_sandbox_action: bool,
    rollback_available: bool,
    rollback_status: str,
    message: str,
    approval_status: str,
    readiness_status: str,
) -> LocalSandboxMarkerResult:
    return LocalSandboxMarkerResult(
        command_id=command.command_id,
        marker_action=command.marker_action,
        marker_path=command.marker_path,
        sandbox_root=str(config.sandbox_root),
        allowed=allowed,
        blocked=blocked,
        reason_codes=list(reason_codes),
        dry_run=config.dry_run,
        real_hil_enabled=config.real_hil_enabled,
        local_sandbox_action=local_sandbox_action,
        real_actuation=False,
        lifecycle_events=lifecycle_events,
        rollback_available=rollback_available,
        rollback_status=rollback_status,
        message=message,
        approval_status=approval_status,
        readiness_status=readiness_status,
    )


def _readiness_and_approval(config: LocalSandboxMarkerConfig) -> tuple[str, str]:
    if not config.readiness_gate_required:
        return "not_required", "not_checked"
    try:
        result = run_hil_readiness_gate(config.readiness_gate_config)
    except Exception as exc:
        return f"readiness_error:{exc.__class__.__name__}", "unknown"
    return result.verdict, result.approval_status


def _approval_missing_or_template(path: Path) -> bool:
    if not path.exists():
        return True
    return path.name == "HIL_REAL_ACTUATION_APPROVAL_TEMPLATE.md"


def _blocked_events(
    command: LocalSandboxMarkerCommand,
    config: LocalSandboxMarkerConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
) -> list[dict[str, Any]]:
    return [
        _event("local_sandbox_marker_guard_evaluated", command, config, readiness_status, approval_status, reason_codes, step, 0),
        _event("local_sandbox_marker_blocked", command, config, readiness_status, approval_status, reason_codes, step, 1),
    ]


def _event(
    event_type: str,
    command: LocalSandboxMarkerCommand,
    config: LocalSandboxMarkerConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
    offset: int,
    target: Path | None = None,
    *,
    local_sandbox_action: bool = False,
    rollback_available: bool = False,
    rollback_status: str = "not_available",
) -> dict[str, Any]:
    return {
        "run_id": "local_sandbox_marker_backend",
        "episode_id": "episode_000",
        "step": step,
        "timestamp": deterministic_timestamp(step, offset_ms=offset),
        "component": "local_sandbox_marker",
        "event_type": event_type,
        "payload": {
            "command_id": command.command_id,
            "marker_action": command.marker_action,
            "marker_path": command.marker_path,
            "resolved_marker_path": str(target) if target is not None else None,
            "sandbox_root": str(config.sandbox_root),
            "dry_run": config.dry_run,
            "real_hil_enabled": config.real_hil_enabled,
            "local_sandbox_action": local_sandbox_action,
            "real_actuation": False,
            "actor": command.actor,
            "target_scope": command.target_scope,
            "shield_dependency": False,
            "pico_dependency": False,
            "approval_status": approval_status,
            "readiness_status": readiness_status,
            "rollback_available": rollback_available,
            "rollback_status": rollback_status,
            "reason_codes": list(reason_codes),
        },
    }


def _reject_directory_target(path: Path) -> None:
    if path.exists() and path.is_dir():
        raise MarkerPathError(REASON_DIRECTORY_REJECTED, "Marker target must not be a directory.")


def _existing_path_chain(root: Path, candidate: Path) -> list[Path]:
    paths: list[Path] = []
    current = candidate
    while True:
        if current.exists():
            paths.append(current)
        if current == root or current.parent == current:
            break
        current = current.parent
    return paths


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output
