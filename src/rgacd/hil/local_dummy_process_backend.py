"""Strictly guarded local dummy-process sandbox backend."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from uuid import uuid4

from rgacd.experiments.config import load_yaml
from rgacd.hil.readiness_gate import READY_FOR_SEPARATE_REAL_HIL_REVIEW, run_hil_readiness_gate
from rgacd.logging.schema import deterministic_timestamp


DUMMY_ACTIONS: tuple[str, ...] = (
    "DUMMY_START",
    "DUMMY_VERIFY_RUNNING",
    "DUMMY_STOP",
    "DUMMY_RESTART",
    "DUMMY_VERIFY_STOPPED",
    "DUMMY_FORCE_CLEANUP",
)

REASON_DUMMY_DISABLED = "dummy_process_disabled"
REASON_DRY_RUN_ENABLED = "dry_run_enabled"
REASON_APPROVAL_MISSING = "approval_missing"
REASON_READINESS_NOT_READY = "readiness_not_real_hil_ready"
REASON_ACTION_NOT_ALLOWED = "dummy_action_not_allowed"
REASON_MAX_PROCESS_ZERO = "max_process_count_zero"
REASON_MAX_RUNTIME_ZERO = "max_runtime_seconds_zero"
REASON_OPERATION_TIMEOUT_ZERO = "operation_timeout_zero"
REASON_EMERGENCY_STOP = "emergency_stop_active"
REASON_PROCESS_STARTED = "process_started"
REASON_PROCESS_RUNNING = "process_running_verified"
REASON_PROCESS_STOPPED = "process_stopped"
REASON_PROCESS_STOPPED_VERIFIED = "process_stopped_verified"
REASON_PROCESS_RESTARTED = "process_restarted"
REASON_PROCESS_CLEANUP = "process_cleanup_completed"
REASON_PROCESS_NOT_RUNNING = "process_not_running"
REASON_PROCESS_START_FAILED = "process_start_failed"
REASON_PROCESS_STOP_FAILED = "process_stop_failed"
REASON_ORPHAN_DETECTED = "orphan_detected"
REASON_STALE_PID_REJECTED = "stale_pid_rejected"
REASON_OWNERSHIP_FAILED = "ownership_verification_failed"
REASON_EXECUTABLE_REJECTED = "executable_rejected"
REASON_SCRIPT_REJECTED = "dummy_script_rejected"
REASON_CWD_REJECTED = "cwd_rejected"
REASON_PATH_ABSOLUTE = "path_rejected_absolute"
REASON_PATH_TRAVERSAL = "path_rejected_traversal"
REASON_PATH_OUTSIDE = "path_rejected_outside_sandbox"
REASON_PATH_SYMLINK = "path_rejected_symlink"
REASON_BLOCKED = "blocked_by_guard"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_DUMMY_SCRIPT = PROJECT_ROOT / "scripts" / "dummy_sandbox_process.py"


@dataclass(frozen=True, slots=True)
class LocalDummyProcessConfig:
    dummy_process_enabled: bool
    real_hil_enabled: bool
    dry_run: bool
    backend: str
    approval_required: bool
    approval_file: Path | None
    readiness_gate_required: bool
    readiness_gate_config: Path | None
    sandbox_root: Path
    log_output_dir: Path
    emergency_stop_file: Path
    allowed_dummy_actions: list[str]
    allowed_executable: str
    dummy_script: Path
    max_process_count: int
    max_runtime_seconds: int
    operation_timeout_seconds: int
    allow_test_local_dummy_approval: bool
    real_actuation: bool


@dataclass(frozen=True, slots=True)
class LocalDummyCommand:
    command_id: str
    dummy_action: str
    actor: str
    target_scope: str
    requested_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def synthetic(cls, dummy_action: str, *, index: int = 0) -> "LocalDummyCommand":
        return cls(
            command_id=f"local-dummy-process-{index}-{uuid4().hex[:12]}",
            dummy_action=dummy_action,
            actor="local_dummy_process_cli",
            target_scope="project_owned_local_dummy_process_sandbox",
            requested_at=deterministic_timestamp(index),
            metadata={"synthetic": True},
        )


@dataclass(frozen=True, slots=True)
class LocalDummyResult:
    command_id: str
    dummy_action: str
    allowed: bool
    blocked: bool
    reason_codes: list[str]
    dry_run: bool
    real_hil_enabled: bool
    local_sandbox_action: bool
    real_actuation: bool
    lifecycle_events: list[dict[str, Any]]
    process_token: str | None
    pid: int | None
    sandbox_root: str
    executable_path: str | None
    cwd: str
    timeout_seconds: int
    cleanup_status: str
    rollback_available: bool
    rollback_status: str
    approval_status: str
    readiness_status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "dummy_action": self.dummy_action,
            "allowed": self.allowed,
            "blocked": self.blocked,
            "reason_codes": list(self.reason_codes),
            "dry_run": self.dry_run,
            "real_hil_enabled": self.real_hil_enabled,
            "local_sandbox_action": self.local_sandbox_action,
            "real_actuation": self.real_actuation,
            "lifecycle_events": list(self.lifecycle_events),
            "process_token": self.process_token,
            "pid": self.pid,
            "sandbox_root": self.sandbox_root,
            "executable_path": self.executable_path,
            "cwd": self.cwd,
            "timeout_seconds": self.timeout_seconds,
            "cleanup_status": self.cleanup_status,
            "rollback_available": self.rollback_available,
            "rollback_status": self.rollback_status,
            "approval_status": self.approval_status,
            "readiness_status": self.readiness_status,
            "message": self.message,
        }


@dataclass(slots=True)
class _ProcessState:
    process: subprocess.Popen
    token: str
    pid: int
    sandbox_root: Path
    executable_path: Path
    dummy_script: Path
    cwd: Path
    pid_metadata_path: Path
    heartbeat_path: Path
    stop_path: Path
    stdout_path: Path
    stderr_path: Path


class DummyPathError(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


_PROCESS_HANDLES: dict[Path, _ProcessState] = {}


def load_dummy_process_config(path: str | Path) -> LocalDummyProcessConfig:
    config_path = Path(path)
    raw = load_yaml(config_path)
    base = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()

    def resolve(value: str | Path | None) -> Path | None:
        if value in (None, "null"):
            return None
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    return LocalDummyProcessConfig(
        dummy_process_enabled=bool(raw.get("dummy_process_enabled", False)),
        real_hil_enabled=bool(raw.get("real_hil_enabled", False)),
        dry_run=bool(raw.get("dry_run", True)),
        backend=str(raw.get("backend", "local_dummy_process_sandbox")),
        approval_required=bool(raw.get("approval_required", True)),
        approval_file=resolve(raw.get("approval_file")),
        readiness_gate_required=bool(raw.get("readiness_gate_required", True)),
        readiness_gate_config=resolve(raw.get("readiness_gate_config", "configs/hil_readiness_gate.yaml")),
        sandbox_root=resolve(raw.get("sandbox_root", "results/local_dummy_process_backend/sandbox/")) or Path("sandbox"),
        log_output_dir=resolve(raw.get("log_output_dir", "results/local_dummy_process_backend/")) or Path("."),
        emergency_stop_file=resolve(raw.get("emergency_stop_file", "results/local_dummy_process_backend/EMERGENCY_STOP")) or Path("EMERGENCY_STOP"),
        allowed_dummy_actions=[str(action) for action in raw.get("allowed_dummy_actions", [])],
        allowed_executable=str(raw.get("allowed_executable", "python")),
        dummy_script=resolve(raw.get("dummy_script", "scripts/dummy_sandbox_process.py")) or EXPECTED_DUMMY_SCRIPT,
        max_process_count=int(raw.get("max_process_count", 0)),
        max_runtime_seconds=int(raw.get("max_runtime_seconds", 0)),
        operation_timeout_seconds=int(raw.get("operation_timeout_seconds", 0)),
        allow_test_local_dummy_approval=bool(raw.get("allow_test_local_dummy_approval", False)),
        real_actuation=bool(raw.get("real_actuation", False)),
    )


def resolve_sandbox_path(sandbox_root: str | Path, relative_path: str | Path) -> Path:
    root = Path(sandbox_root).resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)
    rel = Path(relative_path)
    if rel.is_absolute():
        raise DummyPathError(REASON_PATH_ABSOLUTE, "Dummy process sandbox paths must be relative.")
    if any(part == ".." for part in rel.parts):
        raise DummyPathError(REASON_PATH_TRAVERSAL, "Dummy process sandbox paths must not traverse.")
    candidate = root.joinpath(rel)
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise DummyPathError(REASON_PATH_SYMLINK, "Dummy process sandbox paths must not include symlinks.")
    for existing in _existing_path_chain(root, candidate):
        if existing.is_symlink():
            raise DummyPathError(REASON_PATH_SYMLINK, "Dummy process sandbox paths must not include symlinks.")
    resolved = candidate.resolve(strict=False)
    if not _is_relative_to(resolved, root):
        raise DummyPathError(REASON_PATH_OUTSIDE, "Dummy process sandbox path resolved outside sandbox.")
    return candidate


def execute_dummy_command(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    *,
    step: int = 0,
) -> LocalDummyResult:
    readiness_status, approval_status = _readiness_and_approval(config)
    executable_path, executable_reason = _resolve_executable(config.allowed_executable)
    script_path, script_reason = _resolve_dummy_script(config.dummy_script)
    cwd_reason = _cwd_reason(config.sandbox_root)

    reason_codes = _guard_reasons(
        command=command,
        config=config,
        readiness_status=readiness_status,
        executable_reason=executable_reason,
        script_reason=script_reason,
        cwd_reason=cwd_reason,
    )
    if reason_codes:
        reason_codes = _dedupe(reason_codes + [REASON_BLOCKED])
        events = [
            _event("local_dummy_process_guard_evaluated", command, config, readiness_status, approval_status, reason_codes, step, 0, executable_path),
            _event("local_dummy_process_blocked", command, config, readiness_status, approval_status, reason_codes, step, 1, executable_path),
        ]
        return _result(command, config, False, True, reason_codes, events, None, None, executable_path, "blocked", False, False, "Dummy process command blocked.", approval_status, readiness_status)

    assert executable_path is not None
    assert script_path is not None
    return _execute_allowed(command, config, readiness_status, approval_status, executable_path, script_path, step)


def cleanup_owned_process(config: LocalDummyProcessConfig) -> bool:
    state = _get_state(config.sandbox_root)
    if state is None:
        return True
    _stop_state(state, timeout=max(1, config.operation_timeout_seconds), force=True)
    _PROCESS_HANDLES.pop(config.sandbox_root.resolve(strict=False), None)
    return state.process.poll() is not None


def is_process_running(config: LocalDummyProcessConfig) -> bool:
    state = _get_state(config.sandbox_root)
    return bool(state and state.process.poll() is None)


def _execute_allowed(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    script_path: Path,
    step: int,
) -> LocalDummyResult:
    guard = _event("local_dummy_process_guard_evaluated", command, config, readiness_status, approval_status, [], step, 0, executable_path)
    try:
        if command.dummy_action == "DUMMY_START":
            return _start(command, config, readiness_status, approval_status, executable_path, script_path, step, [guard], restart=False)
        if command.dummy_action == "DUMMY_VERIFY_RUNNING":
            return _verify_running(command, config, readiness_status, approval_status, executable_path, step, [guard])
        if command.dummy_action == "DUMMY_STOP":
            return _stop(command, config, readiness_status, approval_status, executable_path, step, [guard])
        if command.dummy_action == "DUMMY_RESTART":
            return _restart(command, config, readiness_status, approval_status, executable_path, script_path, step, [guard])
        if command.dummy_action == "DUMMY_VERIFY_STOPPED":
            return _verify_stopped(command, config, readiness_status, approval_status, executable_path, step, [guard])
        if command.dummy_action == "DUMMY_FORCE_CLEANUP":
            return _cleanup(command, config, readiness_status, approval_status, executable_path, step, [guard])
    except Exception as exc:
        reasons = [REASON_PROCESS_START_FAILED, REASON_BLOCKED]
        events = [guard, _event("local_dummy_process_guard_violation", command, config, readiness_status, approval_status, reasons, step, 1, executable_path)]
        return _result(command, config, False, True, reasons, events, None, None, executable_path, "failed", False, False, f"Dummy process command failed: {exc}", approval_status, readiness_status)
    reasons = [REASON_ACTION_NOT_ALLOWED, REASON_BLOCKED]
    events = [guard, _event("local_dummy_process_blocked", command, config, readiness_status, approval_status, reasons, step, 1, executable_path)]
    return _result(command, config, False, True, reasons, events, None, None, executable_path, "not_available", False, False, "Dummy process action not allowed.", approval_status, readiness_status)


def _start(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    script_path: Path,
    step: int,
    events: list[dict[str, Any]],
    *,
    restart: bool,
) -> LocalDummyResult:
    existing = _get_state(config.sandbox_root)
    if existing and existing.process.poll() is None:
        reasons = [REASON_ORPHAN_DETECTED, REASON_BLOCKED]
        events.append(_event("local_dummy_process_orphan_detected", command, config, readiness_status, approval_status, reasons, step, 1, executable_path, existing))
        return _result(command, config, False, True, reasons, events, existing.token, existing.pid, executable_path, "orphan_detected", False, False, "Existing owned dummy process is still running.", approval_status, readiness_status)

    token = uuid4().hex
    root = config.sandbox_root.resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)
    heartbeat_path = resolve_sandbox_path(root, "heartbeat.txt")
    stop_path = resolve_sandbox_path(root, "stop.signal")
    pid_metadata_path = resolve_sandbox_path(root, "dummy_process_metadata.json")
    stdout_path = resolve_sandbox_path(root, "dummy_stdout.log")
    stderr_path = resolve_sandbox_path(root, "dummy_stderr.log")
    if stop_path.exists():
        stop_path.unlink()
    events.append(_event("local_dummy_process_start_requested", command, config, readiness_status, approval_status, [], step, 1, executable_path, token=token))
    args = [
        str(executable_path),
        str(script_path),
        "--sandbox-root",
        str(root),
        "--token",
        token,
        "--heartbeat-file",
        str(heartbeat_path),
        "--stop-file",
        str(stop_path),
        "--max-runtime-seconds",
        str(config.max_runtime_seconds),
        "--heartbeat-interval-seconds",
        "0.1",
    ]
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("ab") as stdout_handle, stderr_path.open("ab") as stderr_handle:
        process = subprocess.Popen(args, cwd=str(root), stdout=stdout_handle, stderr=stderr_handle)
    state = _ProcessState(
        process=process,
        token=token,
        pid=process.pid,
        sandbox_root=root,
        executable_path=executable_path,
        dummy_script=script_path,
        cwd=root,
        pid_metadata_path=pid_metadata_path,
        heartbeat_path=heartbeat_path,
        stop_path=stop_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )
    _PROCESS_HANDLES[root] = state
    _write_metadata(state, command)
    reason = REASON_PROCESS_RESTARTED if restart else REASON_PROCESS_STARTED
    events.append(_event("local_dummy_process_started", command, config, readiness_status, approval_status, [reason], step, 2, executable_path, state, local_sandbox_action=True))
    return _result(command, config, True, False, [reason], events, token, process.pid, executable_path, "started", True, True, "Dummy process started inside local sandbox.", approval_status, readiness_status)


def _verify_running(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    step: int,
    events: list[dict[str, Any]],
) -> LocalDummyResult:
    state = _verified_state(config)
    if state and state.process.poll() is None:
        reasons = [REASON_PROCESS_RUNNING]
        events.append(_event("local_dummy_process_verify_running", command, config, readiness_status, approval_status, reasons, step, 1, executable_path, state))
        return _result(command, config, True, False, reasons, events, state.token, state.pid, executable_path, "running", False, False, "Owned dummy process is running.", approval_status, readiness_status)
    reasons = [REASON_PROCESS_NOT_RUNNING, REASON_STALE_PID_REJECTED]
    events.append(_event("local_dummy_process_verify_running", command, config, readiness_status, approval_status, reasons, step, 1, executable_path))
    return _result(command, config, False, True, reasons, events, None, None, executable_path, "not_running", False, False, "Owned dummy process is not running.", approval_status, readiness_status)


def _stop(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    step: int,
    events: list[dict[str, Any]],
) -> LocalDummyResult:
    state = _verified_state(config)
    if state is None or state.process.poll() is not None:
        reasons = [REASON_PROCESS_NOT_RUNNING, REASON_STALE_PID_REJECTED]
        events.append(_event("local_dummy_process_stop_requested", command, config, readiness_status, approval_status, reasons, step, 1, executable_path))
        return _result(command, config, False, True, reasons, events, None, None, executable_path, "not_running", False, False, "No owned running dummy process to stop.", approval_status, readiness_status)
    events.append(_event("local_dummy_process_stop_requested", command, config, readiness_status, approval_status, [], step, 1, executable_path, state))
    ok = _stop_state(state, timeout=config.operation_timeout_seconds, force=False)
    if ok:
        _PROCESS_HANDLES.pop(config.sandbox_root.resolve(strict=False), None)
        _remove_pid_metadata(state)
        reasons = [REASON_PROCESS_STOPPED]
        events.append(_event("local_dummy_process_stopped", command, config, readiness_status, approval_status, reasons, step, 2, executable_path, state, local_sandbox_action=True, cleanup_status="stopped"))
        return _result(command, config, True, False, reasons, events, state.token, state.pid, executable_path, "stopped", True, True, "Owned dummy process stopped.", approval_status, readiness_status)
    reasons = [REASON_PROCESS_STOP_FAILED]
    events.append(_event("local_dummy_process_stop_failed", command, config, readiness_status, approval_status, reasons, step, 2, executable_path, state, cleanup_status="failed"))
    return _result(command, config, False, True, reasons, events, state.token, state.pid, executable_path, "failed", False, False, "Owned dummy process did not stop within timeout.", approval_status, readiness_status)


def _restart(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    script_path: Path,
    step: int,
    events: list[dict[str, Any]],
) -> LocalDummyResult:
    state = _verified_state(config)
    events.append(_event("local_dummy_process_restart_requested", command, config, readiness_status, approval_status, [], step, 1, executable_path, state))
    if state and state.process.poll() is None:
        _stop_state(state, timeout=config.operation_timeout_seconds, force=False)
        _PROCESS_HANDLES.pop(config.sandbox_root.resolve(strict=False), None)
        _remove_pid_metadata(state)
    return _start(command, config, readiness_status, approval_status, executable_path, script_path, step, events, restart=True)


def _verify_stopped(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    step: int,
    events: list[dict[str, Any]],
) -> LocalDummyResult:
    state = _get_state(config.sandbox_root)
    if state and state.process.poll() is None:
        reasons = [REASON_ORPHAN_DETECTED]
        events.append(_event("local_dummy_process_orphan_detected", command, config, readiness_status, approval_status, reasons, step, 1, executable_path, state))
        return _result(command, config, False, True, reasons, events, state.token, state.pid, executable_path, "orphan_detected", False, False, "Owned dummy process is still running.", approval_status, readiness_status)
    _PROCESS_HANDLES.pop(config.sandbox_root.resolve(strict=False), None)
    reasons = [REASON_PROCESS_STOPPED_VERIFIED]
    events.append(_event("local_dummy_process_verify_running", command, config, readiness_status, approval_status, reasons, step, 1, executable_path))
    return _result(command, config, True, False, reasons, events, None, None, executable_path, "stopped", False, False, "No owned dummy process is running.", approval_status, readiness_status)


def _cleanup(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    executable_path: Path,
    step: int,
    events: list[dict[str, Any]],
) -> LocalDummyResult:
    state = _verified_state(config)
    events.append(_event("local_dummy_process_cleanup_started", command, config, readiness_status, approval_status, [], step, 1, executable_path, state))
    if state is None:
        reasons = [REASON_STALE_PID_REJECTED, REASON_OWNERSHIP_FAILED]
        if _pid_metadata_path(config).exists():
            reasons.insert(0, REASON_ORPHAN_DETECTED)
        events.append(_event("local_dummy_process_cleanup_completed", command, config, readiness_status, approval_status, reasons, step, 2, executable_path, cleanup_status="rejected"))
        return _result(command, config, False, True, reasons, events, None, None, executable_path, "rejected", False, False, "Cleanup rejected without owned process handle.", approval_status, readiness_status)
    _stop_state(state, timeout=config.operation_timeout_seconds, force=True)
    _PROCESS_HANDLES.pop(config.sandbox_root.resolve(strict=False), None)
    _remove_pid_metadata(state)
    reasons = [REASON_PROCESS_CLEANUP]
    events.append(_event("local_dummy_process_cleanup_completed", command, config, readiness_status, approval_status, reasons, step, 2, executable_path, state, local_sandbox_action=True, cleanup_status="completed"))
    return _result(command, config, True, False, reasons, events, state.token, state.pid, executable_path, "completed", True, True, "Owned dummy process cleanup completed.", approval_status, readiness_status)


def _guard_reasons(
    *,
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    executable_reason: str | None,
    script_reason: str | None,
    cwd_reason: str | None,
) -> list[str]:
    reasons: list[str] = []
    if not config.allow_test_local_dummy_approval:
        if not config.dummy_process_enabled:
            reasons.append(REASON_DUMMY_DISABLED)
        if config.dry_run:
            reasons.append(REASON_DRY_RUN_ENABLED)
        if config.approval_required and _approval_missing_or_template(config.approval_file):
            reasons.append(REASON_APPROVAL_MISSING)
        if config.readiness_gate_required and readiness_status != READY_FOR_SEPARATE_REAL_HIL_REVIEW:
            reasons.append(REASON_READINESS_NOT_READY)
    if command.dummy_action not in set(config.allowed_dummy_actions) or command.dummy_action not in DUMMY_ACTIONS:
        reasons.append(REASON_ACTION_NOT_ALLOWED)
    if config.max_process_count <= 0:
        reasons.append(REASON_MAX_PROCESS_ZERO)
    if config.max_runtime_seconds <= 0:
        reasons.append(REASON_MAX_RUNTIME_ZERO)
    if config.operation_timeout_seconds <= 0:
        reasons.append(REASON_OPERATION_TIMEOUT_ZERO)
    if config.real_actuation:
        reasons.append(REASON_BLOCKED)
    if config.emergency_stop_file.exists():
        reasons.append(REASON_EMERGENCY_STOP)
    if executable_reason:
        reasons.append(executable_reason)
    if script_reason:
        reasons.append(script_reason)
    if cwd_reason:
        reasons.append(cwd_reason)
    if not command.actor or not command.target_scope:
        reasons.append(REASON_BLOCKED)
    return _dedupe(reasons)


def _readiness_and_approval(config: LocalDummyProcessConfig) -> tuple[str, str]:
    if not config.readiness_gate_required:
        return "not_required", "not_checked"
    if config.readiness_gate_config is None:
        return "readiness_error:missing_config", "unknown"
    try:
        result = run_hil_readiness_gate(config.readiness_gate_config)
    except Exception as exc:
        return f"readiness_error:{exc.__class__.__name__}", "unknown"
    return result.verdict, result.approval_status


def _approval_missing_or_template(path: Path | None) -> bool:
    if path is None:
        return True
    if not path.exists():
        return True
    return path.name == "HIL_REAL_ACTUATION_APPROVAL_TEMPLATE.md"


def _resolve_executable(value: str) -> tuple[Path | None, str | None]:
    current = Path(sys.executable).resolve(strict=False)
    if value in {"python", "current_python", str(current), current.name}:
        return current, None
    candidate = Path(value).resolve(strict=False)
    if candidate == current:
        return current, None
    return None, REASON_EXECUTABLE_REJECTED


def _resolve_dummy_script(value: Path) -> tuple[Path | None, str | None]:
    script = value.resolve(strict=False)
    expected = EXPECTED_DUMMY_SCRIPT.resolve(strict=False)
    if script != expected or not script.is_file():
        return None, REASON_SCRIPT_REJECTED
    return script, None


def _cwd_reason(root: Path) -> str | None:
    resolved = root.resolve(strict=False)
    if any(part == ".." for part in root.parts):
        return REASON_PATH_TRAVERSAL
    if resolved.is_symlink():
        return REASON_PATH_SYMLINK
    return None


def _verified_state(config: LocalDummyProcessConfig) -> _ProcessState | None:
    state = _get_state(config.sandbox_root)
    if state is None:
        return None
    metadata = _read_metadata(state.pid_metadata_path)
    if not metadata:
        return None
    if metadata.get("pid") != state.pid:
        return None
    if metadata.get("process_token") != state.token:
        return None
    if Path(str(metadata.get("cwd", ""))).resolve(strict=False) != state.cwd:
        return None
    if Path(str(metadata.get("executable_path", ""))).resolve(strict=False) != state.executable_path:
        return None
    return state


def _get_state(root: Path) -> _ProcessState | None:
    return _PROCESS_HANDLES.get(root.resolve(strict=False))


def _pid_metadata_path(config: LocalDummyProcessConfig) -> Path:
    return config.sandbox_root.resolve(strict=False) / "dummy_process_metadata.json"


def _write_metadata(state: _ProcessState, command: LocalDummyCommand) -> None:
    metadata = {
        "pid": state.pid,
        "process_token": state.token,
        "command_id": command.command_id,
        "executable_path": str(state.executable_path),
        "dummy_script": str(state.dummy_script),
        "cwd": str(state.cwd),
        "sandbox_root": str(state.sandbox_root),
        "started_at": command.requested_at,
    }
    state.pid_metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def _read_metadata(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _remove_pid_metadata(state: _ProcessState) -> None:
    try:
        state.pid_metadata_path.unlink()
    except FileNotFoundError:
        pass


def _stop_state(state: _ProcessState, *, timeout: int, force: bool) -> bool:
    if state.process.poll() is not None:
        return True
    state.stop_path.write_text(f"stop token={state.token}\n", encoding="utf-8")
    try:
        state.process.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        if not force:
            return False
    if state.process.poll() is None:
        state.process.terminate()
        try:
            state.process.wait(timeout=max(1, timeout))
        except subprocess.TimeoutExpired:
            state.process.kill()
            state.process.wait(timeout=max(1, timeout))
    return state.process.poll() is not None


def _result(
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    allowed: bool,
    blocked: bool,
    reason_codes: list[str],
    lifecycle_events: list[dict[str, Any]],
    process_token: str | None,
    pid: int | None,
    executable_path: Path | None,
    cleanup_status: str,
    rollback_available: bool,
    local_sandbox_action: bool,
    message: str,
    approval_status: str,
    readiness_status: str,
) -> LocalDummyResult:
    return LocalDummyResult(
        command_id=command.command_id,
        dummy_action=command.dummy_action,
        allowed=allowed,
        blocked=blocked,
        reason_codes=list(reason_codes),
        dry_run=config.dry_run,
        real_hil_enabled=config.real_hil_enabled,
        local_sandbox_action=local_sandbox_action,
        real_actuation=False,
        lifecycle_events=lifecycle_events,
        process_token=process_token,
        pid=pid,
        sandbox_root=str(config.sandbox_root),
        executable_path=str(executable_path) if executable_path is not None else None,
        cwd=str(config.sandbox_root),
        timeout_seconds=config.operation_timeout_seconds,
        cleanup_status=cleanup_status,
        rollback_available=rollback_available,
        rollback_status="available" if rollback_available else "not_available",
        approval_status=approval_status,
        readiness_status=readiness_status,
        message=message,
    )


def _event(
    event_type: str,
    command: LocalDummyCommand,
    config: LocalDummyProcessConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
    offset: int,
    executable_path: Path | None,
    state: _ProcessState | None = None,
    *,
    token: str | None = None,
    local_sandbox_action: bool = False,
    cleanup_status: str = "not_available",
) -> dict[str, Any]:
    return {
        "run_id": "local_dummy_process_backend",
        "episode_id": "episode_000",
        "step": step,
        "timestamp": deterministic_timestamp(step, offset_ms=offset),
        "component": "local_dummy_process",
        "event_type": event_type,
        "payload": {
            "command_id": command.command_id,
            "dummy_action": command.dummy_action,
            "dry_run": config.dry_run,
            "real_hil_enabled": config.real_hil_enabled,
            "local_sandbox_action": local_sandbox_action,
            "real_actuation": False,
            "actor": command.actor,
            "target_scope": command.target_scope,
            "sandbox_root": str(config.sandbox_root),
            "process_token": state.token if state is not None else token,
            "pid": state.pid if state is not None else None,
            "executable_path": str(executable_path) if executable_path is not None else None,
            "cwd": str(state.cwd if state is not None else config.sandbox_root),
            "timeout_seconds": config.operation_timeout_seconds,
            "shield_dependency": False,
            "pico_dependency": False,
            "approval_status": approval_status,
            "readiness_status": readiness_status,
            "cleanup_status": cleanup_status,
            "rollback_available": local_sandbox_action,
            "rollback_status": "available" if local_sandbox_action else "not_available",
            "reason_codes": list(reason_codes),
        },
    }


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
