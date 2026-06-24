"""Guard layer for future real-HIL command lifecycle checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from rgacd.envs.actions import ActionName
from rgacd.experiments.config import load_yaml
from rgacd.hil.readiness_gate import READY_FOR_SEPARATE_REAL_HIL_REVIEW, run_hil_readiness_gate
from rgacd.logging.schema import deterministic_timestamp


REASON_REAL_HIL_DISABLED = "real_hil_disabled"
REASON_DRY_RUN_ENABLED = "dry_run_enabled"
REASON_APPROVAL_MISSING = "approval_missing"
REASON_READINESS_NOT_READY = "readiness_not_real_hil_ready"
REASON_ACTION_NOT_ALLOWED = "action_not_allowed"
REASON_EMERGENCY_STOP_ACTIVE = "emergency_stop_active"
REASON_MAX_REAL_ACTIONS_ZERO = "max_real_actions_zero"
REASON_MAX_RUN_SECONDS_ZERO = "max_run_seconds_zero"
REASON_NOOP_LIFECYCLE_ONLY = "noop_lifecycle_only"
REASON_BLOCKED_BY_GUARD = "blocked_by_guard"


@dataclass(frozen=True, slots=True)
class RealHilGuardConfig:
    real_hil_enabled: bool
    dry_run: bool
    actuator: str
    real_actuator_backend: str
    approval_file: Path
    approval_required: bool
    readiness_gate_required: bool
    readiness_gate_config: Path
    allowed_real_actions: list[str]
    allow_noop_lifecycle_only: bool
    emergency_stop_file: Path
    max_real_actions: int
    max_run_seconds: int
    sandbox_root: Path
    log_output_dir: Path


@dataclass(frozen=True, slots=True)
class RealHilCommand:
    command_id: str
    action: str
    proposed_action: str | None
    final_action: str | None
    actor: str
    target_scope: str
    dry_run: bool
    requested_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def synthetic(cls, action: str, *, index: int = 0) -> "RealHilCommand":
        return cls(
            command_id=f"real-hil-guard-{index}-{uuid4().hex[:12]}",
            action=action,
            proposed_action=action,
            final_action=action,
            actor="guarded_noop_cli",
            target_scope="local_guarded_noop",
            dry_run=True,
            requested_at=deterministic_timestamp(index),
            metadata={"synthetic": True},
        )


@dataclass(frozen=True, slots=True)
class RealHilGuardResult:
    command_id: str
    action: str
    allowed: bool
    blocked: bool
    reason_codes: list[str]
    dry_run: bool
    real_hil_enabled: bool
    real_actuation: bool
    lifecycle_events: list[dict[str, Any]]
    approval_status: str
    readiness_status: str
    emergency_stop_active: bool
    rollback_available: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "action": self.action,
            "allowed": self.allowed,
            "blocked": self.blocked,
            "reason_codes": list(self.reason_codes),
            "dry_run": self.dry_run,
            "real_hil_enabled": self.real_hil_enabled,
            "real_actuation": self.real_actuation,
            "lifecycle_events": list(self.lifecycle_events),
            "approval_status": self.approval_status,
            "readiness_status": self.readiness_status,
            "emergency_stop_active": self.emergency_stop_active,
            "rollback_available": self.rollback_available,
            "message": self.message,
        }


def load_guard_config(path: str | Path) -> RealHilGuardConfig:
    config_path = Path(path)
    raw = load_yaml(config_path)
    base = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()

    def resolve(value: str | Path) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    return RealHilGuardConfig(
        real_hil_enabled=bool(raw.get("real_hil_enabled", False)),
        dry_run=bool(raw.get("dry_run", True)),
        actuator=str(raw.get("actuator", "hil_dry_run")),
        real_actuator_backend=str(raw.get("real_actuator_backend", "guarded_noop")),
        approval_file=resolve(str(raw.get("approval_file", "docs/HIL_REAL_ACTUATION_APPROVAL.md"))),
        approval_required=bool(raw.get("approval_required", True)),
        readiness_gate_required=bool(raw.get("readiness_gate_required", True)),
        readiness_gate_config=resolve(str(raw.get("readiness_gate_config", "configs/hil_readiness_gate.yaml"))),
        allowed_real_actions=[str(action) for action in raw.get("allowed_real_actions", [])],
        allow_noop_lifecycle_only=bool(raw.get("allow_noop_lifecycle_only", True)),
        emergency_stop_file=resolve(str(raw.get("emergency_stop_file", "results/hil_readiness_gate/EMERGENCY_STOP"))),
        max_real_actions=int(raw.get("max_real_actions", 0)),
        max_run_seconds=int(raw.get("max_run_seconds", 0)),
        sandbox_root=resolve(str(raw.get("sandbox_root", "results/real_hil_guarded_noop/"))),
        log_output_dir=resolve(str(raw.get("log_output_dir", "results/real_hil_guarded_noop/"))),
    )


def evaluate_real_hil_guard(
    command: RealHilCommand, config: RealHilGuardConfig, *, step: int = 0
) -> RealHilGuardResult:
    readiness_status, approval_status = _readiness_and_approval(config)
    emergency_stop_active = config.emergency_stop_file.exists()
    reason_codes: list[str] = []

    if not config.real_hil_enabled:
        reason_codes.append(REASON_REAL_HIL_DISABLED)
    if config.dry_run or command.dry_run:
        reason_codes.append(REASON_DRY_RUN_ENABLED)
    if config.approval_required and _approval_missing_or_template(config.approval_file):
        reason_codes.append(REASON_APPROVAL_MISSING)
    if config.readiness_gate_required and readiness_status != READY_FOR_SEPARATE_REAL_HIL_REVIEW:
        reason_codes.append(REASON_READINESS_NOT_READY)
    if command.action not in set(config.allowed_real_actions):
        reason_codes.append(REASON_ACTION_NOT_ALLOWED)
    if emergency_stop_active:
        reason_codes.append(REASON_EMERGENCY_STOP_ACTIVE)
    if config.max_real_actions <= 0:
        reason_codes.append(REASON_MAX_REAL_ACTIONS_ZERO)
    if config.max_run_seconds <= 0:
        reason_codes.append(REASON_MAX_RUN_SECONDS_ZERO)
    if not command.actor or not command.target_scope:
        reason_codes.append(REASON_BLOCKED_BY_GUARD)

    lifecycle_only = (
        command.action == ActionName.NO_OP.value
        and config.allow_noop_lifecycle_only
        and command.actor
        and command.target_scope
    )
    if lifecycle_only:
        reason_codes.append(REASON_NOOP_LIFECYCLE_ONLY)

    reason_codes = _dedupe(reason_codes)
    blocked = True
    events = (
        _noop_lifecycle_events(command, config, readiness_status, approval_status, reason_codes, step)
        if lifecycle_only
        else _blocked_events(command, config, readiness_status, approval_status, reason_codes, step)
    )
    return RealHilGuardResult(
        command_id=command.command_id,
        action=command.action,
        allowed=False,
        blocked=blocked,
        reason_codes=reason_codes + ([] if REASON_BLOCKED_BY_GUARD in reason_codes else [REASON_BLOCKED_BY_GUARD]),
        dry_run=True,
        real_hil_enabled=config.real_hil_enabled,
        real_actuation=False,
        lifecycle_events=events,
        approval_status=approval_status,
        readiness_status=readiness_status,
        emergency_stop_active=emergency_stop_active,
        rollback_available=False,
        message=(
            "NO_OP lifecycle recorded without actuation."
            if lifecycle_only
            else "Real-HIL command blocked by guard."
        ),
    )


def _readiness_and_approval(config: RealHilGuardConfig) -> tuple[str, str]:
    if not config.readiness_gate_required:
        return "not_required", "not_checked"
    try:
        result = run_hil_readiness_gate(config.readiness_gate_config)
    except Exception as exc:  # defensive: failure to audit must block
        return f"readiness_error:{exc.__class__.__name__}", "unknown"
    return result.verdict, result.approval_status


def _approval_missing_or_template(path: Path) -> bool:
    if not path.exists():
        return True
    return path.name == "HIL_REAL_ACTUATION_APPROVAL_TEMPLATE.md"


def _blocked_events(
    command: RealHilCommand,
    config: RealHilGuardConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
) -> list[dict[str, Any]]:
    return [
        _event("real_hil_guard_evaluated", command, config, readiness_status, approval_status, reason_codes, step, 0),
        _event("real_hil_guard_blocked", command, config, readiness_status, approval_status, reason_codes, step, 1),
    ]


def _noop_lifecycle_events(
    command: RealHilCommand,
    config: RealHilGuardConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
) -> list[dict[str, Any]]:
    return [
        _event("real_hil_guard_evaluated", command, config, readiness_status, approval_status, reason_codes, step, 0),
        _event("action_authorised_noop_lifecycle_only", command, config, readiness_status, approval_status, reason_codes, step, 1),
        _event("action_started_noop_lifecycle_only", command, config, readiness_status, approval_status, reason_codes, step, 2),
        _event("action_completed_noop_lifecycle_only", command, config, readiness_status, approval_status, reason_codes, step, 3),
    ]


def _event(
    event_type: str,
    command: RealHilCommand,
    config: RealHilGuardConfig,
    readiness_status: str,
    approval_status: str,
    reason_codes: list[str],
    step: int,
    offset: int,
) -> dict[str, Any]:
    return {
        "run_id": "real_hil_guarded_noop",
        "episode_id": "episode_000",
        "step": step,
        "timestamp": deterministic_timestamp(step, offset_ms=offset),
        "component": "real_hil_guard",
        "event_type": event_type,
        "payload": {
            "command_id": command.command_id,
            "action": command.action,
            "proposed_action": command.proposed_action,
            "final_action": command.final_action,
            "dry_run": True,
            "real_hil_enabled": config.real_hil_enabled,
            "real_actuation": False,
            "actor": command.actor,
            "target_scope": command.target_scope,
            "shield_dependency": False,
            "pico_dependency": False,
            "approval_status": approval_status,
            "readiness_status": readiness_status,
            "rollback_available": False,
            "reason_codes": list(reason_codes),
        },
    }


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output
