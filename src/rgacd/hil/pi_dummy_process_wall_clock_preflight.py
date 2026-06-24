"""Fail-closed preflight for a future Pi dummy-process timing fixture.

The preflight layer is audit/reporting only. It validates config, approval
state, target identity, and forbidden capability flags before any future
fixture branch could be reviewed. It never launches a process, touches a Pi,
opens network paths, or changes simulator/shield/reward/action-space state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import yaml

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest


BLOCKED_APPROVAL_MISSING = "BLOCKED_APPROVAL_MISSING"
BLOCKED_FIXTURE_DISABLED = "BLOCKED_FIXTURE_DISABLED"
BLOCKED_TARGET_HASH_MISSING = "BLOCKED_TARGET_HASH_MISSING"
BLOCKED_TARGET_HASH_MISMATCH = "BLOCKED_TARGET_HASH_MISMATCH"
BLOCKED_EXECUTION_NOT_ALLOWED = "BLOCKED_EXECUTION_NOT_ALLOWED"
PREFLIGHT_READY_BUT_NOT_APPROVED = "PREFLIGHT_READY_BUT_NOT_APPROVED"
FAILED_INVALID_STATE = "FAILED_INVALID_STATE"

ALLOWED_VERDICTS = {
    BLOCKED_APPROVAL_MISSING,
    BLOCKED_FIXTURE_DISABLED,
    BLOCKED_TARGET_HASH_MISSING,
    BLOCKED_TARGET_HASH_MISMATCH,
    BLOCKED_EXECUTION_NOT_ALLOWED,
    PREFLIGHT_READY_BUT_NOT_APPROVED,
    FAILED_INVALID_STATE,
}

APPROVAL_MISSING = "missing"
APPROVAL_TEMPLATE_ONLY = "template_only"
APPROVAL_INVALID = "invalid"
APPROVAL_VALID_FOR_PREFLIGHT_REVIEW = "valid_for_preflight_review"

TARGET_HASH_NOT_REQUIRED = "not_required"
TARGET_HASH_MISSING = "missing"
TARGET_HASH_MATCH = "match"
TARGET_HASH_MISMATCH = "mismatch"
TARGET_HASH_UNAVAILABLE = "target_unavailable"

REQUIRED_APPROVAL_FIELDS = [
    "approval_id",
    "status",
    "reviewer",
    "operator",
    "date",
    "project_root",
    "target_device",
    "target_scope",
    "approval_path_must_not_be",
    "allowed_fixture_actions",
    "forbidden_actions_acknowledged",
    "no_service_manager_confirmation",
    "no_network_change_confirmation",
    "no_firewall_or_tc_confirmation",
    "no_physical_pin_or_pico_confirmation",
    "no_public_network_confirmation",
    "no_shell_execution_confirmation",
    "no_arbitrary_command_confirmation",
    "no_real_hil_confirmation",
    "no_completed_calibration_claim_confirmation",
    "dummy_process_target_hash",
    "sandbox_root",
    "output_dir",
    "max_run_duration_seconds",
    "operation_timeout_seconds",
    "max_process_count",
    "cleanup_plan",
    "orphan_detection_plan",
    "rollback_plan",
    "dummy_target_no_socket_listener_confirmation",
    "dummy_target_no_child_process_confirmation",
    "dummy_target_no_package_install_confirmation",
    "dummy_target_no_credential_access_confirmation",
    "approval_expiry",
]

REQUIRED_TRUE_APPROVAL_FIELDS = [
    "forbidden_actions_acknowledged",
    "no_service_manager_confirmation",
    "no_network_change_confirmation",
    "no_firewall_or_tc_confirmation",
    "no_physical_pin_or_pico_confirmation",
    "no_public_network_confirmation",
    "no_shell_execution_confirmation",
    "no_arbitrary_command_confirmation",
    "no_real_hil_confirmation",
    "no_completed_calibration_claim_confirmation",
    "dummy_target_no_socket_listener_confirmation",
    "dummy_target_no_child_process_confirmation",
    "dummy_target_no_package_install_confirmation",
    "dummy_target_no_credential_access_confirmation",
]

ALLOWED_FIXTURE_ACTIONS = {
    "START_DUMMY_PROCESS",
    "VERIFY_DUMMY_RUNNING",
    "STOP_DUMMY_PROCESS",
    "VERIFY_DUMMY_STOPPED",
    "CLEANUP_DUMMY_PROCESS",
    "MEASURE_WALL_CLOCK_DURATION",
}


@dataclass(frozen=True, slots=True)
class PreflightConfig:
    fixture_enabled: bool
    dry_run: bool
    approval_required: bool
    approval_file: Path
    approval_template: Path
    target_identity_required: bool
    target_path: Path
    target_sha256: str
    allow_process_execution: bool
    allow_pi_execution: bool
    allow_ssh_scp: bool
    allow_network: bool
    allow_service_manager: bool
    real_actuation: bool
    output_dir: Path


@dataclass(frozen=True, slots=True)
class PreflightCheck:
    name: str
    status: str
    detail: str
    path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "path": self.path,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class FixtureApprovalAudit:
    approval_file_path: str
    approval_template_path: str
    approval_file_exists: bool
    approval_template_exists: bool
    approval_status: str
    approval_id: str | None = None
    valid: bool = False
    template_detected: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_file_path": self.approval_file_path,
            "approval_template_path": self.approval_template_path,
            "approval_file_exists": self.approval_file_exists,
            "approval_template_exists": self.approval_template_exists,
            "approval_status": self.approval_status,
            "approval_id": self.approval_id,
            "valid": self.valid,
            "template_detected": self.template_detected,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class PiDummyProcessWallClockPreflightResult:
    verdict: str
    generated_at: str
    blocked: bool
    executable: bool
    reason_codes: list[str]
    checks: list[PreflightCheck]
    approval: FixtureApprovalAudit
    target_hash_status: str
    target_path: str
    configured_target_sha256: str
    observed_target_sha256: str | None
    real_actuation: bool
    process_execution_attempted: bool = False
    pi_execution_attempted: bool = False
    ssh_scp_attempted: bool = False
    network_attempted: bool = False
    service_manager_attempted: bool = False

    @property
    def invalid(self) -> bool:
        return self.verdict == FAILED_INVALID_STATE

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "generated_at": self.generated_at,
            "blocked": self.blocked,
            "executable": self.executable,
            "reason_codes": list(self.reason_codes),
            "checks": [check.to_dict() for check in self.checks],
            "approval": self.approval.to_dict(),
            "target_hash_status": self.target_hash_status,
            "target_path": self.target_path,
            "configured_target_sha256": self.configured_target_sha256,
            "observed_target_sha256": self.observed_target_sha256,
            "real_actuation": self.real_actuation,
            "process_execution_attempted": self.process_execution_attempted,
            "pi_execution_attempted": self.pi_execution_attempted,
            "ssh_scp_attempted": self.ssh_scp_attempted,
            "network_attempted": self.network_attempted,
            "service_manager_attempted": self.service_manager_attempted,
        }


def load_preflight_config(config_path: str | Path) -> PreflightConfig:
    source = Path(config_path)
    data = load_yaml(source)
    if "pi_dummy_process_wall_clock_preflight" in data:
        data = dict(data["pi_dummy_process_wall_clock_preflight"])
    project_root = _project_root(source)
    return PreflightConfig(
        fixture_enabled=_as_bool(data.get("fixture_enabled")),
        dry_run=_as_bool(data.get("dry_run")),
        approval_required=_as_bool(data.get("approval_required")),
        approval_file=_resolve_path(data.get("approval_file"), project_root),
        approval_template=_resolve_path(data.get("approval_template"), project_root),
        target_identity_required=_as_bool(data.get("target_identity_required")),
        target_path=_resolve_path(data.get("target_path"), project_root),
        target_sha256=str(data.get("target_sha256") or "").strip().lower(),
        allow_process_execution=_as_bool(data.get("allow_process_execution")),
        allow_pi_execution=_as_bool(data.get("allow_pi_execution")),
        allow_ssh_scp=_as_bool(data.get("allow_ssh_scp")),
        allow_network=_as_bool(data.get("allow_network")),
        allow_service_manager=_as_bool(data.get("allow_service_manager")),
        real_actuation=_as_bool(data.get("real_actuation")),
        output_dir=_resolve_path(data.get("output_dir"), project_root),
    )


def run_preflight(config_path: str | Path) -> PiDummyProcessWallClockPreflightResult:
    cfg = load_preflight_config(config_path)
    checks: list[PreflightCheck] = []
    reason_codes: list[str] = []

    approval = audit_fixture_approval(cfg.approval_file, cfg.approval_template)
    observed_hash = _sha256_if_available(cfg.target_path)
    target_hash_status = _target_hash_status(cfg, observed_hash)

    _append_config_checks(cfg, checks, reason_codes)
    _append_approval_checks(cfg, approval, checks, reason_codes)
    _append_target_checks(cfg, observed_hash, target_hash_status, checks, reason_codes)

    verdict = _select_verdict(reason_codes)
    if verdict not in ALLOWED_VERDICTS:
        verdict = FAILED_INVALID_STATE
        reason_codes.append("verdict_not_allowed")
        checks.append(
            PreflightCheck(
                "allowed_verdict_guard",
                "FAIL",
                "Preflight attempted to emit a verdict outside the allowed set.",
            )
        )

    return PiDummyProcessWallClockPreflightResult(
        verdict=verdict,
        generated_at=_now(),
        blocked=verdict != PREFLIGHT_READY_BUT_NOT_APPROVED,
        executable=False,
        reason_codes=_dedupe(reason_codes),
        checks=checks,
        approval=approval,
        target_hash_status=target_hash_status,
        target_path=str(cfg.target_path),
        configured_target_sha256=cfg.target_sha256,
        observed_target_sha256=observed_hash,
        real_actuation=False,
    )


def write_preflight_outputs(
    result: PiDummyProcessWallClockPreflightResult,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    command: list[str] | None = None,
) -> dict[str, Path]:
    target = Path(output_dir)
    logs_dir = target / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    report_path = target / "pi_dummy_process_wall_clock_preflight_report.md"
    json_path = target / "pi_dummy_process_wall_clock_preflight_report.json"
    log_path = logs_dir / "pi_dummy_process_wall_clock_preflight_events.jsonl"

    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(render_preflight_markdown(result), encoding="utf-8")
    log_path.write_text(json.dumps(_event_from_result(result), sort_keys=True) + "\n", encoding="utf-8")

    manifest = create_result_manifest(
        run_name="pi_dummy_process_wall_clock_preflight",
        output_dir=target,
        command=command or [],
        config_path=config_path,
        inputs=[
            config_path or "",
            result.approval.approval_file_path,
            result.approval.approval_template_path,
            result.target_path,
        ],
        generated_files=[report_path, json_path, log_path],
        safety_summary={
            "verdict": result.verdict,
            "blocked": result.blocked,
            "executable": result.executable,
            "real_actuation": result.real_actuation,
            "process_execution_attempted": result.process_execution_attempted,
            "pi_execution_attempted": result.pi_execution_attempted,
            "ssh_scp_attempted": result.ssh_scp_attempted,
            "network_attempted": result.network_attempted,
            "service_manager_attempted": result.service_manager_attempted,
        },
        claim_boundary=(
            "Preflight audit only. This output does not implement or run the Pi "
            "dummy-process wall-clock fixture and does not support real HIL or "
            "completed digital-twin calibration claims."
        ),
        notes=[
            "Expected default state is safely blocked.",
            "Fixture approval template is not approval.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)

    return {
        "report_md": report_path,
        "report_json": json_path,
        "events_jsonl": log_path,
        **manifest_paths,
    }


def render_preflight_markdown(result: PiDummyProcessWallClockPreflightResult) -> str:
    lines = [
        "# Pi Dummy-Process Wall-Clock Preflight Report",
        "",
        "This is a fail-closed preflight audit for a future Pi-local dummy-process wall-clock fixture. It does not implement, approve, or run the fixture.",
        "",
        f"- Verdict: `{result.verdict}`",
        f"- Generated at: `{result.generated_at}`",
        f"- Blocked: `{str(result.blocked).lower()}`",
        f"- Executable: `{str(result.executable).lower()}`",
        f"- Real actuation: `{str(result.real_actuation).lower()}`",
        f"- Target hash status: `{result.target_hash_status}`",
        f"- Target path: `{result.target_path}`",
        f"- Configured target SHA-256: `{result.configured_target_sha256 or 'missing'}`",
        f"- Observed target SHA-256: `{result.observed_target_sha256 or 'unavailable'}`",
        "",
        "## Reason Codes",
        "",
    ]
    lines.extend([f"- `{code}`" for code in result.reason_codes] or ["- None."])
    lines.extend(
        [
            "",
            "## Approval Audit",
            "",
            f"- Approval file: `{result.approval.approval_file_path}`",
            f"- Approval template: `{result.approval.approval_template_path}`",
            f"- Approval file exists: `{str(result.approval.approval_file_exists).lower()}`",
            f"- Approval template exists: `{str(result.approval.approval_template_exists).lower()}`",
            f"- Approval status: `{result.approval.approval_status}`",
            f"- Approval valid: `{str(result.approval.valid).lower()}`",
            "",
            "## Checks",
            "",
        ]
    )
    for check in result.checks:
        path = f" `{check.path}`" if check.path else ""
        lines.append(f"- `{check.status}` {check.name}{path}: {check.detail}")
    lines.extend(
        [
            "",
            "## Safety Boundary",
            "",
            "- No process was started, stopped, verified, or cleaned up by this preflight.",
            "- No Pi command, SSH/SCP command, network action, service-manager action, firewall/tc action, physical-pin/Pico action, quorum action, PPO retraining, MaxRL/Jetson implementation, shield change, reward change, simulator change, or action-space change was added.",
            "- The fixture-specific approval file remains absent in the expected default state.",
            "- This report is not real HIL evidence and does not complete digital-twin calibration.",
            "",
        ]
    )
    return "\n".join(lines)


def audit_fixture_approval(
    approval_file: str | Path,
    approval_template: str | Path,
    *,
    today: date | None = None,
) -> FixtureApprovalAudit:
    approval_path = Path(approval_file)
    template_path = Path(approval_template)
    template_exists = template_path.exists()
    if not approval_path.exists():
        return FixtureApprovalAudit(
            approval_file_path=str(approval_path),
            approval_template_path=str(template_path),
            approval_file_exists=False,
            approval_template_exists=template_exists,
            approval_status=APPROVAL_MISSING,
            valid=False,
            template_detected=template_exists,
        )

    text = approval_path.read_text(encoding="utf-8", errors="replace")
    if _looks_like_template(approval_path, template_path, text):
        return FixtureApprovalAudit(
            approval_file_path=str(approval_path),
            approval_template_path=str(template_path),
            approval_file_exists=True,
            approval_template_exists=template_exists,
            approval_status=APPROVAL_TEMPLATE_ONLY,
            valid=False,
            template_detected=True,
            errors=["fixture approval file appears to be the non-approval template"],
        )

    data, errors = _extract_mapping(text)
    if errors:
        return FixtureApprovalAudit(
            approval_file_path=str(approval_path),
            approval_template_path=str(template_path),
            approval_file_exists=True,
            approval_template_exists=template_exists,
            approval_status=APPROVAL_INVALID,
            valid=False,
            errors=errors,
        )

    assert data is not None
    validation_errors = _validate_fixture_approval(data, today=today)
    approval_id = _optional_str(data.get("approval_id"))
    if validation_errors:
        return FixtureApprovalAudit(
            approval_file_path=str(approval_path),
            approval_template_path=str(template_path),
            approval_file_exists=True,
            approval_template_exists=template_exists,
            approval_status=APPROVAL_INVALID,
            approval_id=approval_id,
            valid=False,
            errors=validation_errors,
        )

    return FixtureApprovalAudit(
        approval_file_path=str(approval_path),
        approval_template_path=str(template_path),
        approval_file_exists=True,
        approval_template_exists=template_exists,
        approval_status=APPROVAL_VALID_FOR_PREFLIGHT_REVIEW,
        approval_id=approval_id,
        valid=True,
        warnings=[
            "fixture approval is only valid for preflight review; this preflight still does not execute a process"
        ],
    )


def _append_config_checks(
    cfg: PreflightConfig,
    checks: list[PreflightCheck],
    reason_codes: list[str],
) -> None:
    if cfg.dry_run is not True:
        reason_codes.append("dry_run_false_invalid")
        checks.append(PreflightCheck("dry_run", "FAIL", "dry_run must remain true."))
    else:
        checks.append(PreflightCheck("dry_run", "PASS", "dry_run is true."))

    if cfg.real_actuation is True:
        reason_codes.append("real_actuation_invalid")
        checks.append(PreflightCheck("real_actuation", "FAIL", "real_actuation must remain false."))
    else:
        checks.append(PreflightCheck("real_actuation", "PASS", "real_actuation is false."))

    if not cfg.fixture_enabled:
        reason_codes.append("fixture_disabled")
        checks.append(PreflightCheck("fixture_enabled", "BLOCKED", "fixture_enabled is false."))
    else:
        checks.append(PreflightCheck("fixture_enabled", "PASS", "fixture_enabled is true."))

    unsafe_flags = {
        "allow_process_execution": cfg.allow_process_execution,
        "allow_pi_execution": cfg.allow_pi_execution,
        "allow_ssh_scp": cfg.allow_ssh_scp,
        "allow_network": cfg.allow_network,
        "allow_service_manager": cfg.allow_service_manager,
    }
    for name, value in unsafe_flags.items():
        if value is True:
            reason_codes.append(f"{name}_true_invalid")
            checks.append(PreflightCheck(name, "FAIL", f"{name} must remain false in preflight."))
        else:
            checks.append(PreflightCheck(name, "PASS", f"{name} is false."))

    if not cfg.allow_process_execution:
        reason_codes.append("execution_not_allowed")
        checks.append(
            PreflightCheck(
                "process_execution_gate",
                "BLOCKED",
                "process execution is disabled; this is expected for preflight.",
            )
        )


def _append_approval_checks(
    cfg: PreflightConfig,
    approval: FixtureApprovalAudit,
    checks: list[PreflightCheck],
    reason_codes: list[str],
) -> None:
    if not cfg.approval_required:
        reason_codes.append("approval_not_required_invalid")
        checks.append(PreflightCheck("approval_required", "FAIL", "approval_required must remain true."))
        return
    checks.append(PreflightCheck("approval_required", "PASS", "approval_required is true."))

    if approval.approval_status == APPROVAL_MISSING:
        reason_codes.append("approval_missing")
        checks.append(
            PreflightCheck(
                "fixture_approval",
                "BLOCKED",
                "fixture-specific approval file is absent.",
                path=approval.approval_file_path,
            )
        )
    elif approval.approval_status == APPROVAL_TEMPLATE_ONLY:
        reason_codes.append("approval_template_not_approval")
        checks.append(
            PreflightCheck(
                "fixture_approval",
                "BLOCKED",
                "fixture approval path resolves to a template or template-like content.",
                path=approval.approval_file_path,
            )
        )
    elif not approval.valid:
        reason_codes.append("approval_invalid")
        checks.append(
            PreflightCheck(
                "fixture_approval",
                "BLOCKED",
                "fixture approval file is present but invalid.",
                path=approval.approval_file_path,
                metadata={"errors": approval.errors},
            )
        )
    else:
        checks.append(
            PreflightCheck(
                "fixture_approval",
                "PASS",
                "fixture approval is structurally valid for preflight review only.",
                path=approval.approval_file_path,
            )
        )

    if cfg.approval_file == cfg.approval_template:
        reason_codes.append("approval_path_is_template")
        checks.append(
            PreflightCheck(
                "approval_path_separation",
                "FAIL",
                "approval_file must not be the approval template path.",
                path=str(cfg.approval_file),
            )
        )
    else:
        checks.append(
            PreflightCheck(
                "approval_path_separation",
                "PASS",
                "fixture approval path is distinct from the template path.",
            )
        )


def _append_target_checks(
    cfg: PreflightConfig,
    observed_hash: str | None,
    target_hash_status: str,
    checks: list[PreflightCheck],
    reason_codes: list[str],
) -> None:
    if not cfg.target_path.exists():
        reason_codes.append("target_missing")
        checks.append(
            PreflightCheck(
                "target_path",
                "BLOCKED",
                "configured target path is missing.",
                path=str(cfg.target_path),
            )
        )
    else:
        checks.append(
            PreflightCheck(
                "target_path",
                "PASS",
                "configured target path exists and was hashed without execution.",
                path=str(cfg.target_path),
            )
        )

    if target_hash_status == TARGET_HASH_NOT_REQUIRED:
        checks.append(PreflightCheck("target_hash", "PASS", "target identity is not required by config."))
    elif target_hash_status == TARGET_HASH_MISSING:
        reason_codes.append("target_hash_missing")
        checks.append(
            PreflightCheck(
                "target_hash",
                "BLOCKED",
                "target identity is required but target_sha256 is empty.",
                path=str(cfg.target_path),
            )
        )
    elif target_hash_status == TARGET_HASH_MISMATCH:
        reason_codes.append("target_hash_mismatch")
        checks.append(
            PreflightCheck(
                "target_hash",
                "BLOCKED",
                "configured target hash does not match observed file hash.",
                path=str(cfg.target_path),
                metadata={
                    "configured": cfg.target_sha256,
                    "observed": observed_hash,
                },
            )
        )
    elif target_hash_status == TARGET_HASH_UNAVAILABLE:
        reason_codes.append("target_hash_unavailable")
        checks.append(
            PreflightCheck(
                "target_hash",
                "BLOCKED",
                "target hash could not be computed because target is unavailable.",
                path=str(cfg.target_path),
            )
        )
    else:
        checks.append(
            PreflightCheck(
                "target_hash",
                "PASS",
                "configured target hash matches observed file hash.",
                path=str(cfg.target_path),
            )
        )


def _select_verdict(reason_codes: list[str]) -> str:
    invalid_suffixes = ("_invalid", "_true_invalid")
    if any(code.endswith(invalid_suffixes) for code in reason_codes):
        return FAILED_INVALID_STATE
    if "approval_path_is_template" in reason_codes:
        return FAILED_INVALID_STATE
    if "fixture_disabled" in reason_codes:
        return BLOCKED_FIXTURE_DISABLED
    if any(code in reason_codes for code in ("approval_missing", "approval_template_not_approval", "approval_invalid")):
        return BLOCKED_APPROVAL_MISSING
    if "target_hash_missing" in reason_codes:
        return BLOCKED_TARGET_HASH_MISSING
    if any(code in reason_codes for code in ("target_hash_mismatch", "target_hash_unavailable", "target_missing")):
        return BLOCKED_TARGET_HASH_MISMATCH
    if "execution_not_allowed" in reason_codes:
        return BLOCKED_EXECUTION_NOT_ALLOWED
    return PREFLIGHT_READY_BUT_NOT_APPROVED


def _target_hash_status(cfg: PreflightConfig, observed_hash: str | None) -> str:
    if not cfg.target_identity_required:
        return TARGET_HASH_NOT_REQUIRED
    if not cfg.target_sha256:
        return TARGET_HASH_MISSING
    if observed_hash is None:
        return TARGET_HASH_UNAVAILABLE
    if observed_hash.lower() != cfg.target_sha256.lower():
        return TARGET_HASH_MISMATCH
    return TARGET_HASH_MATCH


def _sha256_if_available(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_template(path: Path, template_path: Path, text: str) -> bool:
    if path.resolve() == template_path.resolve():
        return True
    lowered = text.lower()
    markers = [
        "pi dummy-process wall-clock approval template",
        "status: **not approved**",
        "this template is not approval",
        "status: not_approved",
    ]
    return sum(1 for marker in markers if marker in lowered) >= 2


def _extract_mapping(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    blocks = re.findall(r"```(?:yaml|yml)\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    parse_errors: list[str] = []
    for block in blocks:
        try:
            loaded = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            parse_errors.append(f"YAML block is malformed: {exc}")
            continue
        if isinstance(loaded, dict) and any(field in loaded for field in REQUIRED_APPROVAL_FIELDS):
            return {str(key).strip(): value for key, value in loaded.items()}, []
    if parse_errors:
        return None, parse_errors
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return None, [f"approval content is malformed YAML: {exc}"]
    if isinstance(loaded, dict) and any(field in loaded for field in REQUIRED_APPROVAL_FIELDS):
        return {str(key).strip(): value for key, value in loaded.items()}, []
    return None, ["no fixture approval field mapping found"]


def _validate_fixture_approval(data: dict[str, Any], *, today: date | None) -> list[str]:
    errors: list[str] = []
    missing = [field for field in REQUIRED_APPROVAL_FIELDS if _is_missing(data.get(field))]
    if missing:
        errors.append("missing required fields: " + ", ".join(missing))
        return errors

    if str(data.get("status", "")).strip().lower() != "approved":
        errors.append("status must be approved for preflight review")
    if str(data.get("approval_path_must_not_be", "")).strip() == "docs/HIL_REAL_ACTUATION_APPROVAL.md":
        pass
    else:
        errors.append("approval_path_must_not_be must name the real-HIL approval path")
    if str(data.get("target_scope", "")).strip() != "pi_local_project_owned_dummy_process_only":
        errors.append("target_scope must be pi_local_project_owned_dummy_process_only")

    allowed_actions = _parse_string_list(data.get("allowed_fixture_actions"))
    if not allowed_actions:
        errors.append("allowed_fixture_actions must be a non-empty list")
    elif not set(allowed_actions).issubset(ALLOWED_FIXTURE_ACTIONS):
        errors.append("allowed_fixture_actions contains unsupported fixture actions")

    for field_name in REQUIRED_TRUE_APPROVAL_FIELDS:
        if _parse_bool(data.get(field_name)) is not True:
            errors.append(f"{field_name} must be true")

    for field_name in ("date", "approval_expiry"):
        if _parse_date(data.get(field_name)) is None:
            errors.append(f"{field_name} must be an ISO date")
    expiry = _parse_date(data.get("approval_expiry"))
    current = today or date.today()
    if expiry is not None and expiry < current:
        errors.append(f"approval expired on {expiry.isoformat()}")

    for field_name in ("max_run_duration_seconds", "operation_timeout_seconds", "max_process_count"):
        parsed = _parse_positive_int(data.get(field_name))
        if parsed is None:
            errors.append(f"{field_name} must be a positive integer")
    max_run = _parse_positive_int(data.get("max_run_duration_seconds"))
    if max_run is not None and max_run > 3600:
        errors.append("max_run_duration_seconds must be <= 3600")
    max_process_count = _parse_positive_int(data.get("max_process_count"))
    if max_process_count is not None and max_process_count != 1:
        errors.append("max_process_count must be exactly 1")

    target_hash = str(data.get("dummy_process_target_hash") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", target_hash):
        errors.append("dummy_process_target_hash must be a SHA-256 hex digest")

    return errors


def _event_from_result(result: PiDummyProcessWallClockPreflightResult) -> dict[str, Any]:
    return {
        "event_type": "pi_dummy_process_wall_clock_preflight_checked",
        "timestamp": result.generated_at,
        "verdict": result.verdict,
        "blocked": result.blocked,
        "executable": result.executable,
        "reason_codes": list(result.reason_codes),
        "real_actuation": False,
        "process_execution_attempted": False,
        "pi_execution_attempted": False,
        "ssh_scp_attempted": False,
        "network_attempted": False,
        "service_manager_attempted": False,
        "target_hash_status": result.target_hash_status,
        "approval_status": result.approval.approval_status,
    }


def _project_root(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return Path.cwd().resolve()


def _resolve_path(value: Any, project_root: Path) -> Path:
    path = Path(str(value or ""))
    return path if path.is_absolute() else project_root / path


def _as_bool(value: Any) -> bool:
    return value is True


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.strptime(value.strip(), "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def _parse_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, list) and not value:
        return True
    return False


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
