"""Runtime checks for Raspberry Pi local HIL dry-run runs.

These checks inspect configuration and platform metadata only. They do not
touch hardware APIs, interfaces, services, GPIO, serial devices, or network
state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import platform
import socket
import sys
from typing import Any

from rgacd.hil.command_schema import DEFAULT_ALLOWED_TARGETS, RAW_COMMAND_KEYS


@dataclass(slots=True)
class PiRuntimeCheckResult:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "warnings": list(self.warnings),
            "failures": list(self.failures),
            "metadata": dict(self.metadata),
        }


def hil_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Return the HIL settings section from a config mapping."""

    if "hil_dry_run" in config and isinstance(config["hil_dry_run"], dict):
        return dict(config["hil_dry_run"])
    return dict(config)


def run_pi_runtime_checks(
    config: dict[str, Any],
    *,
    require_pi: bool | None = None,
) -> PiRuntimeCheckResult:
    settings = hil_settings(config)
    platform_settings = settings.get("platform", {})
    if require_pi is None:
        require_pi = bool(platform_settings.get("require_pi", False))

    metadata = platform_metadata()
    warnings: list[str] = []
    failures: list[str] = []

    if settings.get("dry_run") is not True:
        failures.append("dry_run_required")
    if settings.get("allow_real_actuation") is not False:
        failures.append("allow_real_actuation_must_be_false")
    if settings.get("require_sudo") is True:
        failures.append("sudo_requirement_forbidden")
    if settings.get("require_serial") is True:
        failures.append("serial_requirement_forbidden")
    if settings.get("require_gpio") is True:
        failures.append("gpio_requirement_forbidden")
    if settings.get("require_network_control") is True:
        failures.append("network_control_requirement_forbidden")
    if _contains_forbidden_command_template(settings):
        failures.append("command_templates_forbidden")

    allowed_targets = settings.get("allowed_targets", [])
    if not allowed_targets:
        failures.append("allowed_targets_required")
    for target in allowed_targets:
        if not _is_local_lab_target(str(target)):
            failures.append(f"nonlocal_target:{target}")

    safety = settings.get("safety", {})
    if safety.get("reject_public_targets") is not True:
        failures.append("reject_public_targets_required")
    if safety.get("require_dry_run") is not True:
        failures.append("require_dry_run_required")
    if safety.get("require_local_target") is not True:
        failures.append("require_local_target_required")
    if safety.get("reject_root_required") is not True:
        warnings.append("reject_root_required_not_explicit")
    if safety.get("reject_command_templates") is not True:
        warnings.append("reject_command_templates_not_explicit")

    running_as_root = _running_as_root()
    metadata["running_as_root"] = running_as_root
    allow_root = bool(platform_settings.get("allow_root", False))
    if running_as_root and not allow_root:
        failures.append("running_as_root_forbidden")

    if require_pi and not metadata["raspberry_pi_likely"]:
        failures.append("raspberry_pi_required_not_detected")
    if not require_pi and not metadata["raspberry_pi_likely"]:
        warnings.append("desktop_smoke_mode_not_raspberry_pi")

    return PiRuntimeCheckResult(
        passed=not failures,
        warnings=warnings,
        failures=failures,
        metadata=metadata,
    )


def platform_metadata() -> dict[str, Any]:
    cpuinfo = _read_cpuinfo()
    platform_text = " ".join(
        [
            platform.platform(),
            platform.machine(),
            platform.processor(),
            cpuinfo,
        ]
    ).lower()
    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "hostname": socket.gethostname(),
        "raspberry_pi_likely": "raspberry pi" in platform_text or "bcm" in platform_text,
    }


def _read_cpuinfo() -> str:
    source = Path("/proc/cpuinfo")
    if not source.exists():
        return ""
    try:
        return source.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _running_as_root() -> bool:
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None:
        return False
    try:
        return int(geteuid()) == 0
    except OSError:
        return False


def _is_local_lab_target(target: str) -> bool:
    return target in DEFAULT_ALLOWED_TARGETS or target.startswith(("lab_", "local_", "synthetic_"))


def _contains_forbidden_command_template(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in RAW_COMMAND_KEYS or lowered in {
                "commands",
                "command_templates",
                "real_command",
                "real_commands",
                "sudo",
            }:
                return True
            if _contains_forbidden_command_template(item):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_command_template(item) for item in value)
    return False
