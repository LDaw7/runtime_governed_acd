"""Static safety checks for HIL dry-run command intents."""

from __future__ import annotations

from dataclasses import dataclass, field
from ipaddress import ip_address
import re
from typing import Any

from rgacd.hil.command_schema import (
    DEFAULT_ALLOWED_TARGETS,
    RAW_COMMAND_KEYS,
    SUPPORTED_HIL_ACTIONS,
    HILCommand,
)


@dataclass(slots=True)
class SafetyCheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": list(self.reasons)}


def run_safety_checks(
    command: HILCommand,
    *,
    allowed_targets: list[str] | tuple[str, ...] = DEFAULT_ALLOWED_TARGETS,
    reject_public_targets: bool = True,
    require_dry_run: bool = True,
    require_local_target: bool = True,
    allowed_interfaces: list[str] | tuple[str, ...] | None = None,
) -> SafetyCheckResult:
    """Validate that a HIL command remains dry-run and lab scoped."""

    reasons: list[str] = []
    allowed_target_set = set(allowed_targets)
    allowed_interface_set = set(allowed_interfaces or ())

    if command.action not in SUPPORTED_HIL_ACTIONS:
        reasons.append(f"unknown_action:{command.action}")
    if require_dry_run and command.dry_run is not True:
        reasons.append("dry_run_required")
    if require_local_target and command.target not in allowed_target_set:
        reasons.append(f"target_not_allowed:{command.target}")
    if reject_public_targets and _contains_public_ip(command.target):
        reasons.append("public_target_rejected")
    if _metadata_contains_raw_command(command.metadata):
        reasons.append("raw_command_field_rejected")
    interface = command.metadata.get("interface")
    if interface and interface not in allowed_interface_set:
        reasons.append(f"interface_not_whitelisted:{interface}")
    service_name = command.metadata.get("service_name")
    if isinstance(service_name, str) and "." in service_name and not command.metadata.get("dry_run_label"):
        reasons.append("system_service_name_requires_dry_run_label")

    return SafetyCheckResult(passed=not reasons, reasons=reasons)


_IP_PATTERN = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")


def _contains_public_ip(value: str) -> bool:
    for match in _IP_PATTERN.findall(value):
        try:
            parsed = ip_address(match)
        except ValueError:
            continue
        if parsed.is_global:
            return True
    return False


def _metadata_contains_raw_command(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in RAW_COMMAND_KEYS:
                return True
            if _metadata_contains_raw_command(item):
                return True
    if isinstance(value, list):
        return any(_metadata_contains_raw_command(item) for item in value)
    return False
