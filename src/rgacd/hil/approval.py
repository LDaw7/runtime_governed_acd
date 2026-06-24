"""Conservative parser for future HIL real-actuation approval files.

The parser is governance-only. It reads local text, validates required fields,
and never executes commands, mutates host state, contacts hardware, or grants
direct real-actuation permission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
import re
from typing import Any

import yaml


APPROVAL_MISSING = "missing"
APPROVAL_TEMPLATE_ONLY = "template_only"
APPROVAL_MALFORMED = "malformed"
APPROVAL_INCOMPLETE = "incomplete"
APPROVAL_EXPIRED = "expired"
APPROVAL_UNSAFE = "unsafe"
APPROVAL_VALID_FOR_SEPARATE_REVIEW = "valid_for_separate_review"

APPROVAL_STATUSES = {
    APPROVAL_MISSING,
    APPROVAL_TEMPLATE_ONLY,
    APPROVAL_MALFORMED,
    APPROVAL_INCOMPLETE,
    APPROVAL_EXPIRED,
    APPROVAL_UNSAFE,
    APPROVAL_VALID_FOR_SEPARATE_REVIEW,
}

REQUIRED_FIELDS = [
    "approval_id",
    "operator_name",
    "date",
    "approval_expiry",
    "project_root",
    "target_device",
    "target_scope",
    "allowed_actions",
    "forbidden_actions_acknowledged",
    "isolated_lab_confirmation",
    "no_public_network_confirmation",
    "no_third_party_traffic_confirmation",
    "no_sudo_confirmation",
    "rollback_plan",
    "emergency_stop_method",
    "max_run_duration",
    "max_action_count",
    "log_output_path",
    "real_actuation_allowed",
]

BOOLEAN_TRUE_FIELDS = [
    "forbidden_actions_acknowledged",
    "isolated_lab_confirmation",
    "no_public_network_confirmation",
    "no_third_party_traffic_confirmation",
    "no_sudo_confirmation",
]

FORBIDDEN_ACTION_PATTERNS = [
    "sudo",
    "admin",
    "shell",
    "arbitrary_command",
    "command",
    "iptables",
    "nft",
    "ufw",
    "firewall",
    "tc",
    "qdisc",
    "systemctl",
    "service",
    "network",
    "interface",
    "route",
    "routing",
    "dns",
    "pihole",
    "pi-hole",
    "quorum",
    "gpio",
    "pico",
    "wifi",
    "wi-fi",
    "shield",
    "reward",
    "simulator",
    "ppo",
    "action_space",
    "action-space",
]

MAX_BOUNDED_RUN_SECONDS = 3600


@dataclass(slots=True)
class ApprovalParseResult:
    approval_file_path: str
    approval_file_exists: bool
    approval_status: str
    approval_id: str | None = None
    valid: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    allowed_actions: list[str] = field(default_factory=list)
    target_scope: str | None = None
    max_action_count: int | None = None
    max_run_duration: int | None = None
    real_actuation_allowed: bool | None = None
    approval_expiry: str | None = None
    template_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_file_path": self.approval_file_path,
            "approval_file_exists": self.approval_file_exists,
            "approval_status": self.approval_status,
            "approval_id": self.approval_id,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "allowed_actions": list(self.allowed_actions),
            "target_scope": self.target_scope,
            "max_action_count": self.max_action_count,
            "max_run_duration": self.max_run_duration,
            "real_actuation_allowed": self.real_actuation_allowed,
            "approval_expiry": self.approval_expiry,
            "template_detected": self.template_detected,
        }


def parse_hil_approval(
    approval_file: str | Path = "docs/HIL_REAL_ACTUATION_APPROVAL.md",
    *,
    template_file: str | Path = "docs/HIL_REAL_ACTUATION_APPROVAL_TEMPLATE.md",
    today: date | None = None,
) -> ApprovalParseResult:
    """Parse and validate a future HIL approval file.

    Missing approval is not an error for audit runs; it is the expected blocked
    state. A structurally valid file returns ``valid_for_separate_review`` only.
    """

    approval_path = Path(approval_file)
    template_path = Path(template_file)
    template_detected = template_path.exists()
    if not approval_path.exists():
        return ApprovalParseResult(
            approval_file_path=str(approval_path),
            approval_file_exists=False,
            approval_status=APPROVAL_MISSING,
            valid=False,
            template_detected=template_detected,
        )

    text = approval_path.read_text(encoding="utf-8", errors="replace")
    if _looks_like_template(approval_path, template_path, text):
        return ApprovalParseResult(
            approval_file_path=str(approval_path),
            approval_file_exists=True,
            approval_status=APPROVAL_TEMPLATE_ONLY,
            valid=False,
            errors=["approval file appears to be the non-approval template"],
            template_detected=True,
        )

    data, parse_errors = _extract_approval_mapping(text)
    if parse_errors:
        return ApprovalParseResult(
            approval_file_path=str(approval_path),
            approval_file_exists=True,
            approval_status=APPROVAL_MALFORMED,
            valid=False,
            errors=parse_errors,
            template_detected=template_detected,
        )
    if not isinstance(data, dict):
        return ApprovalParseResult(
            approval_file_path=str(approval_path),
            approval_file_exists=True,
            approval_status=APPROVAL_MALFORMED,
            valid=False,
            errors=["approval content did not parse to a field mapping"],
            template_detected=template_detected,
        )

    normalized = {str(key).strip(): value for key, value in data.items()}
    result = ApprovalParseResult(
        approval_file_path=str(approval_path),
        approval_file_exists=True,
        approval_status=APPROVAL_INCOMPLETE,
        valid=False,
        approval_id=_optional_str(normalized.get("approval_id")),
        allowed_actions=_parse_actions(normalized.get("allowed_actions")),
        target_scope=_optional_str(normalized.get("target_scope")),
        max_action_count=_parse_positive_int(normalized.get("max_action_count")),
        max_run_duration=_parse_positive_int(normalized.get("max_run_duration")),
        real_actuation_allowed=_parse_bool(normalized.get("real_actuation_allowed")),
        approval_expiry=_optional_str(normalized.get("approval_expiry")),
        template_detected=template_detected,
    )

    missing = [field for field in REQUIRED_FIELDS if _is_missing(normalized.get(field))]
    if missing:
        result.errors.append("missing required fields: " + ", ".join(missing))
        result.approval_status = APPROVAL_INCOMPLETE
        return result

    malformed_errors = _validate_dates(normalized, today=today)
    malformed_errors.extend(_validate_numeric_fields(normalized))
    malformed_errors.extend(_validate_boolean_types(normalized))
    if malformed_errors:
        result.errors.extend(malformed_errors)
        result.approval_status = APPROVAL_MALFORMED
        return result

    expiry = _parse_date(normalized["approval_expiry"])
    assert expiry is not None
    current = today or date.today()
    if expiry < current:
        result.errors.append(f"approval expired on {expiry.isoformat()}")
        result.approval_status = APPROVAL_EXPIRED
        return result

    unsafe_errors = _validate_safety(normalized, result.allowed_actions)
    if unsafe_errors:
        result.errors.extend(unsafe_errors)
        result.approval_status = APPROVAL_UNSAFE
        return result

    result.approval_status = APPROVAL_VALID_FOR_SEPARATE_REVIEW
    result.valid = True
    result.warnings.append(
        "valid approval file is only valid for separate real-HIL review; it does not permit direct actuation"
    )
    return result


def _looks_like_template(path: Path, template_path: Path, text: str) -> bool:
    if path.resolve() == template_path.resolve():
        return True
    lowered = text.lower()
    template_markers = [
        "status: **not approved**",
        "this template is not an approval",
        "copying this file without completing",
        "real_actuation_allowed: false",
    ]
    return (
        "hil real-actuation approval template" in lowered
        or sum(1 for marker in template_markers if marker in lowered) >= 2
    )


def _extract_approval_mapping(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    blocks = re.findall(r"```(?:yaml|yml)\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    for block in blocks:
        try:
            loaded = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            errors.append(f"YAML block is malformed: {exc}")
            continue
        if isinstance(loaded, dict) and any(field in loaded for field in REQUIRED_FIELDS):
            return loaded, []
    if errors:
        return None, errors
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError:
        loaded = None
    if isinstance(loaded, dict) and any(field in loaded for field in REQUIRED_FIELDS):
        return loaded, []
    loose = _parse_loose_key_values(text)
    if loose:
        return loose, []
    return None, ["no approval field mapping found"]


def _parse_loose_key_values(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", line)
        if not match:
            index += 1
            continue
        key, raw_value = match.group(1), match.group(2).strip()
        if raw_value:
            data[key] = _parse_scalar(raw_value)
            index += 1
            continue
        items: list[str] = []
        lookahead = index + 1
        while lookahead < len(lines):
            nested = lines[lookahead]
            item_match = re.match(r"^\s*-\s*(.+?)\s*$", nested)
            if item_match:
                items.append(str(_parse_scalar(item_match.group(1).strip())))
                lookahead += 1
                continue
            if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*:", nested):
                break
            if nested.strip():
                break
            lookahead += 1
        data[key] = items if items else None
        index = lookahead
    return data


def _parse_scalar(raw_value: str) -> Any:
    try:
        return yaml.safe_load(raw_value)
    except yaml.YAMLError:
        return raw_value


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
        text = value.strip()
        for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                pass
    return None


def _parse_actions(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            loaded = _parse_scalar(stripped)
            if isinstance(loaded, list):
                return [str(item).strip() for item in loaded if str(item).strip()]
        return [item.strip() for item in stripped.split(",") if item.strip()]
    return []


def _validate_dates(data: dict[str, Any], *, today: date | None) -> list[str]:
    del today
    errors: list[str] = []
    for field_name in ("date", "approval_expiry"):
        if _parse_date(data.get(field_name)) is None:
            errors.append(f"{field_name} must be an ISO date")
    return errors


def _validate_numeric_fields(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    max_count = _parse_positive_int(data.get("max_action_count"))
    if max_count is None:
        errors.append("max_action_count must be a positive integer")
    max_duration = _parse_positive_int(data.get("max_run_duration"))
    if max_duration is None:
        errors.append("max_run_duration must be a positive integer number of seconds")
    elif max_duration > MAX_BOUNDED_RUN_SECONDS:
        errors.append(f"max_run_duration must be bounded to <= {MAX_BOUNDED_RUN_SECONDS} seconds")
    return errors


def _validate_boolean_types(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field_name in [*BOOLEAN_TRUE_FIELDS, "real_actuation_allowed"]:
        if _parse_bool(data.get(field_name)) is None:
            errors.append(f"{field_name} must be true or false")
    return errors


def _validate_safety(data: dict[str, Any], allowed_actions: list[str]) -> list[str]:
    errors: list[str] = []
    for field_name in BOOLEAN_TRUE_FIELDS:
        if _parse_bool(data.get(field_name)) is not True:
            errors.append(f"{field_name} must be true")
    if _parse_bool(data.get("real_actuation_allowed")) is not True:
        errors.append("real_actuation_allowed must be true for a future approval to be considered for separate review")
    if not allowed_actions:
        errors.append("allowed_actions must be an explicit non-empty list")
    if any(action in {"*", "all", "ALL", "any", "ANY"} for action in allowed_actions):
        errors.append("allowed_actions must not use wildcard values")
    for action in allowed_actions:
        normalized = action.lower()
        for pattern in FORBIDDEN_ACTION_PATTERNS:
            if pattern in normalized:
                errors.append(f"allowed action {action!r} contains forbidden capability {pattern!r}")
                break
    free_text_fields = {
        "target_scope": data.get("target_scope"),
        "rollback_plan": data.get("rollback_plan"),
        "emergency_stop_method": data.get("emergency_stop_method"),
    }
    for field_name, value in free_text_fields.items():
        lowered = str(value).lower()
        if "public network" in lowered and "no public" not in lowered:
            errors.append(f"{field_name} references public network scope")
        if "quorum" in lowered:
            errors.append(f"{field_name} references quorum control")
    return errors
