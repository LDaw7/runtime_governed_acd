"""Pure helpers for repository safety and evidence-boundary audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any


APPROVAL_FILE = Path("docs/HIL_REAL_ACTUATION_APPROVAL.md")

FORBIDDEN_TERM_PATTERNS: tuple[str, ...] = (
    r"\breal_actuation\s*=\s*true\b",
    r'"?real_actuation"?\s*:\s*true\b',
    r"\bshield_dependency\s*=\s*true\b",
    r'"?shield_dependency"?\s*:\s*true\b',
    r"\bpico_dependency\s*=\s*true\b",
    r'"?pico_dependency"?\s*:\s*true\b',
    r"\bquorum_used_for_decision\s*=\s*true\b",
    r'"?quorum_used_for_decision"?\s*:\s*true\b',
    r"\bsudo\b",
    r"\biptables\b",
    r"\bnft\b",
    r"\btc\s+qdisc\b",
    r"\bsystemctl\b",
    r"\bservice\s+restart\b",
    r"\bfirewall\b",
    r"\bnetwork\b",
    r"\bgpio\b",
    r"\bpigpio\b",
    r"\braspi-gpio\b",
    r"\bnmcli\b",
    r"\bifconfig\b",
    r"\bip\s+link\s+set\b",
    r"\bufw\b",
    r"\bpico\s+actuation\b",
)

TRUTH_KEYS = {
    "real_actuation",
    "shield_dependency",
    "pico_dependency",
    "quorum_used_for_decision",
}

COUNT_KEYS = {
    "real_actuation_true_count",
    "real_actuation_event_count",
    "real_actuation_result_count",
}


class SafetyAuditError(RuntimeError):
    """Raised when a safety audit helper detects a hard violation."""


@dataclass(frozen=True, slots=True)
class SafetyViolation:
    severity: str
    reason: str
    path: str | None = None
    line: int | None = None
    pattern: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SafetyScanSummary:
    path: str
    real_actuation_true_count: int = 0
    forbidden_term_count: int = 0
    approval_file_exists: bool = False
    violations: list[SafetyViolation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "passed": self.passed,
            "real_actuation_true_count": self.real_actuation_true_count,
            "forbidden_term_count": self.forbidden_term_count,
            "approval_file_exists": self.approval_file_exists,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def classify_safety_violation(
    severity: str,
    reason: str,
    *,
    path: str | Path | None = None,
    line: int | None = None,
    pattern: str | None = None,
    detail: str | None = None,
) -> SafetyViolation:
    """Create a normalized safety violation record."""

    return SafetyViolation(
        severity=severity,
        reason=reason,
        path=str(path) if path is not None else None,
        line=line,
        pattern=pattern,
        detail=detail,
    )


def scan_forbidden_terms(text_or_mapping: Any) -> list[SafetyViolation]:
    """Scan text or structured data for forbidden safety-boundary terms.

    This helper does not decide allowlist context. Callers that scan docs or
    negative tests should classify context before treating a hit as a failure.
    """

    text = _to_text(text_or_mapping)
    violations: list[SafetyViolation] = []
    for pattern in FORBIDDEN_TERM_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            violations.append(
                classify_safety_violation(
                    "major",
                    "forbidden_term",
                    pattern=pattern,
                    detail=match.group(0),
                )
            )
    return violations


def scan_result_tree_for_real_actuation(path: str | Path) -> SafetyScanSummary:
    """Scan JSON/JSONL result files for machine-readable real actuation truth."""

    root = Path(path)
    summary = SafetyScanSummary(path=str(root))
    for candidate in _json_like_files(root):
        if candidate.suffix.lower() == ".jsonl":
            _scan_jsonl_for_real_actuation(candidate, summary)
        else:
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                summary.violations.append(
                    classify_safety_violation(
                        "moderate",
                        "json_parse_failed",
                        path=candidate,
                        detail=str(exc),
                    )
                )
                continue
            count = _truth_count(data)
            if count:
                summary.real_actuation_true_count += count
                summary.violations.append(
                    classify_safety_violation(
                        "critical",
                        "real_actuation_true",
                        path=candidate,
                        detail=f"count={count}",
                    )
                )
    return summary


def assert_no_real_actuation(path: str | Path) -> None:
    """Raise if JSON/JSONL results contain real actuation truth markers."""

    summary = scan_result_tree_for_real_actuation(path)
    if summary.real_actuation_true_count:
        raise SafetyAuditError(
            f"real_actuation=true found under {path}: {summary.real_actuation_true_count}"
        )


def assert_no_approval_file(project_root: str | Path) -> None:
    """Raise if the real-HIL approval file exists."""

    root = Path(project_root)
    approval_path = root / APPROVAL_FILE
    if approval_path.exists():
        raise SafetyAuditError(f"approval file exists unexpectedly: {approval_path}")


def assert_shadow_only_fields(event: dict[str, Any]) -> None:
    """Raise if a Pico/shadow event claims decision/control authority."""

    violations = _shadow_field_violations(event)
    if violations:
        reasons = ", ".join(violation.reason for violation in violations)
        raise SafetyAuditError(f"shadow-only invariant violation: {reasons}")


def summarize_safety_scan(path: str | Path) -> dict[str, Any]:
    """Return a compact combined safety scan summary for result/report folders."""

    root = Path(path)
    summary = scan_result_tree_for_real_actuation(root)
    summary.approval_file_exists = (root / APPROVAL_FILE).exists()
    if summary.approval_file_exists:
        summary.violations.append(
            classify_safety_violation(
                "critical",
                "approval_file_exists",
                path=root / APPROVAL_FILE,
            )
        )
    for text_file in _text_like_files(root):
        try:
            text = text_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            summary.violations.append(
                classify_safety_violation(
                    "minor",
                    "text_scan_failed",
                    path=text_file,
                    detail=str(exc),
                )
            )
            continue
        hits = scan_forbidden_terms(text)
        summary.forbidden_term_count += len(hits)
        for hit in hits:
            summary.violations.append(
                classify_safety_violation(
                    hit.severity,
                    hit.reason,
                    path=text_file,
                    pattern=hit.pattern,
                    detail=hit.detail,
                )
            )
    return summary.to_dict()


def _scan_jsonl_for_real_actuation(path: Path, summary: SafetyScanSummary) -> None:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                summary.violations.append(
                    classify_safety_violation(
                        "moderate",
                        "jsonl_parse_failed",
                        path=path,
                        line=line_number,
                        detail=str(exc),
                    )
                )
                continue
            count = _truth_count(data)
            if count:
                summary.real_actuation_true_count += count
                summary.violations.append(
                    classify_safety_violation(
                        "critical",
                        "real_actuation_true",
                        path=path,
                        line=line_number,
                        detail=f"count={count}",
                    )
                )


def _truth_count(value: Any) -> int:
    count = 0
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = str(key).lower()
            if normalized == "real_actuation" and nested is True:
                count += 1
            elif normalized in COUNT_KEYS and isinstance(nested, (int, float)) and nested > 0:
                count += int(nested)
            else:
                count += _truth_count(nested)
    elif isinstance(value, list):
        for item in value:
            count += _truth_count(item)
    elif isinstance(value, str) and re.search(
        r'"?real_actuation"?\s*(?:=|:)\s*true\b',
        value,
        flags=re.IGNORECASE,
    ):
        count += 1
    return count


def _shadow_field_violations(value: Any, *, path: str = "$") -> list[SafetyViolation]:
    violations: list[SafetyViolation] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = str(key).lower()
            nested_path = f"{path}.{key}"
            if normalized in TRUTH_KEYS and nested is True:
                violations.append(
                    classify_safety_violation(
                        "critical",
                        f"{normalized}_true",
                        detail=nested_path,
                    )
                )
            if normalized == "affects_action" and nested is True:
                violations.append(
                    classify_safety_violation("critical", "affects_action_true", detail=nested_path)
                )
            if normalized == "action_unchanged" and nested is False:
                violations.append(
                    classify_safety_violation("critical", "action_changed", detail=nested_path)
                )
            violations.extend(_shadow_field_violations(nested, path=nested_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            violations.extend(_shadow_field_violations(item, path=f"{path}[{index}]"))
    return violations


def _to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True)
    except TypeError:
        return str(value)


def _json_like_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in {".json", ".jsonl"} else []
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in {".json", ".jsonl"})


def _text_like_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in {".md", ".txt", ".yaml", ".yml"} else []
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".md", ".txt", ".yaml", ".yml"}
    )
