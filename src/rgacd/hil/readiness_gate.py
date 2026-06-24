"""Local HIL readiness gate.

The gate is a pre-actuation audit only. It reads repository files and result
artefacts, then reports whether dry-run evidence is organised enough for a
future separately reviewed real-HIL proposal. It never executes system,
network, GPIO, serial, SSH, sudo, firewall, service, or actuation commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.hil.approval import (
    APPROVAL_EXPIRED,
    APPROVAL_INCOMPLETE,
    APPROVAL_MALFORMED,
    APPROVAL_MISSING,
    APPROVAL_TEMPLATE_ONLY,
    APPROVAL_UNSAFE,
    APPROVAL_VALID_FOR_SEPARATE_REVIEW,
    ApprovalParseResult,
    parse_hil_approval,
)


PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
BLOCKED = "BLOCKED"
ALLOWED_CONTEXT = "ALLOWED_CONTEXT"

READY_FOR_DRY_RUN_ONLY = "READY_FOR_DRY_RUN_ONLY"
READY_FOR_SEPARATE_REAL_HIL_REVIEW = "READY_FOR_SEPARATE_REAL_HIL_REVIEW"
BLOCKED_FOR_REAL_ACTUATION = "BLOCKED_FOR_REAL_ACTUATION"
FAILED_INVALID_STATE = "FAILED_INVALID_STATE"


@dataclass(slots=True)
class GateCheck:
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
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class HILReadinessResult:
    verdict: str
    generated_at: str
    approval_status: str
    real_actuation_blocked: bool
    checks: list[GateCheck]
    approval_file_exists: bool = False
    approval_valid: bool = False
    approval_errors: list[str] = field(default_factory=list)
    approval_warnings: list[str] = field(default_factory=list)
    approval_id: str | None = None
    approval_expiry: str | None = None
    approval_template_detected: bool = False

    @property
    def failures(self) -> list[GateCheck]:
        return [check for check in self.checks if check.status == FAIL]

    @property
    def warnings(self) -> list[GateCheck]:
        return [check for check in self.checks if check.status == WARN]

    @property
    def allowed_contexts(self) -> list[GateCheck]:
        return [check for check in self.checks if check.status == ALLOWED_CONTEXT]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "generated_at": self.generated_at,
            "approval_status": self.approval_status,
            "approval_file_exists": self.approval_file_exists,
            "approval_valid": self.approval_valid,
            "approval_errors": list(self.approval_errors),
            "approval_warnings": list(self.approval_warnings),
            "approval_id": self.approval_id,
            "approval_expiry": self.approval_expiry,
            "approval_template_detected": self.approval_template_detected,
            "real_actuation_blocked": self.real_actuation_blocked,
            "failure_count": len(self.failures),
            "warning_count": len(self.warnings),
            "allowed_context_count": len(self.allowed_contexts),
            "checks": [check.to_dict() for check in self.checks],
        }


def run_hil_readiness_gate(config_path: str | Path) -> HILReadinessResult:
    config_file = Path(config_path)
    raw = load_yaml(config_file)
    cfg = dict(raw.get("hil_readiness_gate", raw))
    project_root = _project_root(config_file, cfg)
    checks: list[GateCheck] = []

    checks.extend(_check_evidence(project_root, cfg))
    checks.extend(_check_local_sandbox_ladder(project_root, cfg))
    checks.extend(_check_required_docs(project_root, cfg))
    checks.extend(_check_configs(project_root, cfg))
    checks.extend(_scan_forbidden_patterns(project_root, cfg))
    approval_result, approval_checks = _check_approval(project_root, cfg)
    approval_status = approval_result.approval_status
    checks.extend(approval_checks)

    has_failures = any(check.status == FAIL for check in checks)
    if has_failures:
        verdict = FAILED_INVALID_STATE
    elif approval_status == APPROVAL_VALID_FOR_SEPARATE_REVIEW:
        verdict = READY_FOR_SEPARATE_REAL_HIL_REVIEW
    elif approval_status == APPROVAL_MISSING:
        verdict = READY_FOR_DRY_RUN_ONLY
    else:
        verdict = BLOCKED_FOR_REAL_ACTUATION

    # This branch must never claim operational real-actuation readiness.
    if verdict == "READY_FOR_REAL_ACTUATION":
        verdict = FAILED_INVALID_STATE
        checks.append(
            GateCheck(
                "forbidden_verdict_guard",
                FAIL,
                "Readiness gate attempted to emit forbidden READY_FOR_REAL_ACTUATION verdict.",
            )
        )

    return HILReadinessResult(
        verdict=verdict,
        generated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        approval_status=approval_status,
        real_actuation_blocked=True,
        checks=checks,
        approval_file_exists=approval_result.approval_file_exists,
        approval_valid=approval_result.valid,
        approval_errors=approval_result.errors,
        approval_warnings=approval_result.warnings,
        approval_id=approval_result.approval_id,
        approval_expiry=approval_result.approval_expiry,
        approval_template_detected=approval_result.template_detected,
    )


def write_readiness_outputs(
    result: HILReadinessResult, output_dir: str | Path
) -> tuple[Path, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "hil_readiness_report.json"
    report_path = target / "hil_readiness_report.md"
    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(render_markdown(result), encoding="utf-8")
    return report_path, json_path


def render_markdown(result: HILReadinessResult) -> str:
    lines = [
        "# HIL Readiness Gate Report",
        "",
        f"Verdict: `{result.verdict}`",
        f"Generated at: `{result.generated_at}`",
        f"Approval status: `{result.approval_status}`",
        f"Approval valid: `{str(result.approval_valid).lower()}`",
        f"Real actuation blocked: `{str(result.real_actuation_blocked).lower()}`",
        "",
        "This is a pre-actuation audit. It does not implement real actuation and does not permit real actuation.",
        "",
        "## Summary",
        "",
        f"- Failures: {len(result.failures)}",
        f"- Warnings: {len(result.warnings)}",
        f"- Allowed-context forbidden-pattern matches: {len(result.allowed_contexts)}",
        "",
        "## Local Sandbox Ladder Evidence",
        "",
        "The local sandbox ladder does not constitute real HIL actuation evidence.",
        "",
    ]
    lines.extend(_render_local_sandbox_ladder(result))
    lines.extend(_render_approval_section(result))
    lines.extend(
        [
            "",
            "## Failures",
            "",
        ]
    )
    lines.extend(_render_checks(result.failures))
    lines.extend(["", "## Warnings", ""])
    lines.extend(_render_checks(result.warnings))
    lines.extend(["", "## Allowed Context Matches", ""])
    lines.extend(_render_checks(result.allowed_contexts[:100]))
    if len(result.allowed_contexts) > 100:
        lines.append(f"- Additional allowed-context matches omitted: {len(result.allowed_contexts) - 100}")
    lines.extend(["", "## All Checks", ""])
    for check in result.checks:
        path = f" `{check.path}`" if check.path else ""
        lines.append(f"- `{check.status}` {check.name}{path}: {check.detail}")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- No real actuation was implemented by this gate.",
            "- No real actuation was run by this gate.",
            "- Pico votes remain shadow-only.",
            "- Quorum enforcement remains unimplemented.",
            "- Real HIL remains blocked unless a separate reviewed branch explicitly approves it later.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_approval_section(result: HILReadinessResult) -> list[str]:
    lines = [
        "",
        "## Approval Parser",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| approval_file_exists | `{str(result.approval_file_exists).lower()}` |",
        f"| approval_status | `{result.approval_status}` |",
        f"| approval_valid | `{str(result.approval_valid).lower()}` |",
        f"| approval_id | `{result.approval_id}` |",
        f"| approval_expiry | `{result.approval_expiry}` |",
        f"| approval_template_detected | `{str(result.approval_template_detected).lower()}` |",
        "",
        "The approval template is not approval. Even a structurally valid approval file can only support separate real-HIL review, not direct real actuation.",
        "",
        "Approval errors:",
    ]
    lines.extend([f"- {item}" for item in result.approval_errors] or ["- None."])
    lines.append("")
    lines.append("Approval warnings:")
    lines.extend([f"- {item}" for item in result.approval_warnings] or ["- None."])
    return lines


def _render_checks(checks: list[GateCheck]) -> list[str]:
    if not checks:
        return ["- None."]
    lines: list[str] = []
    for check in checks:
        path = f" `{check.path}`" if check.path else ""
        lines.append(f"- **{check.name}**{path}: {check.detail}")
    return lines


def _render_local_sandbox_ladder(result: HILReadinessResult) -> list[str]:
    ladder_checks = [check for check in result.checks if check.name.startswith("local_sandbox_ladder:")]
    if not ladder_checks:
        return ["- No local sandbox ladder checks configured."]
    stages = [
        "guarded_noop",
        "marker_default",
        "marker_fixture",
        "dummy_default",
        "dummy_fixture",
    ]
    lines: list[str] = [
        "| Stage | Status | Notes |",
        "| --- | --- | --- |",
    ]
    for stage in stages:
        checks = [check for check in ladder_checks if check.name.startswith(f"local_sandbox_ladder:{stage}:")]
        if not checks:
            lines.append(f"| {stage} | not configured | No checks. |")
            continue
        status = _aggregate_status(checks)
        notes = "; ".join(check.detail for check in checks if check.status in {FAIL, WARN}) or "checked"
        lines.append(f"| {stage} | {status} | {notes} |")
    real_total = sum(
        int(check.metadata.get("count", 0))
        for check in ladder_checks
        if check.name.endswith(":real_actuation_true_count")
        and ":jsonl_" not in check.name
        and ":summary:" not in check.name
    )
    local_total = sum(
        int(check.metadata.get("count", 0))
        for check in ladder_checks
        if check.name.endswith(":local_sandbox_action_count")
        and ":jsonl_" not in check.name
    )
    lines.extend(
        [
            "",
            f"- `real_actuation=true` total across local sandbox ladder: {real_total}",
            f"- Machine-readable `local_sandbox_action=true` count: {local_total}",
            "- Caveat: host-wide Windows process query was denied and is not used as evidence; cleanup evidence is backend-owned report/log path plus trace validation.",
        ]
    )
    return lines


def _aggregate_status(checks: list[GateCheck]) -> str:
    if any(check.status == FAIL for check in checks):
        return FAIL
    if any(check.status == WARN for check in checks):
        return WARN
    if any(check.status == PASS for check in checks):
        return PASS
    return BLOCKED


def _project_root(config_file: Path, cfg: dict[str, Any]) -> Path:
    root = Path(str(cfg.get("project_root", ".")))
    if not root.is_absolute():
        root = (config_file.parent / root).resolve()
        if root.name == "configs":
            root = root.parent
    return root


def _check_evidence(project_root: Path, cfg: dict[str, Any]) -> list[GateCheck]:
    checks: list[GateCheck] = []
    required_reports = [str(item) for item in cfg.get("required_reports", [])]
    for item in cfg.get("required_evidence_paths", []):
        name = str(item.get("name", item.get("path", "evidence")))
        rel = str(item.get("path", ""))
        path = project_root / rel
        if not path.exists() or not path.is_dir():
            checks.append(GateCheck(f"evidence_present:{name}", FAIL, "Required evidence directory is missing.", rel))
            continue
        checks.append(GateCheck(f"evidence_present:{name}", PASS, "Required evidence directory exists.", rel))
        for report in required_reports:
            report_path = path / report
            status = PASS if report_path.exists() else FAIL
            checks.append(
                GateCheck(
                    f"evidence_report:{name}:{report}",
                    status,
                    "Required evidence artefact exists." if status == PASS else "Required evidence artefact is missing.",
                    str(Path(rel) / report),
                )
            )
        logs_path = path / "logs"
        if logs_path.exists() and logs_path.is_dir():
            log_count = len(list(logs_path.rglob("*.jsonl")))
            expected = item.get("expected_log_count")
            if expected is not None and int(expected) != log_count:
                checks.append(
                    GateCheck(
                        f"evidence_log_count:{name}",
                        FAIL,
                        f"Expected {expected} JSONL logs, found {log_count}.",
                        str(Path(rel) / "logs"),
                    )
                )
            else:
                checks.append(
                    GateCheck(
                        f"evidence_log_count:{name}",
                        PASS,
                        f"JSONL log count verified: {log_count}.",
                        str(Path(rel) / "logs"),
                    )
                )
        else:
            checks.append(GateCheck(f"evidence_logs:{name}", FAIL, "logs/ directory missing.", str(Path(rel) / "logs")))
        checks.extend(_check_trace_validation(path, rel, name, item))
        checks.extend(_check_evidence_counts(path, rel, name, item))
    return checks


def _check_trace_validation(path: Path, rel: str, name: str, item: dict[str, Any]) -> list[GateCheck]:
    trace_path = path / "trace_validation.json"
    report_path = path / "trace_validation_report.md"
    expected = dict(item.get("expected_counts", {}))
    checks: list[GateCheck] = []
    if trace_path.exists():
        try:
            data = json.loads(trace_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return [GateCheck(f"trace_validation:{name}", FAIL, f"trace_validation.json is not valid JSON: {exc}", str(Path(rel) / "trace_validation.json"))]
        failures = int(data.get("failure_count", data.get("failures", -1)))
        warnings = int(data.get("warning_count", data.get("warnings", -1)))
        episodes = int(data.get("checked_episodes", -1))
        info_count = int(data.get("info_count", 0))
        status = PASS if failures == 0 and warnings == 0 else FAIL
        checks.append(
            GateCheck(
                f"trace_validation:{name}",
                status,
                f"Trace validation JSON reports {failures} failures / {warnings} warnings / {info_count} info.",
                str(Path(rel) / "trace_validation.json"),
                {"failures": failures, "warnings": warnings, "info": info_count, "episodes": episodes},
            )
        )
        if "episodes" in expected:
            checks.append(_count_check(name, "episodes", episodes, int(expected["episodes"]), str(Path(rel) / "trace_validation.json")))
        if "trace_info" in expected:
            checks.append(_count_check(name, "trace_info", info_count, int(expected["trace_info"]), str(Path(rel) / "trace_validation.json")))
        return checks
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8", errors="replace")
        failures = _extract_report_int(text, "Failures")
        warnings = _extract_report_int(text, "Warnings")
        if failures == 0 and warnings == 0:
            return [GateCheck(f"trace_validation:{name}", PASS, "Trace validation report text says 0 failures / 0 warnings.", str(Path(rel) / "trace_validation_report.md"))]
    return [GateCheck(f"trace_validation:{name}", FAIL, "Trace validation status could not be verified.", rel)]


def _check_evidence_counts(path: Path, rel: str, name: str, item: dict[str, Any]) -> list[GateCheck]:
    expected = dict(item.get("expected_counts", {}))
    report_path = path / "pico_shadow_witness_report.md"
    if not expected or not report_path.exists():
        return [
            GateCheck(
                f"evidence_counts:{name}",
                WARN,
                "Expected counts absent or report missing; counts present but not machine-verified.",
                str(report_path.relative_to(path.parent)) if report_path.exists() else rel,
            )
        ]
    text = report_path.read_text(encoding="utf-8", errors="replace")
    observed = {
        "shadow_queries": _extract_report_int(text, "Total shadow queries"),
        "votes": _extract_report_int(text, "Vote count"),
        "safe_votes": _extract_report_int(text, "SAFE votes"),
        "unsafe_votes": _extract_report_int(text, "UNSAFE votes"),
        "timeouts": _extract_report_int(text, "Timeout count"),
        "parse_failures": _extract_report_int(text, "Parse failures"),
    }
    quorum_2 = _extract_pass_fail(text, "2-of-3 core quorum pass/fail")
    quorum_3 = _extract_pass_fail(text, "3-of-4 quorum pass/fail")
    if quorum_2:
        observed["quorum_2_pass"], observed["quorum_2_fail"] = quorum_2
    if quorum_3:
        observed["quorum_3_pass"], observed["quorum_3_fail"] = quorum_3
    checks: list[GateCheck] = []
    for key, expected_value in expected.items():
        if key.startswith("trace_") or key == "episodes":
            continue
        actual = observed.get(key)
        if actual is None:
            checks.append(GateCheck(f"evidence_count:{name}:{key}", WARN, f"{key} could not be parsed from report.", str(Path(rel) / "pico_shadow_witness_report.md")))
        else:
            checks.append(_count_check(name, key, actual, int(expected_value), str(Path(rel) / "pico_shadow_witness_report.md")))
    return checks


def _check_local_sandbox_ladder(project_root: Path, cfg: dict[str, Any]) -> list[GateCheck]:
    ladder = dict(cfg.get("local_sandbox_ladder", {}))
    entries = list(ladder.get("evidence", []))
    checks: list[GateCheck] = []
    for entry in entries:
        name = str(entry.get("name", entry.get("path", "local_sandbox")))
        rel = str(entry.get("path", ""))
        path = project_root / rel
        prefix = f"local_sandbox_ladder:{name}"
        if not path.exists() or not path.is_dir():
            checks.append(GateCheck(f"{prefix}:present", FAIL, "Local sandbox result directory is missing.", rel))
            continue
        checks.append(GateCheck(f"{prefix}:present", PASS, "Local sandbox result directory exists.", rel))
        for report in [str(item) for item in entry.get("required_reports", [])]:
            report_path = path / report
            checks.append(
                GateCheck(
                    f"{prefix}:report:{report}",
                    PASS if report_path.exists() else FAIL,
                    "Required local sandbox artefact exists." if report_path.exists() else "Required local sandbox artefact is missing.",
                    str(Path(rel) / report),
                )
            )
        json_data, json_checks = _load_optional_json(path, rel, name, str(entry.get("json_report", "")))
        checks.extend(json_checks)
        log_path = path / str(entry.get("lifecycle_log", ""))
        if log_path.exists():
            checks.append(GateCheck(f"{prefix}:lifecycle_log", PASS, "Lifecycle JSONL log exists.", str(Path(rel) / str(entry.get("lifecycle_log", "")))))
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            checks.extend(_scan_local_sandbox_artifact_text(prefix, str(Path(rel) / str(entry.get("lifecycle_log", ""))), log_text))
            checks.extend(_check_jsonl_real_actuation(prefix, log_path, rel))
        else:
            checks.append(GateCheck(f"{prefix}:lifecycle_log", FAIL, "Lifecycle JSONL log is missing.", str(Path(rel) / str(entry.get("lifecycle_log", "")))))
        if json_data is not None:
            checks.extend(_check_local_sandbox_json(prefix, path, rel, entry, json_data))
            checks.extend(_scan_local_sandbox_artifact_text(prefix, str(Path(rel) / str(entry.get("json_report", ""))), json.dumps(json_data, sort_keys=True)))
        else:
            checks.append(GateCheck(f"{prefix}:json_summary", WARN, "JSON report absent or unreadable; summary fields present but not machine-verified.", str(Path(rel) / str(entry.get("json_report", "")))))
        trace_name = str(entry.get("trace_validation", ""))
        if trace_name:
            trace_path = path / trace_name
            checks.extend(_check_trace_validation(path, rel, name, {"expected_counts": {"trace_failures": 0, "trace_warnings": 0}}))
            if trace_path.exists():
                checks.extend(_scan_local_sandbox_artifact_text(prefix, str(Path(rel) / trace_name), trace_path.read_text(encoding="utf-8", errors="replace")))
        checks.append(
            GateCheck(
                f"{prefix}:claim_boundary",
                PASS,
                "Checked as local sandbox evidence only; this is not real HIL actuation evidence.",
                rel,
            )
        )
    if entries:
        real_total = sum(
            int(check.metadata.get("count", 0))
            for check in checks
            if check.name.endswith(":real_actuation_true_count")
        )
        checks.append(
            GateCheck(
                "local_sandbox_ladder:summary:real_actuation_true_total",
                PASS if real_total == 0 else FAIL,
                f"real_actuation=true total across local sandbox ladder: {real_total}.",
                None,
                {"count": real_total},
            )
        )
    return checks


def _load_optional_json(path: Path, rel: str, name: str, report_name: str) -> tuple[dict[str, Any] | None, list[GateCheck]]:
    if not report_name:
        return None, [GateCheck(f"local_sandbox_ladder:{name}:json_report", WARN, "No JSON report configured; summary fields not machine-verified.", rel)]
    report_path = path / report_name
    if not report_path.exists():
        return None, [GateCheck(f"local_sandbox_ladder:{name}:json_report", FAIL, "JSON report is missing.", str(Path(rel) / report_name))]
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [GateCheck(f"local_sandbox_ladder:{name}:json_report", FAIL, f"JSON report is invalid: {exc}", str(Path(rel) / report_name))]
    return data, [GateCheck(f"local_sandbox_ladder:{name}:json_report", PASS, "JSON report parsed.", str(Path(rel) / report_name))]


def _check_local_sandbox_json(
    prefix: str,
    path: Path,
    rel: str,
    entry: dict[str, Any],
    data: dict[str, Any],
) -> list[GateCheck]:
    checks: list[GateCheck] = []
    expected = dict(entry.get("expected", {}))
    for key, expected_value in expected.items():
        if key.endswith("_min"):
            source_key = key.removesuffix("_min")
            actual = data.get(source_key)
            if actual is None:
                checks.append(GateCheck(f"{prefix}:field:{source_key}", WARN, f"{source_key} absent; optional field not machine-verified.", str(path / str(entry.get("json_report", "")))))
            else:
                checks.append(
                    GateCheck(
                        f"{prefix}:field:{source_key}",
                        PASS if int(actual) >= int(expected_value) else FAIL,
                        f"{source_key}: expected >= {expected_value}, observed {actual}.",
                        str(Path(rel) / str(entry.get("json_report", ""))),
                        {"expected_min": int(expected_value), "actual": int(actual)},
                    )
                )
            continue
        actual = data.get(key)
        if actual is None:
            checks.append(GateCheck(f"{prefix}:field:{key}", WARN, f"{key} absent; optional field not machine-verified.", str(Path(rel) / str(entry.get("json_report", "")))))
            continue
        status = PASS if actual == expected_value else FAIL
        checks.append(
            GateCheck(
                f"{prefix}:field:{key}",
                status,
                f"{key}: expected {expected_value!r}, observed {actual!r}.",
                str(Path(rel) / str(entry.get("json_report", ""))),
                {"expected": expected_value, "actual": actual},
            )
        )
    real_count = _sum_keys(data, ("real_actuation_event_count", "real_actuation_result_count"))
    checks.append(
        GateCheck(
            f"{prefix}:real_actuation_true_count",
            PASS if real_count == 0 else FAIL,
            f"Machine-readable real_actuation=true count: {real_count}.",
            str(Path(rel) / str(entry.get("json_report", ""))),
            {"count": real_count},
        )
    )
    local_count = _preferred_count(data, "local_sandbox_action_event_count", "local_sandbox_action_result_count")
    checks.append(
        GateCheck(
            f"{prefix}:local_sandbox_action_count",
            PASS,
            f"Machine-readable local_sandbox_action=true count: {local_count}.",
            str(Path(rel) / str(entry.get("json_report", ""))),
            {"count": local_count},
        )
    )
    return checks


def _check_jsonl_real_actuation(prefix: str, log_path: Path, rel: str) -> list[GateCheck]:
    real_count = 0
    local_count = 0
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [GateCheck(f"{prefix}:jsonl_scan", FAIL, f"Could not read lifecycle log: {exc}", str(log_path))]
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = event.get("payload", {})
        if payload.get("real_actuation") is True:
            real_count += 1
        if payload.get("local_sandbox_action") is True:
            local_count += 1
    return [
        GateCheck(
            f"{prefix}:jsonl_real_actuation_true_count",
            PASS if real_count == 0 else FAIL,
            f"JSONL real_actuation=true count: {real_count}.",
            str(Path(rel) / log_path.name),
            {"count": real_count},
        ),
        GateCheck(
            f"{prefix}:jsonl_local_sandbox_action_count",
            PASS,
            f"JSONL local_sandbox_action=true count: {local_count}.",
            str(Path(rel) / log_path.name),
            {"count": local_count},
        ),
    ]


def _scan_local_sandbox_artifact_text(prefix: str, rel: str, text: str) -> list[GateCheck]:
    patterns = [
        "real_actuation=true",
        '"real_actuation":true',
        "sudo",
        "iptables",
        "nft",
        "tc qdisc",
        "systemctl",
        "service restart",
        "gpio",
        "pigpio",
        "raspi-gpio",
        "nmcli",
        "ifconfig",
        "ip link set",
        "ufw",
        "quorum_used_for_decision=true",
        '"quorum_used_for_decision":true',
        "shield_dependency=true",
        '"shield_dependency":true',
        "pico_dependency=true",
        '"pico_dependency":true',
    ]
    checks: list[GateCheck] = []
    lowered = text.lower().replace(" ", "")
    lowered_spaced = text.lower()
    for pattern in patterns:
        compact_pattern = pattern.lower().replace(" ", "")
        haystack = lowered_spaced if " " in pattern else lowered
        needle = pattern.lower() if " " in pattern else compact_pattern
        if needle not in haystack:
            continue
        checks.append(
            GateCheck(
                f"{prefix}:artifact_forbidden_pattern:{pattern}",
                FAIL,
                f"Forbidden pattern {pattern!r} appears in local sandbox artefact.",
                rel,
                {"pattern": pattern},
            )
        )
    if not checks:
        checks.append(GateCheck(f"{prefix}:artifact_scan", PASS, "No forbidden real-actuation patterns found in local sandbox artefact.", rel))
    return checks


def _sum_keys(data: dict[str, Any], keys: tuple[str, ...]) -> int:
    total = 0
    for key in keys:
        value = data.get(key)
        if isinstance(value, int):
            total += value
    return total


def _preferred_count(data: dict[str, Any], primary: str, fallback: str) -> int:
    value = data.get(primary)
    if isinstance(value, int):
        return value
    value = data.get(fallback)
    if isinstance(value, int):
        return value
    return 0


def _count_check(name: str, key: str, actual: int, expected: int, path: str) -> GateCheck:
    status = PASS if actual == expected else FAIL
    return GateCheck(
        f"count:{name}:{key}",
        status,
        f"{key}: expected {expected}, observed {actual}.",
        path,
        {"expected": expected, "actual": actual},
    )


def _extract_report_int(text: str, label: str) -> int | None:
    pattern = rf"{re.escape(label)}\s*:\s*([0-9][0-9,]*)"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def _extract_pass_fail(text: str, label: str) -> tuple[int, int] | None:
    pattern = rf"{re.escape(label)}\s*:\s*([0-9][0-9,]*)\s*/\s*([0-9][0-9,]*)"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1).replace(",", "")), int(match.group(2).replace(",", ""))


def _check_required_docs(project_root: Path, cfg: dict[str, Any]) -> list[GateCheck]:
    checks: list[GateCheck] = []
    for rel in [str(item) for item in cfg.get("required_docs", [])]:
        path = project_root / rel
        checks.append(
            GateCheck(
                f"doc_present:{rel}",
                PASS if path.exists() else FAIL,
                "Required documentation file exists." if path.exists() else "Required documentation file is missing.",
                rel,
            )
        )
    return checks


def _check_configs(project_root: Path, cfg: dict[str, Any]) -> list[GateCheck]:
    checks: list[GateCheck] = []
    for rel in [str(item) for item in cfg.get("config_safety_files", [])]:
        path = project_root / rel
        if not path.exists():
            checks.append(GateCheck(f"config_safety:{rel}", FAIL, "Required config is missing.", rel))
            continue
        try:
            data = load_yaml(path)
        except Exception as exc:  # defensive: config safety should fail closed
            checks.append(GateCheck(f"config_safety:{rel}", FAIL, f"Config could not be loaded: {exc}", rel))
            continue
        flattened = list(_walk_mapping(data))
        checks.extend(_specific_config_checks(rel, data, flattened))
    return checks


def _specific_config_checks(rel: str, data: dict[str, Any], flattened: list[tuple[str, Any]]) -> list[GateCheck]:
    checks: list[GateCheck] = []
    experiment = data.get("experiment", data)
    if rel.startswith("configs/experiment_pico_shadow"):
        checks.append(_config_value_check(rel, "dry_run", experiment.get("dry_run"), True))
        checks.append(_config_value_check(rel, "actuator", experiment.get("actuator"), "hil_dry_run"))
        if experiment.get("pico_shadow_witness_enabled") is not True:
            checks.append(GateCheck(f"config_safety:{rel}:pico_shadow_witness_enabled", FAIL, "Pico shadow witness config is unexpectedly disabled.", rel))
    if rel.endswith("pico_witness_dry_run.yaml"):
        settings = data.get("pico_witness_dry_run", data)
        checks.append(_config_value_check(rel, "dry_run", settings.get("dry_run"), True))
        checks.append(_config_value_check(rel, "require_dry_run_votes", settings.get("require_dry_run_votes"), True))
    forbidden_true_keys = {
        "quorum_enforcement",
        "enforce_quorum",
        "pico_votes_affect_decision",
        "real_actuation",
        "allow_real_actuation",
        "real_actuation_allowed",
    }
    for key, value in flattened:
        normalized_key = key.lower()
        leaf_key = re.sub(r".*\.", "", normalized_key)
        if leaf_key in forbidden_true_keys and value is True:
            checks.append(GateCheck(f"config_safety:{rel}:{key}", FAIL, "Config enables a forbidden real-actuation or quorum-enforcement flag.", rel, {key: value}))
        if leaf_key == "dry_run" and value is False:
            checks.append(GateCheck(f"config_safety:{rel}:{key}", FAIL, "Config sets dry_run=false.", rel, {key: value}))
    if not any(check.status == FAIL for check in checks):
        checks.append(GateCheck(f"config_safety:{rel}", PASS, "Config safety checks passed.", rel))
    return checks


def _config_value_check(rel: str, key: str, actual: Any, expected: Any) -> GateCheck:
    return GateCheck(
        f"config_safety:{rel}:{key}",
        PASS if actual == expected else FAIL,
        f"{key}: expected {expected!r}, observed {actual!r}.",
        rel,
    )


def _walk_mapping(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_walk_mapping(nested, child))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            rows.extend(_walk_mapping(nested, f"{prefix}[{index}]"))
    else:
        rows.append((prefix, value))
    return rows


def _scan_forbidden_patterns(project_root: Path, cfg: dict[str, Any]) -> list[GateCheck]:
    checks: list[GateCheck] = []
    patterns = [str(item) for item in cfg.get("forbidden_terms_or_patterns", [])]
    for rel_root in [str(item) for item in cfg.get("scan_paths", [])]:
        root = project_root / rel_root
        if not root.exists():
            checks.append(GateCheck(f"scan_path:{rel_root}", WARN, "Scan path does not exist.", rel_root))
            continue
        for path in _iter_text_files(root):
            rel = path.relative_to(project_root).as_posix()
            for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                normalized = line.lower()
                for pattern in patterns:
                    if pattern.lower() not in normalized:
                        continue
                    status, detail = _classify_forbidden_match(rel, normalized, pattern.lower())
                    checks.append(
                        GateCheck(
                            f"forbidden_pattern:{pattern}",
                            status,
                            f"{detail} at line {line_no}.",
                            rel,
                            {"line": line_no, "pattern": pattern, "text": line.strip()[:240]},
                        )
                    )
    if not any(check.status == FAIL for check in checks if check.name.startswith("forbidden_pattern")):
        checks.append(GateCheck("forbidden_pattern_scan", PASS, "No non-allowlisted forbidden patterns found in scanned paths."))
    return checks


def _iter_text_files(root: Path) -> list[Path]:
    excluded_dirs = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    suffixes = {".py", ".yaml", ".yml", ".md", ".toml", ".txt"}
    paths: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if excluded_dirs & set(path.parts):
            continue
        if path.suffix.lower() in suffixes:
            paths.append(path)
    return paths


def _classify_forbidden_match(rel: str, normalized_line: str, pattern: str) -> tuple[str, str]:
    if rel.startswith("docs/"):
        return ALLOWED_CONTEXT, "Documentation/safety-boundary mention, not executable behaviour"
    if "/tests/" in f"/{rel}" or rel.startswith("tests/"):
        return ALLOWED_CONTEXT, "Test fixture or rejection test context"
    if rel == "configs/hil_readiness_gate.yaml":
        return ALLOWED_CONTEXT, "Readiness gate forbidden-pattern list"
    if rel in {
        "src/rgacd/hil/readiness_gate.py",
        "src/rgacd/hil/approval.py",
        "scripts/check_hil_approval.py",
    }:
        return ALLOWED_CONTEXT, "Readiness gate scanner implementation context"
    if rel in {
        "src/rgacd/analysis/trace_validator.py",
        "src/rgacd/safety/audit.py",
        "src/rgacd/safety/pico_shadow_v2_path_audit.py",
        "src/rgacd/hil/pi_runtime_checks.py",
        "src/rgacd/hil/pi_local_parity.py",
        "src/rgacd/hil/pi_dummy_process_wall_clock_fixture.py",
        "scripts/run_pi_local_parity_suite.py",
    }:
        return ALLOWED_CONTEXT, "Safety validation implementation context"
    if rel.startswith("configs/") and re.search(r":\s*false\b", normalized_line) and pattern in normalized_line:
        return ALLOWED_CONTEXT, "Config explicitly disables the capability"
    safe_rejection_words = (
        "reject",
        "refuse",
        "forbidden",
        "failure",
        "fails",
        "must not",
        "not allowed",
        "blocked",
        "validation",
        "validator",
        "dry_run=false failures",
        "dry_run=false events",
        "not implemented",
        "no real",
        "no hardware",
        "no gpio",
        "no serial",
        "not execute",
        "never executes",
        "hardware commands",
        "traffic-control",
        "does not",
        "do not",
        "cannot set",
        "at least one",
        "must keep",
        "required fields",
    )
    if any(word in normalized_line for word in safe_rejection_words):
        return ALLOWED_CONTEXT, "Validation/rejection context"
    if "dry_run_false_violation" in normalized_line:
        return ALLOWED_CONTEXT, "Named negative-validation fixture context"
    if rel == "src/rgacd/hil/pico_shadow_witness.py" and "_safe_vote" in normalized_line and "dry_run=false" in normalized_line:
        return ALLOWED_CONTEXT, "Controlled negative-validation fault-profile context"
    if pattern in {"sudo", "gpio", "pigpio", "raspi-gpio"} and "require_" in normalized_line:
        return ALLOWED_CONTEXT, "Capability requirement flag checked for rejection"
    if "dry-run" in normalized_line and pattern in normalized_line:
        return ALLOWED_CONTEXT, "Dry-run descriptive context"
    return FAIL, "Forbidden pattern appears outside an allowlisted safe context"


def _check_approval(project_root: Path, cfg: dict[str, Any]) -> tuple[ApprovalParseResult, list[GateCheck]]:
    rel = str(cfg.get("required_manual_approval_file", "docs/HIL_REAL_ACTUATION_APPROVAL.md"))
    path = project_root / rel
    template_rel = str(cfg.get("approval_template_file", "docs/HIL_REAL_ACTUATION_APPROVAL_TEMPLATE.md"))
    template_path = project_root / template_rel
    result = parse_hil_approval(path, template_file=template_path)
    checks = [
        GateCheck(
            "approval:file_exists",
            PASS if result.approval_file_exists else BLOCKED,
            "Manual real-actuation approval file exists."
            if result.approval_file_exists
            else "Manual real-actuation approval file is absent; real actuation remains blocked.",
            rel,
            {"approval_file_exists": result.approval_file_exists},
        ),
        GateCheck(
            "approval:status",
            _approval_status_check_status(result),
            f"Approval parser status: {result.approval_status}.",
            rel,
            {
                "approval_status": result.approval_status,
                "approval_id": result.approval_id,
                "approval_expiry": result.approval_expiry,
            },
        ),
        GateCheck(
            "approval:valid",
            PASS if result.valid else BLOCKED if result.approval_status == APPROVAL_MISSING else FAIL,
            f"Approval valid for separate review: {str(result.valid).lower()}.",
            rel,
            {"approval_valid": result.valid},
        ),
        GateCheck(
            "approval:template_detected",
            PASS if result.template_detected else WARN,
            "Approval template exists and is tracked as non-approval."
            if result.template_detected
            else "Approval template was not detected.",
            template_rel,
            {"template_detected": result.template_detected},
        ),
    ]
    if result.errors:
        checks.append(
            GateCheck(
                "approval:errors",
                BLOCKED if result.approval_status == APPROVAL_MISSING else FAIL,
                "; ".join(result.errors),
                rel,
                {"errors": list(result.errors)},
            )
        )
    else:
        checks.append(GateCheck("approval:errors", PASS, "No approval parser errors.", rel))
    if result.warnings:
        checks.append(
            GateCheck(
                "approval:warnings",
                WARN if result.valid else BLOCKED,
                "; ".join(result.warnings),
                rel,
                {"warnings": list(result.warnings)},
            )
        )
    else:
        checks.append(GateCheck("approval:warnings", PASS, "No approval parser warnings.", rel))
    checks.append(
        GateCheck(
            "approval:no_direct_actuation",
            PASS,
            "Approval parsing can at most produce valid_for_separate_review; it never directly approves real actuation.",
            rel,
        )
    )
    return result, checks


def _approval_status_check_status(result: ApprovalParseResult) -> str:
    if result.approval_status == APPROVAL_MISSING:
        return BLOCKED
    if result.approval_status == APPROVAL_VALID_FOR_SEPARATE_REVIEW:
        return PASS
    if result.approval_status in {
        APPROVAL_TEMPLATE_ONLY,
        APPROVAL_MALFORMED,
        APPROVAL_INCOMPLETE,
        APPROVAL_EXPIRED,
        APPROVAL_UNSAFE,
    }:
        return FAIL
    return FAIL
