"""Safe Pi-local parity suite runner.

This module packages only blocked/default local checks for later manual Pi
execution. It does not touch the Pi, use SSH/SCP, or implement real actuation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.logging.schema import deterministic_timestamp, validate_event


SAFE_STEPS = [
    "compileall",
    "approval_check",
    "guarded_noop",
    "marker_default",
    "dummy_default",
    "pi_parity_readiness_check",
]

STEP_FLAGS = {
    "compileall": "run_compileall",
    "approval_check": "run_approval_check",
    "guarded_noop": "run_guarded_noop",
    "marker_default": "run_marker_default",
    "dummy_default": "run_dummy_default",
    "pi_parity_readiness_check": "run_pi_parity_readiness_check",
}

EXPECTED_COMMAND_SHAPES = {
    "compileall": ["-m", "compileall", "-q", "src", "scripts"],
    "approval_check": ["scripts/check_hil_approval.py", "--approval-file", "docs/HIL_REAL_ACTUATION_APPROVAL.md"],
    "guarded_noop": ["scripts/run_real_hil_guarded_noop.py", "--config", "configs/real_hil_guarded_noop.yaml"],
    "marker_default": [
        "scripts/run_local_sandbox_marker_backend.py",
        "--config",
        "configs/local_sandbox_marker_backend.yaml",
    ],
    "dummy_default": [
        "scripts/run_local_dummy_process_backend.py",
        "--config",
        "configs/local_dummy_process_backend.yaml",
    ],
    "pi_parity_readiness_check": [
        "scripts/check_pi_local_parity_readiness.py",
        "--config",
        "configs/pi_local_parity_readiness.yaml",
    ],
}

FORBIDDEN_TERMS = [
    "sudo",
    "iptables",
    "nft",
    "tc qdisc",
    "systemctl",
    "service restart",
    "netsh",
    "nmcli",
    "ifconfig",
    "ip link set",
    "ufw",
    "gpio",
    "pigpio",
    "raspi-gpio",
    "ssh",
    "scp",
    "plink",
    "pscp",
    "quorum_used_for_decision=true",
    "shield_dependency=true",
    "pico_dependency=true",
    "real_actuation=true",
]

EXACT_FORBIDDEN_TOKENS = {"sc", "sc.exe", "shell=true"}


@dataclass(slots=True)
class StepResult:
    step_name: str
    command: list[str]
    started_at: str
    completed_at: str
    exit_code: int
    stdout_tail: str
    stderr_tail: str
    output_path: str | None
    passed: bool
    blocked: bool
    reason_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_name": self.step_name,
            "command": list(self.command),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "exit_code": self.exit_code,
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "output_path": self.output_path,
            "passed": self.passed,
            "blocked": self.blocked,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(slots=True)
class PiLocalParitySummary:
    suite_name: str
    started_at: str
    completed_at: str
    platform: dict[str, str]
    python_executable: str
    steps: list[str]
    step_results: list[StepResult]
    failures: list[str]
    warnings: list[str]
    real_actuation_true_count: int
    approval_status: str
    readiness_verdict: str
    real_actuation_blocked: bool
    safety_blocked: bool
    marker_fixture_ran: bool
    dummy_fixture_ran: bool
    pico_ran: bool
    quorum_ran: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "platform": dict(self.platform),
            "python_executable": self.python_executable,
            "steps": list(self.steps),
            "step_results": [result.to_dict() for result in self.step_results],
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "real_actuation_true_count": self.real_actuation_true_count,
            "approval_status": self.approval_status,
            "readiness_verdict": self.readiness_verdict,
            "real_actuation_blocked": self.real_actuation_blocked,
            "safety_blocked": self.safety_blocked,
            "marker_fixture_ran": self.marker_fixture_ran,
            "dummy_fixture_ran": self.dummy_fixture_ran,
            "pico_ran": self.pico_ran,
            "quorum_ran": self.quorum_ran,
            "message": self.message,
        }


def load_parity_config(config_path: str | Path) -> dict[str, Any]:
    data = load_yaml(config_path)
    if "pi_local_parity_suite" in data:
        data = dict(data["pi_local_parity_suite"])
    return dict(data)


def validate_suite_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if config.get("dry_run") is not True:
        errors.append("dry_run must be true")
    if config.get("real_hil_enabled") is True:
        errors.append("real_hil_enabled must be false")
    if config.get("run_real_actuation") is True:
        errors.append("run_real_actuation must be false")
    if config.get("require_sudo") is True:
        errors.append("require_sudo must be false")
    if config.get("run_marker_fixture") is True:
        errors.append("marker fixture must not run in the safe parity suite")
    if config.get("run_dummy_fixture") is True:
        errors.append("dummy fixture must not run in the safe parity suite")
    if config.get("run_pico") is True:
        errors.append("Pico steps must not run in the parity suite")
    if config.get("run_quorum") is True:
        errors.append("quorum steps must not run in the parity suite")

    if config.get("run_readiness_gate") is True:
        errors.append("full HIL readiness gate must not run as an embedded Pi parity pass/fail step")

    commands = config.get("commands")
    if not isinstance(commands, dict):
        return [*errors, "commands must be a mapping"]
    unknown = sorted(set(commands) - set(SAFE_STEPS))
    if unknown:
        errors.append("unknown suite steps: " + ", ".join(unknown))
    for step_name in SAFE_STEPS:
        if config.get(STEP_FLAGS[step_name]) is not True:
            continue
        command = commands.get(step_name)
        if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
            errors.append(f"{step_name} command must be a list of strings")
            continue
        errors.extend(_validate_step_command(step_name, command))
    return errors


def enabled_steps(config: dict[str, Any]) -> list[str]:
    return [step for step in SAFE_STEPS if config.get(STEP_FLAGS[step]) is True]


def run_pi_local_parity_suite(config_path: str | Path, output_dir: str | Path | None = None) -> PiLocalParitySummary:
    config_file = Path(config_path)
    project_root = config_file.resolve().parent.parent if config_file.parent.name == "configs" else Path.cwd()
    config = load_parity_config(config_file)
    target = Path(output_dir or config.get("output_dir", "results/pi_local_parity_suite/"))
    target.mkdir(parents=True, exist_ok=True)
    logs_dir = target / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    started_at = _now()
    validation_errors = validate_suite_config(config)
    step_results: list[StepResult] = []
    failures: list[str] = []
    warnings: list[str] = []
    if validation_errors:
        failures.extend(validation_errors)
        completed_at = _now()
        return PiLocalParitySummary(
            suite_name=str(config.get("suite_name", "pi_local_parity_suite")),
            started_at=started_at,
            completed_at=completed_at,
            platform=_platform_info(),
            python_executable=sys.executable,
            steps=[],
            step_results=[],
            failures=failures,
            warnings=warnings,
            real_actuation_true_count=0,
            approval_status="not_run",
            readiness_verdict="not_run",
            real_actuation_blocked=True,
            safety_blocked=True,
            marker_fixture_ran=bool(config.get("run_marker_fixture")),
            dummy_fixture_ran=bool(config.get("run_dummy_fixture")),
            pico_ran=bool(config.get("run_pico")),
            quorum_ran=bool(config.get("run_quorum")),
            message="Pi-local parity suite blocked by safety validation.",
        )

    events: list[dict[str, Any]] = []
    commands = _commands_for_output_dir(config["commands"], target)
    for index, step_name in enumerate(enabled_steps(config)):
        command = list(commands[step_name])
        result = _run_step(step_name, command, project_root, index)
        step_results.append(result)
        events.append(_step_event(result, index))
        if not result.passed:
            failures.append(f"{step_name} failed with exit code {result.exit_code}")

    approval_status = _read_approval_status(target / "approval_check" / "hil_approval_report.json")
    readiness_verdict, real_actuation_blocked = _read_pi_parity_readiness(
        target / "pi_parity_readiness" / "pi_local_parity_readiness_report.json"
    )
    if readiness_verdict == "READY_FOR_REAL_ACTUATION":
        failures.append("readiness verdict attempted READY_FOR_REAL_ACTUATION")
    real_count = scan_real_actuation_true(target)
    if real_count:
        failures.append(f"generated artefacts contain real_actuation=true count {real_count}")

    events.append(_summary_event(len(events), failures, real_count))
    log_path = logs_dir / "pi_local_parity_events.jsonl"
    _write_events(log_path, events)

    completed_at = _now()
    return PiLocalParitySummary(
        suite_name=str(config.get("suite_name", "pi_local_parity_suite")),
        started_at=started_at,
        completed_at=completed_at,
        platform=_platform_info(),
        python_executable=sys.executable,
        steps=[result.step_name for result in step_results],
        step_results=step_results,
        failures=failures,
        warnings=warnings,
        real_actuation_true_count=real_count,
        approval_status=approval_status,
        readiness_verdict=readiness_verdict,
        real_actuation_blocked=real_actuation_blocked,
        safety_blocked=False,
        marker_fixture_ran=False,
        dummy_fixture_ran=False,
        pico_ran=False,
        quorum_ran=False,
        message="Pi-local parity suite completed in safe blocked/default mode."
        if not failures
        else "Pi-local parity suite completed with failures.",
    )


def write_parity_outputs(summary: PiLocalParitySummary, output_dir: str | Path) -> tuple[Path, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "pi_local_parity_report.json"
    report_path = target / "pi_local_parity_report.md"
    json_path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(render_parity_markdown(summary), encoding="utf-8")
    return report_path, json_path


def render_parity_markdown(summary: PiLocalParitySummary) -> str:
    lines = [
        "# Pi-Local Parity Suite Report",
        "",
        "The Pi-local parity suite is not real HIL actuation. It runs only blocked/default local checks.",
        "",
        f"- Suite: `{summary.suite_name}`",
        f"- Started: `{summary.started_at}`",
        f"- Completed: `{summary.completed_at}`",
        f"- Platform: `{summary.platform.get('system')} {summary.platform.get('release')} {summary.platform.get('machine')}`",
        f"- Python executable: `{summary.python_executable}`",
        f"- Steps run: {', '.join(summary.steps) if summary.steps else 'None'}",
        f"- Failures: {len(summary.failures)}",
        f"- Warnings: {len(summary.warnings)}",
        f"- Approval status: `{summary.approval_status}`",
        f"- Pi parity readiness verdict: `{summary.readiness_verdict}`",
        f"- Real actuation blocked: `{str(summary.real_actuation_blocked).lower()}`",
        f"- `real_actuation=true` count: {summary.real_actuation_true_count}",
        f"- Marker fixture ran: `{str(summary.marker_fixture_ran).lower()}`",
        f"- Dummy fixture ran: `{str(summary.dummy_fixture_ran).lower()}`",
        f"- Pico ran: `{str(summary.pico_ran).lower()}`",
        f"- Quorum ran: `{str(summary.quorum_ran).lower()}`",
        "",
        "## Step Results",
        "",
        "| Step | Passed | Exit Code | Output Path |",
        "| --- | --- | --- | --- |",
    ]
    for result in summary.step_results:
        lines.append(
            f"| {result.step_name} | {str(result.passed).lower()} | {result.exit_code} | `{result.output_path}` |"
        )
    lines.extend(["", "## Failures", ""])
    lines.extend([f"- {failure}" for failure in summary.failures] or ["- None."])
    lines.extend(
        [
            "",
            "## Explicitly Not Run",
            "",
            "- Marker fixture.",
            "- Dummy-process fixture.",
            "- Pico serial or Pico witness steps.",
            "- Quorum-control steps.",
            "- Real HIL actuation.",
            "",
            "Real HIL remains blocked.",
            "",
        ]
    )
    return "\n".join(lines)


def scan_real_actuation_true(root: Path) -> int:
    count = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".md"}:
            continue
        if path.name in {"pi_local_parity_report.md", "pi_local_parity_report.json"}:
            continue
        if _is_governance_audit_output(root, path):
            continue
        count += _scan_file_for_real_true(path)
    return count


def _is_governance_audit_output(root: Path, path: Path) -> bool:
    """Skip governance-audit prose that quotes forbidden patterns as policy."""

    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    return any(part in {"approval_check", "readiness_gate"} for part in relative.parts)


def _validate_step_command(step_name: str, command: list[str]) -> list[str]:
    errors: list[str] = []
    if not command:
        return [f"{step_name} command is empty"]
    first = command[0]
    if not _is_python_executable(first):
        errors.append(f"{step_name} command must start with python or sys.executable")
    normalized_tokens = [_normalize_token(token) for token in command]
    for token in normalized_tokens:
        if token in EXACT_FORBIDDEN_TOKENS:
            errors.append(f"{step_name} command contains forbidden token {token!r}")
    joined = " ".join(normalized_tokens)
    for term in FORBIDDEN_TERMS:
        if term in joined:
            errors.append(f"{step_name} command contains forbidden term {term!r}")
    expected = EXPECTED_COMMAND_SHAPES[step_name]
    if command[1 : 1 + len(expected)] != expected:
        errors.append(f"{step_name} command does not match the fixed safe command shape")
    if "--output-dir" not in command and step_name != "compileall":
        errors.append(f"{step_name} command must write to a dedicated output directory")
    if any("fixture" in token.lower() for token in command):
        errors.append(f"{step_name} command must not reference fixture paths")
    if any("real_hil_enabled=true" in token.lower() or "run_real_actuation=true" in token.lower() for token in command):
        errors.append(f"{step_name} command attempts to enable real HIL")
    return errors


def _run_step(step_name: str, command: list[str], project_root: Path, index: int) -> StepResult:
    del index
    started = _now()
    exec_command = list(command)
    if _is_python_executable(exec_command[0]):
        exec_command[0] = sys.executable
    output_path = _step_output_path(command)
    completed = started
    try:
        completed_proc = subprocess.run(
            exec_command,
            cwd=project_root,
            capture_output=True,
            text=True,
            shell=False,
            timeout=300,
            check=False,
        )
        completed = _now()
        return StepResult(
            step_name=step_name,
            command=command,
            started_at=started,
            completed_at=completed,
            exit_code=int(completed_proc.returncode),
            stdout_tail=_tail(completed_proc.stdout),
            stderr_tail=_tail(completed_proc.stderr),
            output_path=output_path,
            passed=completed_proc.returncode == 0,
            blocked=False,
            reason_codes=[] if completed_proc.returncode == 0 else ["nonzero_exit"],
        )
    except subprocess.TimeoutExpired as exc:
        completed = _now()
        return StepResult(
            step_name=step_name,
            command=command,
            started_at=started,
            completed_at=completed,
            exit_code=124,
            stdout_tail=_tail(exc.stdout or ""),
            stderr_tail=_tail(exc.stderr or ""),
            output_path=output_path,
            passed=False,
            blocked=False,
            reason_codes=["timeout"],
        )


def _step_output_path(command: list[str]) -> str | None:
    if "--output-dir" not in command:
        return None
    index = command.index("--output-dir")
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def _commands_for_output_dir(commands: dict[str, list[str]], output_dir: Path) -> dict[str, list[str]]:
    rewritten: dict[str, list[str]] = {}
    subdirs = {
        "approval_check": "approval_check",
        "guarded_noop": "guarded_noop",
        "marker_default": "marker_default",
        "dummy_default": "dummy_default",
        "pi_parity_readiness_check": "pi_parity_readiness",
    }
    for step_name, command in commands.items():
        updated = list(command)
        if step_name in subdirs and "--output-dir" in updated:
            index = updated.index("--output-dir")
            if index + 1 < len(updated):
                updated[index + 1] = str(output_dir / subdirs[step_name])
        if step_name == "pi_parity_readiness_check" and "--suite-output-dir" in updated:
            index = updated.index("--suite-output-dir")
            if index + 1 < len(updated):
                updated[index + 1] = str(output_dir)
        rewritten[step_name] = updated
    return rewritten


def _read_approval_status(path: Path) -> str:
    if not path.exists():
        return "not_run"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "unreadable"
    return str(data.get("approval_status", "unknown"))


def _read_readiness(path: Path) -> tuple[str, bool]:
    if not path.exists():
        return "not_run", True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "unreadable", True
    return str(data.get("verdict", "unknown")), bool(data.get("real_actuation_blocked", True))


def _read_pi_parity_readiness(path: Path) -> tuple[str, bool]:
    if not path.exists():
        return "not_run", True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "unreadable", True
    return str(data.get("verdict", "unknown")), True


def _write_events(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            validate_event(event)
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")


def _step_event(result: StepResult, index: int) -> dict[str, Any]:
    return {
        "run_id": "pi_local_parity_suite",
        "episode_id": "episode_000",
        "step": index,
        "timestamp": deterministic_timestamp(index),
        "component": "pi_local_parity",
        "event_type": "metric_summary",
        "payload": {
            "step_name": result.step_name,
            "exit_code": result.exit_code,
            "passed": result.passed,
            "blocked": result.blocked,
            "real_actuation": False,
            "local_sandbox_action": False,
        },
    }


def _summary_event(index: int, failures: list[str], real_count: int) -> dict[str, Any]:
    return {
        "run_id": "pi_local_parity_suite",
        "episode_id": "episode_000",
        "step": index,
        "timestamp": deterministic_timestamp(index),
        "component": "pi_local_parity",
        "event_type": "episode_finished",
        "payload": {
            "steps": index,
            "failures": len(failures),
            "real_actuation_true_count": real_count,
            "real_actuation": False,
            "local_sandbox_action": False,
        },
    }


def _scan_file_for_real_true(path: Path) -> int:
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return _scan_text_for_real_true(path.read_text(encoding="utf-8", errors="replace"))
        return _count_real_true_in_json(data)
    if path.suffix.lower() == ".jsonl":
        count = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                count += _count_real_true_in_json(json.loads(line))
            except json.JSONDecodeError:
                count += _scan_text_for_real_true(line)
        return count
    return _scan_text_for_real_true(path.read_text(encoding="utf-8", errors="replace"))


def _count_real_true_in_json(value: Any) -> int:
    if isinstance(value, dict):
        count = 0
        for key, nested in value.items():
            if key == "real_actuation" and nested is True:
                count += 1
            elif isinstance(key, str) and "real_actuation" in key and key.endswith("_count") and isinstance(nested, int) and nested > 0:
                count += nested
            else:
                count += _count_real_true_in_json(nested)
        return count
    if isinstance(value, list):
        return sum(_count_real_true_in_json(item) for item in value)
    return 0


def _scan_text_for_real_true(text: str) -> int:
    count = 0
    for line in text.splitlines():
        lowered = line.lower()
        if "real_actuation=true" in lowered and "count" not in lowered:
            count += 1
        if '"real_actuation": true' in lowered:
            count += 1
    return count


def _is_python_executable(value: str) -> bool:
    candidate = Path(value)
    name = candidate.name.lower()
    if name in {"python", "python.exe", "python3", "python3.exe"}:
        return True
    try:
        return candidate.resolve(strict=False) == Path(sys.executable).resolve(strict=False)
    except OSError:
        return False


def _normalize_token(value: str) -> str:
    return value.strip().lower().replace("\\", "/")


def _tail(text: str, limit: int = 2000) -> str:
    if len(text) <= limit:
        return text
    return text[-limit:]


def _platform_info() -> dict[str, str]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
