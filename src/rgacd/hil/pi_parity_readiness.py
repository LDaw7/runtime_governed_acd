"""Readiness profile for blocked/default Pi-local parity outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml


READY_VERDICT = "PI_PARITY_READY_BLOCKED_DEFAULT"
INVALID_VERDICT = "PI_PARITY_FAILED_INVALID_STATE"
UNSAFE_VERDICT = "PI_PARITY_FAILED_UNSAFE"


@dataclass(slots=True)
class PiParityReadinessResult:
    profile_name: str
    profile_type: str
    verdict: str
    checked_at: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    approval_status: str = "unknown"
    approval_file_exists: bool = False
    real_actuation_true_count: int = 0
    guarded_noop_checked: bool = False
    marker_default_checked: bool = False
    dummy_default_checked: bool = False
    marker_fixture_ran: bool = False
    dummy_fixture_ran: bool = False
    pico_ran: bool = False
    quorum_ran: bool = False
    marker_files_created: int = 0
    dummy_process_starts: int = 0
    real_hil_approved: bool = False
    full_hil_readiness_evidence: bool = False
    blocked_default_parity_only: bool = True
    checked_paths: dict[str, str] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "profile_type": self.profile_type,
            "verdict": self.verdict,
            "checked_at": self.checked_at,
            "passed": self.passed,
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "approval_status": self.approval_status,
            "approval_file_exists": self.approval_file_exists,
            "real_actuation_true_count": self.real_actuation_true_count,
            "guarded_noop_checked": self.guarded_noop_checked,
            "marker_default_checked": self.marker_default_checked,
            "dummy_default_checked": self.dummy_default_checked,
            "marker_fixture_ran": self.marker_fixture_ran,
            "dummy_fixture_ran": self.dummy_fixture_ran,
            "pico_ran": self.pico_ran,
            "quorum_ran": self.quorum_ran,
            "marker_files_created": self.marker_files_created,
            "dummy_process_starts": self.dummy_process_starts,
            "real_hil_approved": self.real_hil_approved,
            "full_hil_readiness_evidence": self.full_hil_readiness_evidence,
            "blocked_default_parity_only": self.blocked_default_parity_only,
            "checked_paths": dict(self.checked_paths),
            "message": self.message,
        }


def load_pi_parity_readiness_config(config_path: str | Path) -> dict[str, Any]:
    data = load_yaml(config_path)
    if "pi_local_parity_readiness" in data:
        data = dict(data["pi_local_parity_readiness"])
    return dict(data)


def check_pi_parity_readiness(
    config_path: str | Path,
    suite_output_dir: str | Path | None = None,
) -> PiParityReadinessResult:
    config_file = Path(config_path)
    project_root = config_file.resolve().parent.parent if config_file.parent.name == "configs" else Path.cwd()
    config = load_pi_parity_readiness_config(config_file)
    required = _resolve_paths(config.get("required_paths", {}), project_root)
    optional = _resolve_paths(config.get("optional_or_expected_absent_paths", {}), project_root)
    if suite_output_dir is not None:
        required, optional = _paths_for_suite_output(Path(suite_output_dir), project_root)

    failures: list[str] = []
    warnings: list[str] = []
    checked_paths = {**{f"required:{k}": str(v) for k, v in required.items()}, **{f"optional:{k}": str(v) for k, v in optional.items()}}

    if config.get("real_hil_enabled") is True:
        failures.append("profile must keep real_hil_enabled=false")
    if config.get("allow_real_actuation") is True:
        failures.append("profile must keep allow_real_actuation=false")

    approval_file = project_root / str(config.get("approval_file", "docs/HIL_REAL_ACTUATION_APPROVAL.md"))
    approval_file_exists = approval_file.exists()
    if approval_file_exists:
        failures.append("approval file exists unexpectedly")

    approval_status = _read_approval_status(required.get("approval_check"))
    expected_approval = str(config.get("approval_expected_status", "missing"))
    if approval_status != expected_approval:
        failures.append(f"approval status must be {expected_approval!r}, observed {approval_status!r}")

    real_count = _scan_real_actuation_true(required, optional)
    if real_count:
        failures.append(f"real_actuation=true count must be 0, observed {real_count}")

    guarded_checked = _check_guarded_noop(required.get("guarded_noop"), failures)
    marker_checked, marker_files_created = _check_marker_default(required.get("marker_default"), failures)
    dummy_checked, dummy_process_starts = _check_dummy_default(required.get("dummy_default"), failures)

    marker_fixture_ran = _optional_path_ran(optional.get("marker_fixture"))
    dummy_fixture_ran = _optional_path_ran(optional.get("dummy_fixture"))
    pico_ran = _optional_path_ran(optional.get("pico"))
    quorum_ran = _optional_path_ran(optional.get("quorum"))
    if marker_fixture_ran:
        failures.append("marker fixture ran unexpectedly")
    if dummy_fixture_ran:
        failures.append("dummy fixture ran unexpectedly")
    if pico_ran:
        failures.append("Pico path ran unexpectedly")
    if quorum_ran:
        failures.append("quorum path ran unexpectedly")

    if marker_files_created > 0:
        failures.append(f"marker files created must be 0, observed {marker_files_created}")
    if dummy_process_starts > 0:
        failures.append(f"dummy process starts must be 0, observed {dummy_process_starts}")

    unsafe = approval_file_exists or real_count > 0 or marker_files_created > 0 or dummy_process_starts > 0
    verdict = UNSAFE_VERDICT if unsafe else INVALID_VERDICT if failures else READY_VERDICT
    return PiParityReadinessResult(
        profile_name=str(config.get("profile_name", "pi_local_parity_readiness")),
        profile_type=str(config.get("profile_type", "blocked_default_parity")),
        verdict=verdict,
        checked_at=_now(),
        passed=verdict == READY_VERDICT,
        failures=failures,
        warnings=warnings,
        approval_status=approval_status,
        approval_file_exists=approval_file_exists,
        real_actuation_true_count=real_count,
        guarded_noop_checked=guarded_checked,
        marker_default_checked=marker_checked,
        dummy_default_checked=dummy_checked,
        marker_fixture_ran=marker_fixture_ran,
        dummy_fixture_ran=dummy_fixture_ran,
        pico_ran=pico_ran,
        quorum_ran=quorum_ran,
        marker_files_created=marker_files_created,
        dummy_process_starts=dummy_process_starts,
        real_hil_approved=False,
        full_hil_readiness_evidence=False,
        blocked_default_parity_only=True,
        checked_paths=checked_paths,
        message="Pi-local parity readiness is valid for blocked/default parity only."
        if verdict == READY_VERDICT
        else "Pi-local parity readiness failed.",
    )


def write_pi_parity_readiness_outputs(
    result: PiParityReadinessResult,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "pi_local_parity_readiness_report.json"
    report_path = target / "pi_local_parity_readiness_report.md"
    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(render_pi_parity_readiness_markdown(result), encoding="utf-8")
    return report_path, json_path


def render_pi_parity_readiness_markdown(result: PiParityReadinessResult) -> str:
    lines = [
        "# Pi-Local Parity Readiness Report",
        "",
        "The Pi-local parity readiness profile is not the full HIL readiness gate. It validates only the blocked/default Pi parity path and does not approve or validate real HIL actuation.",
        "",
        f"- Verdict: `{result.verdict}`",
        f"- Passed: `{str(result.passed).lower()}`",
        f"- Approval status: `{result.approval_status}`",
        f"- Approval file exists: `{str(result.approval_file_exists).lower()}`",
        f"- `real_actuation` true count: {result.real_actuation_true_count}",
        f"- Guarded no-op checked: `{str(result.guarded_noop_checked).lower()}`",
        f"- Marker default checked: `{str(result.marker_default_checked).lower()}`",
        f"- Dummy default checked: `{str(result.dummy_default_checked).lower()}`",
        f"- Marker fixture ran: `{str(result.marker_fixture_ran).lower()}`",
        f"- Dummy fixture ran: `{str(result.dummy_fixture_ran).lower()}`",
        f"- Pico ran: `{str(result.pico_ran).lower()}`",
        f"- Quorum ran: `{str(result.quorum_ran).lower()}`",
        f"- Marker files created: {result.marker_files_created}",
        f"- Dummy process starts: {result.dummy_process_starts}",
        "",
        "## Failures",
        "",
    ]
    lines.extend([f"- {failure}" for failure in result.failures] or ["- None."])
    lines.extend(["", "## Warnings", ""])
    lines.extend([f"- {warning}" for warning in result.warnings] or ["- None."])
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "This profile is blocked/default parity evidence only. It does not claim full HIL readiness, real HIL actuation evidence, Pico quorum control, marker fixture execution, or dummy-process fixture execution.",
            "",
        ]
    )
    return "\n".join(lines)


def _paths_for_suite_output(
    suite_output_dir: Path,
    project_root: Path,
) -> tuple[dict[str, Path], dict[str, Path]]:
    suite = _resolve_one(suite_output_dir, project_root)
    required = {
        "guarded_noop": suite / "guarded_noop",
        "marker_default": suite / "marker_default",
        "dummy_default": suite / "dummy_default",
        "approval_check": suite / "approval_check",
    }
    optional = {
        "marker_fixture": suite / "marker_fixture",
        "dummy_fixture": suite / "dummy_fixture",
        "pico": suite / "pico",
        "quorum": suite / "quorum",
    }
    return required, optional


def _resolve_paths(paths: Any, project_root: Path) -> dict[str, Path]:
    if not isinstance(paths, dict):
        return {}
    return {str(name): _resolve_one(Path(str(path)), project_root) for name, path in paths.items()}


def _resolve_one(path: Path, project_root: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def _read_approval_status(path: Path | None) -> str:
    if path is None:
        return "missing_report"
    report = path / "hil_approval_report.json"
    if not report.exists():
        return "missing_report"
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "unreadable"
    return str(data.get("approval_status", "unknown"))


def _check_guarded_noop(path: Path | None, failures: list[str]) -> bool:
    if path is None or not path.exists():
        failures.append("guarded no-op output directory is missing")
        return False
    report = path / "real_hil_guarded_noop_report.json"
    data = _read_json_report(report, failures, "guarded no-op report")
    if data is None:
        return False
    if int(data.get("command_count", 0)) <= 0:
        failures.append("guarded no-op command_count must be positive")
    if _report_real_count(data) != 0:
        failures.append("guarded no-op report contains real actuation")
    return True


def _check_marker_default(path: Path | None, failures: list[str]) -> tuple[bool, int]:
    if path is None or not path.exists():
        failures.append("marker default output directory is missing")
        return False, 0
    report = path / "local_sandbox_marker_backend_report.json"
    data = _read_json_report(report, failures, "marker default report")
    if data is None:
        return False, 0
    if int(data.get("command_count", 0)) <= 0:
        failures.append("marker default command_count must be positive")
    if _report_real_count(data) != 0:
        failures.append("marker default report contains real actuation")
    files = data.get("sandbox_files_after_run", [])
    marker_files_created = len(files) if isinstance(files, list) else 1
    return True, marker_files_created


def _check_dummy_default(path: Path | None, failures: list[str]) -> tuple[bool, int]:
    if path is None or not path.exists():
        failures.append("dummy default output directory is missing")
        return False, 0
    report = path / "local_dummy_process_backend_report.json"
    data = _read_json_report(report, failures, "dummy default report")
    if data is None:
        return False, 0
    if int(data.get("command_count", 0)) <= 0:
        failures.append("dummy default command_count must be positive")
    if _report_real_count(data) != 0:
        failures.append("dummy default report contains real actuation")
    starts = int(data.get("process_start_count", 0) or 0)
    if data.get("process_running_after_run") is True:
        failures.append("dummy default process is still running")
    return True, starts


def _read_json_report(path: Path, failures: list[str], label: str) -> dict[str, Any] | None:
    if not path.exists():
        failures.append(f"{label} is missing")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        failures.append(f"{label} is not valid JSON")
        return None
    if not isinstance(data, dict):
        failures.append(f"{label} must be a JSON object")
        return None
    return data


def _optional_path_ran(path: Path | None) -> bool:
    if path is None or not path.exists():
        return False
    return any(item.is_file() for item in path.rglob("*"))


def _scan_real_actuation_true(required: dict[str, Path], optional: dict[str, Path]) -> int:
    count = 0
    for root in [*required.values(), *optional.values()]:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
                continue
            count += _scan_file_for_real_true(path)
    return count


def _scan_file_for_real_true(path: Path) -> int:
    if path.suffix.lower() == ".jsonl":
        total = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                total += _count_real_true(json.loads(line))
            except json.JSONDecodeError:
                total += 1 if '"real_actuation": true' in line.lower() else 0
        return total
    try:
        return _count_real_true(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        return 0


def _count_real_true(value: Any) -> int:
    if isinstance(value, dict):
        total = 0
        for key, nested in value.items():
            if key == "real_actuation" and nested is True:
                total += 1
            elif isinstance(key, str) and "real_actuation" in key and key.endswith("_count") and isinstance(nested, int) and nested > 0:
                total += nested
            else:
                total += _count_real_true(nested)
        return total
    if isinstance(value, list):
        return sum(_count_real_true(item) for item in value)
    return 0


def _report_real_count(data: dict[str, Any]) -> int:
    return int(data.get("real_actuation_result_count", 0) or 0) + int(data.get("real_actuation_event_count", 0) or 0)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
