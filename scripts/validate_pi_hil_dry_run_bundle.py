"""Validate a copied-back Pi HIL dry-run log bundle on the desktop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.hil_calibration_readiness import analyse_hil_calibration_readiness
from rgacd.analysis.hil_dry_run import analyse_hil_dry_run
from rgacd.analysis.pi_dry_run_compare import collect_dry_run_source_summary
from rgacd.analysis.parse_logs import iter_log_files
from rgacd.analysis.trace_validator import validate_log_path, write_validation_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.bundle_dir)
    result = validate_bundle(args.bundle_dir, output_dir)
    print(f"Wrote {result['json_path']}")
    print(f"Wrote {result['report_path']}")


def validate_bundle(bundle_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    bundle = Path(bundle_dir)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    logs_dir = bundle / "logs"
    log_files = list(iter_log_files(logs_dir)) if logs_dir.exists() else []

    if not log_files:
        summary = {
            "acceptable_as_pi_dry_run_instrumentation_evidence": False,
            "bundle_dir": str(bundle),
            "log_file_count": 0,
            "command_count": 0,
            "accepted_count": 0,
            "rejected_count": 0,
            "failures": ["missing_logs"],
        }
        return _write_outputs(summary, target)

    dry_run_paths = analyse_hil_dry_run(logs_dir, target)
    calibration_paths = analyse_hil_calibration_readiness(logs_dir, target)
    validation = validate_log_path(logs_dir)
    write_validation_outputs(validation, target)
    source_summary = collect_dry_run_source_summary("pi", logs_dir)
    consistency = _summary_consistency(bundle, source_summary)
    failures = []
    if validation.failures or validation.warnings:
        failures.append("trace_validation_not_clean")
    if source_summary.dry_run_false_count:
        failures.append("dry_run_false")
    if source_summary.missing_lifecycle_count:
        failures.append("missing_lifecycle")
    if not consistency["passed"]:
        failures.append("summary_mismatch")

    summary = {
        "acceptable_as_pi_dry_run_instrumentation_evidence": not failures,
        "bundle_dir": str(bundle),
        "log_file_count": len(log_files),
        "command_count": source_summary.command_count,
        "accepted_count": source_summary.accepted_count,
        "rejected_count": source_summary.rejected_count,
        "trace_validation": {
            "checked_files": validation.checked_files,
            "checked_episodes": validation.checked_episodes,
            "failure_count": len(validation.failures),
            "warning_count": len(validation.warnings),
            "info_count": len(validation.infos),
        },
        "calibration_readiness_verdict": calibration_paths["verdict"],
        "missing_fields_note": "Standalone Pi dry-run logs may not include simulator decision/action joins unless run inside an experiment trace.",
        "dry_run_false_count": source_summary.dry_run_false_count,
        "missing_lifecycle_count": source_summary.missing_lifecycle_count,
        "summary_consistency": consistency,
        "analysis_outputs": {
            "hil_dry_run_csv": str(dry_run_paths["csv"]),
            "hil_dry_run_report": str(dry_run_paths["report"]),
            "calibration_csv": str(calibration_paths["csv"]),
            "calibration_report": str(calibration_paths["report"]),
        },
        "failures": failures,
    }
    return _write_outputs(summary, target)


def _summary_consistency(bundle: Path, source_summary: Any) -> dict[str, Any]:
    summary_path = bundle / "pi_hil_dry_run_summary.json"
    if not summary_path.exists():
        return {"passed": False, "reason": "missing_pi_hil_dry_run_summary.json"}
    expected = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = {
        "command_count": expected.get("command_count") == source_summary.command_count,
        "accepted_count": expected.get("accepted_count") == source_summary.accepted_count,
        "rejected_count": expected.get("rejected_count") == source_summary.rejected_count,
        "no_real_commands_executed": expected.get("no_real_commands_executed") is True,
        "dry_run_only": expected.get("dry_run_only") is True,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _write_outputs(summary: dict[str, Any], target: Path) -> dict[str, Any]:
    json_path = target / "pi_hil_bundle_validation.json"
    report_path = target / "pi_hil_bundle_validation.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_render_report(summary), encoding="utf-8")
    return {"json_path": json_path, "report_path": report_path, **summary}


def _render_report(summary: dict[str, Any]) -> str:
    trace = summary.get("trace_validation", {})
    lines = [
        "# Pi HIL Dry-Run Bundle Validation",
        "",
        f"Bundle directory: `{summary['bundle_dir']}`",
        f"Acceptable as Pi dry-run instrumentation evidence: {summary['acceptable_as_pi_dry_run_instrumentation_evidence']}",
        f"Log file count: {summary['log_file_count']}",
        f"Command count: {summary['command_count']}",
        f"Accepted count: {summary['accepted_count']}",
        f"Rejected count: {summary['rejected_count']}",
        f"Trace validation: {trace.get('failure_count', 'n/a')} failures / {trace.get('warning_count', 'n/a')} warnings / {trace.get('info_count', 'n/a')} info",
        f"Calibration-readiness verdict: `{summary.get('calibration_readiness_verdict', 'not run')}`",
        f"dry_run=false failures: {summary.get('dry_run_false_count', 0)}",
        f"Missing lifecycle events: {summary.get('missing_lifecycle_count', 0)}",
        "",
        "## Failures",
        "",
    ]
    failures = summary.get("failures", [])
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This validates dry-run instrumentation only.",
            "- It does not approve real actuation.",
            "- Standalone Pi dry-run logs may report missing simulator join fields in calibration-readiness analysis.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
