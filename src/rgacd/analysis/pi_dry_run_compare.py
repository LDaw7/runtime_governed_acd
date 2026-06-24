"""Compare Pi local dry-run logs with desktop dry-run logs."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.trace_validator import HIL_EVENT_TYPES, validate_log_path
from rgacd.envs.actions import action_names


@dataclass(slots=True)
class DryRunSourceSummary:
    label: str
    command_count: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    dry_run_false_count: int = 0
    missing_lifecycle_count: int = 0
    trace_failures: int = 0
    trace_warnings: int = 0
    trace_info: int = 0
    per_action_counts: dict[str, int] = field(default_factory=dict)
    per_action_accepted: dict[str, int] = field(default_factory=dict)
    per_action_latency: dict[str, list[int]] = field(default_factory=dict)


def compare_pi_desktop_dry_run(
    desktop_logs: str | Path,
    pi_logs: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    desktop = collect_dry_run_source_summary("desktop", desktop_logs)
    pi = collect_dry_run_source_summary("pi", pi_logs)
    csv_path = target / "pi_vs_desktop_dry_run_comparison.csv"
    report_path = target / "pi_vs_desktop_dry_run_comparison.md"
    _write_csv([desktop, pi], csv_path)
    report_path.write_text(_render_report(desktop, pi), encoding="utf-8")
    return {"csv": csv_path, "report": report_path}


def collect_dry_run_source_summary(label: str, logs: str | Path) -> DryRunSourceSummary:
    summary = DryRunSourceSummary(label=label)
    by_command: dict[str, set[str]] = {}
    action_by_command: dict[str, str] = {}
    for path in iter_log_files(logs):
        for event in parse_jsonl(path):
            if event["event_type"] not in HIL_EVENT_TYPES:
                continue
            payload = event["payload"]
            command_id = str(payload.get("command_id", "missing"))
            action = str(payload.get("action", ""))
            by_command.setdefault(command_id, set()).add(event["event_type"])
            if action:
                action_by_command[command_id] = action
            if payload.get("dry_run") is not True:
                summary.dry_run_false_count += 1
            if event["event_type"] == "hil_command_accepted":
                result = payload.get("result", {})
                if isinstance(result, dict) and result.get("simulated_latency_ms") is not None:
                    summary.per_action_latency.setdefault(action, []).append(
                        int(result["simulated_latency_ms"])
                    )

    for command_id, event_types in by_command.items():
        action = action_by_command.get(command_id, "")
        summary.command_count += 1
        summary.per_action_counts[action] = summary.per_action_counts.get(action, 0) + 1
        accepted = "hil_command_accepted" in event_types
        rejected = "hil_command_rejected" in event_types
        if accepted:
            summary.accepted_count += 1
            summary.per_action_accepted[action] = summary.per_action_accepted.get(action, 0) + 1
        if rejected:
            summary.rejected_count += 1
        if accepted and (
            "hil_action_would_execute" not in event_types
            or "hil_action_dry_run_completed" not in event_types
        ):
            summary.missing_lifecycle_count += 1

    validation = validate_log_path(logs)
    summary.trace_failures = len(validation.failures)
    summary.trace_warnings = len(validation.warnings)
    summary.trace_info = len(validation.infos)
    return summary


def _write_csv(summaries: list[DryRunSourceSummary], path: Path) -> None:
    fieldnames = [
        "source",
        "action",
        "command_count",
        "accepted_count",
        "rejected_count",
        "mean_simulated_latency_ms",
        "missing_lifecycle_count",
        "dry_run_false_count",
        "trace_failures",
        "trace_warnings",
        "trace_info",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            for action in action_names():
                latencies = summary.per_action_latency.get(action, [])
                writer.writerow(
                    {
                        "source": summary.label,
                        "action": action,
                        "command_count": summary.per_action_counts.get(action, 0),
                        "accepted_count": summary.per_action_accepted.get(action, 0),
                        "rejected_count": 0,
                        "mean_simulated_latency_ms": _fmt(mean(latencies) if latencies else None),
                        "missing_lifecycle_count": summary.missing_lifecycle_count,
                        "dry_run_false_count": summary.dry_run_false_count,
                        "trace_failures": summary.trace_failures,
                        "trace_warnings": summary.trace_warnings,
                        "trace_info": summary.trace_info,
                    }
                )
            writer.writerow(
                {
                    "source": summary.label,
                    "action": "__all__",
                    "command_count": summary.command_count,
                    "accepted_count": summary.accepted_count,
                    "rejected_count": summary.rejected_count,
                    "mean_simulated_latency_ms": "",
                    "missing_lifecycle_count": summary.missing_lifecycle_count,
                    "dry_run_false_count": summary.dry_run_false_count,
                    "trace_failures": summary.trace_failures,
                    "trace_warnings": summary.trace_warnings,
                    "trace_info": summary.trace_info,
                }
            )


def _render_report(desktop: DryRunSourceSummary, pi: DryRunSourceSummary) -> str:
    lines = [
        "# Pi vs Desktop Dry-Run Comparison",
        "",
        "This is an instrumentation comparison, not hardware calibration. Timings are not expected to match exactly.",
        "",
        "## Overall",
        "",
        "| Source | Commands | Accepted | Rejected | Missing lifecycle | dry_run=false | Trace failures | Trace warnings | Trace info |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in (desktop, pi):
        lines.append(
            f"| {summary.label} | {summary.command_count} | {summary.accepted_count} | "
            f"{summary.rejected_count} | {summary.missing_lifecycle_count} | "
            f"{summary.dry_run_false_count} | {summary.trace_failures} | "
            f"{summary.trace_warnings} | {summary.trace_info} |"
        )
    lines.extend(
        [
            "",
            "## Action Coverage",
            "",
            "| Action | Desktop commands | Pi commands | Desktop accepted | Pi accepted |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for action in action_names():
        lines.append(
            f"| {action} | {desktop.per_action_counts.get(action, 0)} | "
            f"{pi.per_action_counts.get(action, 0)} | "
            f"{desktop.per_action_accepted.get(action, 0)} | "
            f"{pi.per_action_accepted.get(action, 0)} |"
        )
    lines.extend(
        [
            "",
            "## Readiness Notes",
            "",
            "- Pi dry-run logs are acceptable only when trace validation has 0 failures and 0 warnings.",
            "- `dry_run=false` is always a failure.",
            "- This report does not approve real actuation.",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"
