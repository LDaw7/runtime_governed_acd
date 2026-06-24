"""Analysis helpers for HIL dry-run logs."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl


@dataclass(slots=True)
class HILDryRunCommandSummary:
    command_id: str
    run_id: str = ""
    action: str = ""
    target: str = ""
    accepted: bool = False
    rejected: bool = False
    completed: bool = False
    would_execute: bool = False
    dry_run_false: bool = False
    simulated_latency_ms: int | None = None
    issues: list[str] = field(default_factory=list)


def analyse_hil_dry_run(logs: str | Path, output_dir: str | Path | None = None) -> dict[str, Path]:
    log_path = Path(logs)
    target = Path(output_dir) if output_dir else (log_path.parent if log_path.is_dir() else log_path.parent)
    target.mkdir(parents=True, exist_ok=True)
    summaries = _collect_command_summaries(log_path)
    csv_path = target / "hil_dry_run_analysis.csv"
    report_path = target / "hil_dry_run_analysis.md"
    _write_csv(summaries, csv_path)
    report_path.write_text(_render_report(summaries), encoding="utf-8")
    return {"csv": csv_path, "report": report_path}


def _collect_command_summaries(log_path: Path) -> list[HILDryRunCommandSummary]:
    by_command: dict[str, HILDryRunCommandSummary] = {}
    event_times: dict[str, list[datetime]] = {}
    for path in iter_log_files(log_path):
        for event in parse_jsonl(path):
            if not event["event_type"].startswith("hil_"):
                continue
            payload = event["payload"]
            command_id = str(payload.get("command_id", "missing"))
            summary = by_command.setdefault(command_id, HILDryRunCommandSummary(command_id=command_id))
            summary.run_id = payload.get("run_id", summary.run_id)
            summary.action = payload.get("action", summary.action)
            summary.target = payload.get("target", summary.target)
            if payload.get("dry_run") is not True:
                summary.dry_run_false = True
                summary.issues.append("dry_run_false")
            event_times.setdefault(command_id, []).append(_parse_timestamp(event["timestamp"]))
            if event["event_type"] == "hil_command_accepted":
                summary.accepted = True
                result = payload.get("result", {})
                if result.get("simulated_latency_ms") is not None:
                    summary.simulated_latency_ms = int(result["simulated_latency_ms"])
            elif event["event_type"] == "hil_command_rejected":
                summary.rejected = True
                safety = payload.get("safety", {})
                for reason in safety.get("reasons", []):
                    summary.issues.append(f"target_validation:{reason}")
            elif event["event_type"] == "hil_action_would_execute":
                summary.would_execute = True
            elif event["event_type"] == "hil_action_dry_run_completed":
                summary.completed = True
                result = payload.get("result", {})
                if result.get("simulated_latency_ms") is not None:
                    summary.simulated_latency_ms = int(result["simulated_latency_ms"])

    for command_id, summary in by_command.items():
        if summary.accepted and not summary.completed:
            summary.issues.append("missing_completion")
        if summary.accepted and not summary.would_execute:
            summary.issues.append("missing_would_execute")
        if summary.rejected and summary.would_execute:
            summary.issues.append("rejected_would_execute")
        timestamps = event_times.get(command_id, [])
        if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
            summary.issues.append("non_monotonic_timestamp")
    return sorted(by_command.values(), key=lambda summary: summary.command_id)


def _write_csv(summaries: list[HILDryRunCommandSummary], path: Path) -> None:
    fieldnames = [
        "command_id",
        "run_id",
        "action",
        "target",
        "accepted",
        "rejected",
        "completed",
        "would_execute",
        "dry_run_false",
        "simulated_latency_ms",
        "issues",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    "command_id": summary.command_id,
                    "run_id": summary.run_id,
                    "action": summary.action,
                    "target": summary.target,
                    "accepted": int(summary.accepted),
                    "rejected": int(summary.rejected),
                    "completed": int(summary.completed),
                    "would_execute": int(summary.would_execute),
                    "dry_run_false": int(summary.dry_run_false),
                    "simulated_latency_ms": summary.simulated_latency_ms,
                    "issues": ";".join(summary.issues),
                }
            )


def _render_report(summaries: list[HILDryRunCommandSummary]) -> str:
    accepted = sum(1 for summary in summaries if summary.accepted)
    rejected = sum(1 for summary in summaries if summary.rejected)
    dry_run_false = sum(1 for summary in summaries if summary.dry_run_false)
    missing = sum(1 for summary in summaries if "missing_completion" in summary.issues)
    monotonic = sum(1 for summary in summaries if "non_monotonic_timestamp" in summary.issues)
    latencies = [
        summary.simulated_latency_ms
        for summary in summaries
        if summary.simulated_latency_ms is not None
    ]
    latency_text = "n/a" if not latencies else f"{min(latencies)}-{max(latencies)} ms"
    lines = [
        "# HIL Dry-Run Analysis",
        "",
        f"Command count: {len(summaries)}",
        f"Accepted count: {accepted}",
        f"Rejected count: {rejected}",
        f"Simulated latency range: {latency_text}",
        f"Missing lifecycle events: {missing}",
        f"dry_run=false failures: {dry_run_false}",
        f"Monotonic timestamp issues: {monotonic}",
        "",
        "## Per-Action Summary",
        "",
        "| Action | Commands | Accepted | Rejected | Mean latency ms | Issues |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for action in sorted({summary.action for summary in summaries}):
        rows = [summary for summary in summaries if summary.action == action]
        action_latencies = [
            summary.simulated_latency_ms
            for summary in rows
            if summary.simulated_latency_ms is not None
        ]
        mean_latency = (
            ""
            if not action_latencies
            else f"{sum(action_latencies) / len(action_latencies):.1f}"
        )
        issues = sorted({issue for summary in rows for issue in summary.issues})
        lines.append(
            f"| {action} | {len(rows)} | {sum(1 for row in rows if row.accepted)} | "
            f"{sum(1 for row in rows if row.rejected)} | {mean_latency} | {'; '.join(issues)} |"
        )
    lines.extend(
        [
            "",
            "## Per-Run Summary",
            "",
            "| Run ID | Commands | Accepted | Rejected | dry_run=false | Missing lifecycle |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run_id in sorted({summary.run_id for summary in summaries}):
        rows = [summary for summary in summaries if summary.run_id == run_id]
        lines.append(
            f"| {run_id} | {len(rows)} | {sum(1 for row in rows if row.accepted)} | "
            f"{sum(1 for row in rows if row.rejected)} | {sum(1 for row in rows if row.dry_run_false)} | "
            f"{sum(1 for row in rows if 'missing_completion' in row.issues or 'missing_would_execute' in row.issues)} |"
        )
    lines.extend(
        [
            "",
            "## Safety Note",
            "",
            "This analysis is for dry-run HIL logs only. It does not imply real actuation.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
