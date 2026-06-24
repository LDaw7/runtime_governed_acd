"""Analyse Pico witness dry-run discovery/query logs."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.trace_validator import PICO_EVENT_TYPES, validate_log_path


@dataclass(slots=True)
class PicoRoleSummary:
    role: str
    expected: bool = False
    discovered: bool = False
    node_ids: set[str] = field(default_factory=set)
    identity_timeouts: int = 0
    vote_responses: int = 0
    vote_timeouts: int = 0
    safe_votes: int = 0
    unsafe_votes: int = 0
    parse_failures: int = 0
    dry_run_false: int = 0
    latencies_ms: list[float] = field(default_factory=list)


def analyse_pico_witness_logs(logs: str | Path, output_dir: str | Path | None = None) -> dict[str, Path]:
    target = Path(output_dir) if output_dir else Path(logs).parent
    target.mkdir(parents=True, exist_ok=True)
    summaries, totals = collect_pico_witness_summary(logs)
    csv_path = target / "pico_witness_analysis.csv"
    report_path = target / "pico_witness_analysis.md"
    _write_csv(csv_path, summaries)
    report_path.write_text(_render_report(summaries, totals, logs), encoding="utf-8")
    return {"csv": csv_path, "report": report_path}


def collect_pico_witness_summary(logs: str | Path) -> tuple[dict[str, PicoRoleSummary], dict[str, Any]]:
    role_summaries: dict[str, PicoRoleSummary] = {}
    expected_roles: set[str] = set()
    events_seen = 0
    dry_run_false = 0
    parse_failures = 0

    for path in iter_log_files(logs):
        for event in parse_jsonl(path):
            if event["event_type"] not in PICO_EVENT_TYPES:
                continue
            events_seen += 1
            payload = event["payload"]
            if payload.get("dry_run") is not True:
                dry_run_false += 1
            if event["event_type"] == "pico_discovery_started":
                for role in payload.get("expected_witnesses", []):
                    summary = _summary_for(role_summaries, str(role))
                    summary.expected = True
                    expected_roles.add(str(role))
                continue
            if event["event_type"] == "pico_discovery_completed":
                continue

            role = str(payload.get("role") or "unknown")
            summary = _summary_for(role_summaries, role)
            if role in expected_roles:
                summary.expected = True
            if payload.get("dry_run") is not True:
                summary.dry_run_false += 1
            latency = payload.get("latency_ms")
            if isinstance(latency, (int, float)):
                summary.latencies_ms.append(float(latency))

            if event["event_type"] == "pico_identity_received":
                summary.discovered = True
                node_id = payload.get("node_id")
                if node_id:
                    summary.node_ids.add(str(node_id))
                if not payload.get("raw_line"):
                    summary.parse_failures += 1
                    parse_failures += 1
            elif event["event_type"] == "pico_identity_timeout":
                summary.identity_timeouts += 1
            elif event["event_type"] == "pico_vote_received":
                summary.vote_responses += 1
                status = str(payload.get("status", "")).upper()
                if status == "SAFE":
                    summary.safe_votes += 1
                elif status == "UNSAFE":
                    summary.unsafe_votes += 1
                else:
                    summary.parse_failures += 1
                    parse_failures += 1
                if not payload.get("raw_line"):
                    summary.parse_failures += 1
                    parse_failures += 1
                node_id = payload.get("node_id")
                if node_id:
                    summary.node_ids.add(str(node_id))
            elif event["event_type"] == "pico_vote_timeout":
                summary.vote_timeouts += 1

    validation = validate_log_path(logs)
    totals = {
        "events_seen": events_seen,
        "expected_roles": sorted(expected_roles),
        "expected_count": len(expected_roles),
        "discovered_count": sum(1 for role in expected_roles if role_summaries.get(role, PicoRoleSummary(role)).discovered),
        "missing_roles": sorted(role for role in expected_roles if not role_summaries.get(role, PicoRoleSummary(role)).discovered),
        "safe_votes": sum(summary.safe_votes for summary in role_summaries.values()),
        "unsafe_votes": sum(summary.unsafe_votes for summary in role_summaries.values()),
        "timeouts": sum(summary.identity_timeouts + summary.vote_timeouts for summary in role_summaries.values()),
        "dry_run_false": dry_run_false,
        "parse_failures": parse_failures,
        "trace_failures": len(validation.failures),
        "trace_warnings": len(validation.warnings),
        "trace_info": len(validation.infos),
    }
    return role_summaries, totals


def _summary_for(summaries: dict[str, PicoRoleSummary], role: str) -> PicoRoleSummary:
    if role not in summaries:
        summaries[role] = PicoRoleSummary(role=role)
    return summaries[role]


def _write_csv(path: Path, summaries: dict[str, PicoRoleSummary]) -> None:
    fieldnames = [
        "role",
        "expected",
        "discovered",
        "node_ids",
        "identity_timeouts",
        "vote_responses",
        "vote_timeouts",
        "safe_votes",
        "unsafe_votes",
        "mean_latency_ms",
        "dry_run_false",
        "raw_parse_failures",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for role in sorted(summaries):
            summary = summaries[role]
            writer.writerow(
                {
                    "role": summary.role,
                    "expected": int(summary.expected),
                    "discovered": int(summary.discovered),
                    "node_ids": ";".join(sorted(summary.node_ids)),
                    "identity_timeouts": summary.identity_timeouts,
                    "vote_responses": summary.vote_responses,
                    "vote_timeouts": summary.vote_timeouts,
                    "safe_votes": summary.safe_votes,
                    "unsafe_votes": summary.unsafe_votes,
                    "mean_latency_ms": _fmt(_mean(summary.latencies_ms)),
                    "dry_run_false": summary.dry_run_false,
                    "raw_parse_failures": summary.parse_failures,
                }
            )


def _render_report(
    summaries: dict[str, PicoRoleSummary], totals: dict[str, Any], logs: str | Path
) -> str:
    lines = [
        "# Pico Witness Dry-Run Analysis",
        "",
        f"Logs: `{logs}`",
        "",
        "## Summary",
        "",
        f"- Expected witnesses: {totals['expected_count']}",
        f"- Discovered witnesses: {totals['discovered_count']}",
        f"- Missing witnesses: {', '.join(totals['missing_roles']) if totals['missing_roles'] else 'None'}",
        f"- SAFE votes: {totals['safe_votes']}",
        f"- UNSAFE votes: {totals['unsafe_votes']}",
        f"- Timeout count: {totals['timeouts']}",
        f"- dry_run=false failures: {totals['dry_run_false']}",
        f"- Raw parse failures: {totals['parse_failures']}",
        f"- Trace validation: {totals['trace_failures']} failures / {totals['trace_warnings']} warnings / {totals['trace_info']} info",
        "",
        "## Per-Role Counts",
        "",
        "| Role | Expected | Discovered | Node IDs | Responses | SAFE | UNSAFE | Timeouts | Mean latency ms | dry_run=false | Parse failures |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role in sorted(summaries):
        summary = summaries[role]
        lines.append(
            f"| {summary.role} | {summary.expected} | {summary.discovered} | "
            f"{'; '.join(sorted(summary.node_ids)) or '-'} | {summary.vote_responses} | "
            f"{summary.safe_votes} | {summary.unsafe_votes} | "
            f"{summary.identity_timeouts + summary.vote_timeouts} | "
            f"{_fmt(_mean(summary.latencies_ms))} | {summary.dry_run_false} | "
            f"{summary.parse_failures} |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- Pico witness votes are analysed as dry-run serial telemetry only.",
            "- No Pico event is evidence of real actuation or shield decision dependency.",
            "",
        ]
    )
    return "\n".join(lines)


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"
