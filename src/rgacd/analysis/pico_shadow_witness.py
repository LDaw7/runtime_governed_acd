"""Analyse Pico shadow witness logs from dry-run experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.trace_validator import PICO_SHADOW_EVENT_TYPES, validate_log_path


@dataclass(slots=True)
class ShadowGroup:
    key: tuple[str, str]
    queries: int = 0
    quorum_2_pass: int = 0
    quorum_2_fail: int = 0
    quorum_3_pass: int = 0
    quorum_3_fail: int = 0
    safe_votes: int = 0
    unsafe_votes: int = 0
    timeouts: int = 0
    parse_failures: int = 0


@dataclass(slots=True)
class ShadowSummary:
    total_queries: int = 0
    completed_queries: int = 0
    vote_count: int = 0
    timeout_count: int = 0
    safe_count: int = 0
    unsafe_count: int = 0
    parse_failures: int = 0
    quorum_2_pass: int = 0
    quorum_2_fail: int = 0
    quorum_3_pass: int = 0
    quorum_3_fail: int = 0
    affected_action_events: int = 0
    shield_dependency_events: int = 0
    quorum_used_events: int = 0
    dry_run_false: int = 0
    latencies_by_role: dict[str, list[float]] = field(default_factory=dict)
    by_action: dict[tuple[str, str], ShadowGroup] = field(default_factory=dict)
    by_shield: dict[tuple[str, str], ShadowGroup] = field(default_factory=dict)
    by_profile: dict[tuple[str, str], ShadowGroup] = field(default_factory=dict)


def analyse_pico_shadow_witness_logs(
    logs: str | Path, output_dir: str | Path | None = None
) -> dict[str, Path]:
    target = Path(output_dir) if output_dir else Path(logs).parent
    target.mkdir(parents=True, exist_ok=True)
    summary = collect_shadow_summary(logs)
    csv_path = target / "pico_shadow_witness.csv"
    report_path = target / "pico_shadow_witness_report.md"
    _write_csv(csv_path, summary)
    report_path.write_text(_render_report(summary, logs), encoding="utf-8")
    return {"csv": csv_path, "report": report_path}


def collect_shadow_summary(logs: str | Path) -> ShadowSummary:
    summary = ShadowSummary()
    query_metadata: dict[str, dict[str, Any]] = {}
    for path in iter_log_files(logs):
        for event in parse_jsonl(path):
            if event["event_type"] not in PICO_SHADOW_EVENT_TYPES:
                continue
            payload = event["payload"]
            if payload.get("dry_run") is not True:
                summary.dry_run_false += 1
            if payload.get("affects_action") is True or payload.get("final_action_changed") is True:
                summary.affected_action_events += 1
            if payload.get("shield_dependency") is True:
                summary.shield_dependency_events += 1
            if payload.get("quorum_used_for_decision") is not False:
                summary.quorum_used_events += 1
            query_id = str(payload.get("shadow_query_id") or payload.get("query_id") or "")
            if event["event_type"] == "pico_shadow_query_started":
                summary.total_queries += 1
                query_metadata[query_id] = dict(payload.get("metadata", {}))
                query_metadata[query_id]["action"] = payload.get("action")
            elif event["event_type"] == "pico_shadow_query_completed":
                summary.completed_queries += 1
            elif event["event_type"] == "pico_shadow_vote_received":
                summary.vote_count += 1
                status = str(payload.get("status", "")).upper()
                parse_ok = bool(payload.get("parse_ok", status in {"SAFE", "UNSAFE"}))
                profile = str(payload.get("fault_profile") or "none")
                profile_group = summary.by_profile.setdefault(
                    ("fault_profile", profile), ShadowGroup(("fault_profile", profile))
                )
                profile_group.queries += 1
                if parse_ok and status == "SAFE":
                    summary.safe_count += 1
                    profile_group.safe_votes += 1
                elif parse_ok and status == "UNSAFE":
                    summary.unsafe_count += 1
                    profile_group.unsafe_votes += 1
                else:
                    summary.parse_failures += 1
                    profile_group.parse_failures += 1
                role = str(payload.get("role") or "unknown")
                latency = payload.get("latency_ms")
                if isinstance(latency, (int, float)):
                    summary.latencies_by_role.setdefault(role, []).append(float(latency))
            elif event["event_type"] == "pico_shadow_vote_timeout":
                summary.timeout_count += 1
                profile = str(payload.get("fault_profile") or "timeout")
                profile_group = summary.by_profile.setdefault(
                    ("fault_profile", profile), ShadowGroup(("fault_profile", profile))
                )
                profile_group.queries += 1
                profile_group.timeouts += 1
            elif event["event_type"] == "pico_shadow_quorum_computed":
                metadata = query_metadata.get(query_id, {})
                action = str(payload.get("action") or metadata.get("action") or "unknown")
                shield = str(metadata.get("shield_variant") or "unknown")
                _apply_quorum(summary, summary.by_action, ("action", action), payload)
                _apply_quorum(summary, summary.by_shield, ("shield_variant", shield), payload)
    return summary


def _apply_quorum(
    summary: ShadowSummary,
    groups: dict[tuple[str, str], ShadowGroup],
    key: tuple[str, str],
    payload: dict[str, Any],
) -> None:
    group = groups.setdefault(key, ShadowGroup(key=key))
    group.queries += 1
    safe = int(payload.get("safe_count", 0))
    unsafe = int(payload.get("unsafe_count", 0))
    timeouts = int(payload.get("timeouts", 0))
    group.safe_votes += safe
    group.unsafe_votes += unsafe
    group.timeouts += timeouts
    group.parse_failures += int(payload.get("parse_failures", 0))
    if payload.get("quorum_2_of_3_core_pass"):
        group.quorum_2_pass += 1
    else:
        group.quorum_2_fail += 1
    if payload.get("quorum_3_of_4_pass"):
        group.quorum_3_pass += 1
    else:
        group.quorum_3_fail += 1
    if key[0] == "action":
        if payload.get("quorum_2_of_3_core_pass"):
            summary.quorum_2_pass += 1
        else:
            summary.quorum_2_fail += 1
        if payload.get("quorum_3_of_4_pass"):
            summary.quorum_3_pass += 1
        else:
            summary.quorum_3_fail += 1


def _write_csv(path: Path, summary: ShadowSummary) -> None:
    fieldnames = [
        "group_type",
        "group",
        "queries",
        "safe_votes",
        "unsafe_votes",
        "timeouts",
        "parse_failures",
        "quorum_2_of_3_core_pass",
        "quorum_2_of_3_core_fail",
        "quorum_3_of_4_pass",
        "quorum_3_of_4_fail",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for group in [
            *summary.by_action.values(),
            *summary.by_shield.values(),
            *summary.by_profile.values(),
        ]:
            writer.writerow(
                {
                    "group_type": group.key[0],
                    "group": group.key[1],
                    "queries": group.queries,
                    "safe_votes": group.safe_votes,
                    "unsafe_votes": group.unsafe_votes,
                    "timeouts": group.timeouts,
                    "parse_failures": group.parse_failures,
                    "quorum_2_of_3_core_pass": group.quorum_2_pass,
                    "quorum_2_of_3_core_fail": group.quorum_2_fail,
                    "quorum_3_of_4_pass": group.quorum_3_pass,
                    "quorum_3_of_4_fail": group.quorum_3_fail,
                }
            )


def _render_report(summary: ShadowSummary, logs: str | Path) -> str:
    validation = validate_log_path(logs)
    lines = [
        "# Pico Shadow Witness Report",
        "",
        "Pico votes were shadow-only and did not affect actions.",
        "",
        f"Logs: `{logs}`",
        "",
        "## Summary",
        "",
        f"- Total shadow queries: {summary.total_queries}",
        f"- Query completion count: {summary.completed_queries}",
        f"- Vote count: {summary.vote_count}",
        f"- Timeout count: {summary.timeout_count}",
        f"- SAFE votes: {summary.safe_count}",
        f"- UNSAFE votes: {summary.unsafe_count}",
        f"- Parse failures: {summary.parse_failures}",
        f"- 2-of-3 core quorum pass/fail: {summary.quorum_2_pass}/{summary.quorum_2_fail}",
        f"- 3-of-4 quorum pass/fail: {summary.quorum_3_pass}/{summary.quorum_3_fail}",
        f"- dry_run=false failures: {summary.dry_run_false}",
        f"- Events affecting actions: {summary.affected_action_events}",
        f"- Shield dependency events: {summary.shield_dependency_events}",
        f"- Quorum used for decision events: {summary.quorum_used_events}",
        f"- Trace validation: {len(validation.failures)} failures / {len(validation.warnings)} warnings / {len(validation.infos)} info",
        "",
        "## Per-Profile Counts",
        "",
    ]
    lines.extend(_render_group_table(summary.by_profile))
    lines.extend(
        [
            "",
        "## Per-Witness Latency",
        "",
        "| Role | Vote count | Mean latency ms |",
        "| --- | ---: | ---: |",
        ]
    )
    for role in sorted(summary.latencies_by_role):
        values = summary.latencies_by_role[role]
        lines.append(f"| {role} | {len(values)} | {_fmt(mean(values))} |")
    lines.extend(["", "## Per-Action Quorum Behaviour", ""])
    lines.extend(_render_group_table(summary.by_action))
    lines.extend(["", "## Per-Shield Variant Quorum Behaviour", ""])
    lines.extend(_render_group_table(summary.by_shield))
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- Shadow witness observations are logging-only telemetry.",
            "- No Pico vote is fed into shield decisions.",
            "- No final action is modified by Pico witness results.",
            "- Real actuation remains blocked.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_group_table(groups: dict[tuple[str, str], ShadowGroup]) -> list[str]:
    lines = [
        "| Group | Queries | SAFE | UNSAFE | Timeouts | Parse failures | 2-of-3 pass | 2-of-3 fail | 3-of-4 pass | 3-of-4 fail |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in sorted(groups):
        group = groups[key]
        lines.append(
            f"| {group.key[1]} | {group.queries} | {group.safe_votes} | "
            f"{group.unsafe_votes} | {group.timeouts} | {group.parse_failures} | {group.quorum_2_pass} | "
            f"{group.quorum_2_fail} | {group.quorum_3_pass} | {group.quorum_3_fail} |"
        )
    if not groups:
        lines.append("| None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
    return lines


def _fmt(value: float) -> str:
    return f"{value:.3f}"
