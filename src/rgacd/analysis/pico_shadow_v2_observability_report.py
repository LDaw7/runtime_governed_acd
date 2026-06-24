"""Analyse Pico shadow v2 observability logs (host-monotonic, no-device).

Produces the timing / completeness / fault / identity / cleanup / noninterference
report for the shadow v2 schema. Host-monotonic timing and device-reported
latency are reported separately, and hypothetical quorum summaries are labelled
observational-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.trace_validator import (
    PICO_SHADOW_V2_AGGREGATE_EVENT_TYPES,
    PICO_SHADOW_V2_EVENT_TYPES,
    PICO_SHADOW_V2_VOTE_EVENT_TYPES,
    validate_log_path,
)


@dataclass(slots=True)
class ShadowV2Summary:
    started_queries: int = 0
    completed_queries: int = 0
    quorum_events: int = 0
    vote_events: int = 0
    received: int = 0
    timeouts: int = 0
    parse_failures: int = 0
    errors: int = 0
    safe_count: int = 0
    unsafe_count: int = 0
    # Noninterference counters (every value below must stay 0).
    affects_action_events: int = 0
    action_changed_events: int = 0
    shield_dependency_events: int = 0
    quorum_used_events: int = 0
    missing_schema_events: int = 0
    quorum_2_of_3_pass: int = 0
    quorum_3_of_4_pass: int = 0
    host_elapsed_ns_by_role: dict[str, list[int]] = field(default_factory=dict)
    aggregate_host_elapsed_ns: list[int] = field(default_factory=list)
    device_latency_ms_by_role: dict[str, list[int]] = field(default_factory=dict)
    cleanup_status_counts: dict[str, int] = field(default_factory=dict)
    identity_by_role: dict[str, set[tuple[str, str]]] = field(default_factory=dict)

    @property
    def completeness_ratio(self) -> float:
        if not self.started_queries:
            return 0.0
        return self.completed_queries / self.started_queries

    @property
    def identity_conflicts(self) -> list[str]:
        return [role for role, seen in self.identity_by_role.items() if len(seen) > 1]

    @property
    def noninterference_clean(self) -> bool:
        return (
            self.affects_action_events == 0
            and self.action_changed_events == 0
            and self.shield_dependency_events == 0
            and self.quorum_used_events == 0
            and self.missing_schema_events == 0
        )


def analyse_pico_shadow_v2_logs(
    logs: str | Path, output_dir: str | Path | None = None
) -> dict[str, Path]:
    target = Path(output_dir) if output_dir else Path(logs).parent
    target.mkdir(parents=True, exist_ok=True)
    summary = collect_shadow_v2_summary(logs)
    json_path = target / "pico_shadow_v2_observability.json"
    report_path = target / "pico_shadow_v2_observability_report.md"
    json_path.write_text(json.dumps(_summary_to_dict(summary), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_render_report(summary, logs), encoding="utf-8")
    return {"json": json_path, "report": report_path}


def collect_shadow_v2_summary(logs: str | Path) -> ShadowV2Summary:
    summary = ShadowV2Summary()
    for path in iter_log_files(logs):
        for event in parse_jsonl(path):
            event_type = event["event_type"]
            if event_type not in PICO_SHADOW_V2_EVENT_TYPES:
                continue
            payload = event["payload"]

            if payload.get("observability_schema") != "pico_shadow_v2":
                summary.missing_schema_events += 1
            if payload.get("affects_action") is True or payload.get("final_action_changed") is True:
                summary.affects_action_events += 1
            if payload.get("action_unchanged") is not True:
                summary.action_changed_events += 1
            if payload.get("shield_dependency") is not False:
                summary.shield_dependency_events += 1
            if payload.get("quorum_used_for_decision") is not False:
                summary.quorum_used_events += 1

            if event_type == "pico_shadow_v2_query_started":
                summary.started_queries += 1
            elif event_type == "pico_shadow_v2_query_completed":
                summary.completed_queries += 1
                _accumulate_aggregate(summary, payload)
            elif event_type == "pico_shadow_v2_quorum_computed":
                summary.quorum_events += 1
            if event_type in PICO_SHADOW_V2_VOTE_EVENT_TYPES:
                _accumulate_vote(summary, event_type, payload)
    return summary


def _accumulate_vote(summary: ShadowV2Summary, event_type: str, payload: dict[str, Any]) -> None:
    summary.vote_events += 1
    role = str(payload.get("role") or "unknown")
    node_id = str(payload.get("node_id") or "")
    port = str(payload.get("port") or "")
    summary.identity_by_role.setdefault(role, set()).add((node_id, port))

    cleanup_status = str(payload.get("cleanup_status") or "unrecorded")
    summary.cleanup_status_counts[cleanup_status] = summary.cleanup_status_counts.get(cleanup_status, 0) + 1

    timing = payload.get("host_timing")
    if isinstance(timing, dict) and isinstance(timing.get("elapsed_ns"), (int, float)):
        summary.host_elapsed_ns_by_role.setdefault(role, []).append(int(timing["elapsed_ns"]))

    if event_type == "pico_shadow_v2_vote_timeout":
        summary.timeouts += 1
        return
    if payload.get("error"):
        summary.errors += 1
        return
    summary.received += 1
    status = str(payload.get("status") or "").upper()
    parse_ok = bool(payload.get("parse_ok", status in {"SAFE", "UNSAFE"}))
    device_latency = payload.get("device_reported_latency_ms")
    if isinstance(device_latency, (int, float)):
        summary.device_latency_ms_by_role.setdefault(role, []).append(int(device_latency))
    if not parse_ok:
        summary.parse_failures += 1
    elif status == "SAFE":
        summary.safe_count += 1
    elif status == "UNSAFE":
        summary.unsafe_count += 1


def _accumulate_aggregate(summary: ShadowV2Summary, payload: dict[str, Any]) -> None:
    if payload.get("quorum_2_of_3_core_pass"):
        summary.quorum_2_of_3_pass += 1
    if payload.get("quorum_3_of_4_pass"):
        summary.quorum_3_of_4_pass += 1
    timing = payload.get("aggregate_host_timing")
    if isinstance(timing, dict) and isinstance(timing.get("elapsed_ns"), (int, float)):
        summary.aggregate_host_elapsed_ns.append(int(timing["elapsed_ns"]))


def _summary_to_dict(summary: ShadowV2Summary) -> dict[str, Any]:
    return {
        "started_queries": summary.started_queries,
        "completed_queries": summary.completed_queries,
        "completeness_ratio": summary.completeness_ratio,
        "quorum_events": summary.quorum_events,
        "vote_events": summary.vote_events,
        "received": summary.received,
        "timeouts": summary.timeouts,
        "parse_failures": summary.parse_failures,
        "errors": summary.errors,
        "safe_count": summary.safe_count,
        "unsafe_count": summary.unsafe_count,
        "noninterference_clean": summary.noninterference_clean,
        "affects_action_events": summary.affects_action_events,
        "action_changed_events": summary.action_changed_events,
        "shield_dependency_events": summary.shield_dependency_events,
        "quorum_used_events": summary.quorum_used_events,
        "missing_schema_events": summary.missing_schema_events,
        "quorum_2_of_3_core_pass_observational": summary.quorum_2_of_3_pass,
        "quorum_3_of_4_pass_observational": summary.quorum_3_of_4_pass,
        "cleanup_status_counts": dict(sorted(summary.cleanup_status_counts.items())),
        "identity_conflicts": summary.identity_conflicts,
        "identity_by_role": {
            role: sorted(list(seen)) for role, seen in sorted(summary.identity_by_role.items())
        },
        "host_elapsed_ns_by_role": {
            role: _stat_block(values) for role, values in sorted(summary.host_elapsed_ns_by_role.items())
        },
        "aggregate_host_elapsed_ns": _stat_block(summary.aggregate_host_elapsed_ns),
        "device_latency_ms_by_role": {
            role: _stat_block(values) for role, values in sorted(summary.device_latency_ms_by_role.items())
        },
    }


def _stat_block(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "min": 0, "mean": 0.0, "max": 0}
    return {"count": len(values), "min": min(values), "mean": mean(values), "max": max(values)}


def _render_report(summary: ShadowV2Summary, logs: str | Path) -> str:
    validation = validate_log_path(logs)
    noninterference = "CLEAN" if summary.noninterference_clean else "VIOLATION"
    lines = [
        "# Pico Shadow v2 Observability Report",
        "",
        "Host-monotonic, shadow-only witness observability. No Pico vote influenced any action.",
        "",
        f"Logs: `{logs}`",
        "",
        "## Noninterference",
        "",
        f"- Verdict: **{noninterference}**",
        f"- affects_action events: {summary.affects_action_events}",
        f"- action_changed events: {summary.action_changed_events}",
        f"- shield_dependency events: {summary.shield_dependency_events}",
        f"- quorum_used_for_decision events: {summary.quorum_used_events}",
        f"- missing schema-marker events: {summary.missing_schema_events}",
        "",
        "## Query Completeness",
        "",
        f"- Started queries: {summary.started_queries}",
        f"- Completed queries: {summary.completed_queries}",
        f"- Completeness ratio: {summary.completeness_ratio:.3f}",
        f"- Quorum events: {summary.quorum_events}",
        "",
        "## Vote Outcomes",
        "",
        f"- Vote events: {summary.vote_events}",
        f"- Received: {summary.received}",
        f"- SAFE: {summary.safe_count}",
        f"- UNSAFE: {summary.unsafe_count}",
        f"- Timeouts: {summary.timeouts}",
        f"- Parse failures: {summary.parse_failures}",
        f"- Transport errors: {summary.errors}",
        "",
        "## Host-Monotonic Timing (per witness, ns)",
        "",
        "| Role | Count | Min | Mean | Max |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for role, values in sorted(summary.host_elapsed_ns_by_role.items()):
        block = _stat_block(values)
        lines.append(f"| {role} | {block['count']} | {block['min']} | {block['mean']:.1f} | {block['max']} |")
    agg = _stat_block(summary.aggregate_host_elapsed_ns)
    lines.extend(
        [
            "",
            f"Aggregate host elapsed ns - count {agg['count']}, min {agg['min']}, mean {agg['mean']:.1f}, max {agg['max']}.",
            "",
            "## Device-Reported Latency (separately labelled, ms)",
            "",
            "| Role | Count | Min | Mean | Max |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for role, values in sorted(summary.device_latency_ms_by_role.items()):
        block = _stat_block(values)
        lines.append(f"| {role} | {block['count']} | {block['min']} | {block['mean']:.1f} | {block['max']} |")
    lines.extend(["", "## Witness Identity Attribution", "", "| Role | node_id | port |", "| --- | --- | --- |"])
    for role, seen in sorted(summary.identity_by_role.items()):
        for node_id, port in sorted(seen):
            lines.append(f"| {role} | {node_id} | {port} |")
    if summary.identity_conflicts:
        lines.append("")
        lines.append(f"- **Identity conflicts**: {', '.join(summary.identity_conflicts)}")
    lines.extend(["", "## Query-Resource Cleanup", ""])
    for status, count in sorted(summary.cleanup_status_counts.items()):
        lines.append(f"- `{status}`: {count}")
    if not summary.cleanup_status_counts:
        lines.append("- None recorded.")
    lines.extend(
        [
            "",
            "## Observational Quorum (NOT used for any decision)",
            "",
            f"- 2-of-3 core pass (observational): {summary.quorum_2_of_3_pass}",
            f"- 3-of-4 pass (observational): {summary.quorum_3_of_4_pass}",
            "",
            "## Trace Validation",
            "",
            f"- {len(validation.failures)} failures / {len(validation.warnings)} warnings / {len(validation.infos)} info",
            "",
            "## Scope",
            "",
            "- Shadow witness observability only; no Pico vote affects any action, shield decision, or metric.",
            "- Host-monotonic timing measures host-to-witness round trip; it is not actuator timing or calibrated digital-twin latency.",
            "- Device-reported latency is separate telemetry, not host timing.",
            "- Real actuation, Pico quorum control, and real HIL remain out of scope.",
            "",
        ]
    )
    return "\n".join(lines)
