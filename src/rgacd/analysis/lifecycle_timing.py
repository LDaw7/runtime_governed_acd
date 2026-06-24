"""Lifecycle timing analysis for local sandbox backend logs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from rgacd.experiments.config import load_yaml


DEFAULT_BACKENDS: dict[str, dict[str, str]] = {
    "guarded_noop": {
        "log": "results/real_hil_guarded_noop/logs/real_hil_guarded_noop_events.jsonl",
        "report": "results/real_hil_guarded_noop/real_hil_guarded_noop_report.json",
        "trace": "results/real_hil_guarded_noop/trace_validation.json",
    },
    "marker_default": {
        "log": "results/local_sandbox_marker_backend/logs/local_sandbox_marker_backend_events.jsonl",
        "report": "results/local_sandbox_marker_backend/local_sandbox_marker_backend_report.json",
        "trace": "results/local_sandbox_marker_backend/trace_validation.json",
    },
    "marker_fixture": {
        "log": "results/local_sandbox_marker_backend_test_fixture/logs/local_sandbox_marker_backend_events.jsonl",
        "report": "results/local_sandbox_marker_backend_test_fixture/local_sandbox_marker_backend_report.json",
        "trace": "results/local_sandbox_marker_backend_test_fixture/trace_validation.json",
    },
    "dummy_default": {
        "log": "results/local_dummy_process_backend/logs/local_dummy_process_backend_events.jsonl",
        "report": "results/local_dummy_process_backend/local_dummy_process_backend_report.json",
        "trace": "results/local_dummy_process_backend/trace_validation.json",
    },
    "dummy_fixture": {
        "log": "results/local_dummy_process_backend_test_fixture/logs/local_dummy_process_backend_events.jsonl",
        "report": "results/local_dummy_process_backend_test_fixture/local_dummy_process_backend_report.json",
        "trace": "results/local_dummy_process_backend_test_fixture/trace_validation.json",
    },
}

DEFAULT_SUMMARY_TYPE = "desktop_local_sandbox_lifecycle_timing"
DEFAULT_CLAIM_BOUNDARY = (
    "desktop/local sandbox timing evidence only; no Pi evidence and no real HIL actuation evidence"
)

BLOCKED_EVENT_TYPES = {
    "real_hil_guard_blocked",
    "local_sandbox_marker_blocked",
    "local_dummy_process_blocked",
}

TERMINAL_EVENT_TYPES = {
    *BLOCKED_EVENT_TYPES,
    "action_completed_noop_lifecycle_only",
    "local_sandbox_marker_completed",
    "local_sandbox_marker_failed",
    "local_dummy_process_started",
    "local_dummy_process_start_failed",
    "local_dummy_process_verify_running",
    "local_dummy_process_stopped",
    "local_dummy_process_stop_failed",
    "local_dummy_process_cleanup_completed",
    "local_dummy_process_orphan_detected",
    "local_dummy_process_guard_violation",
}

FAILURE_EVENT_MARKERS = ("failed", "failure", "guard_violation")
REQUIRED_PAYLOAD_FIELDS = ("command_id", "real_actuation", "shield_dependency", "pico_dependency")


@dataclass(slots=True)
class CommandTiming:
    backend: str
    command_id: str
    action: str
    event_count: int
    first_event_type: str
    last_event_type: str
    started_at: str | None
    completed_at: str | None
    duration_ms: float | None
    duration_status: str
    timestamp_source: str
    event_deltas_ms: list[float]
    completed: bool
    blocked: bool
    local_sandbox_action_count: int
    real_actuation_true_count: int
    unsafe_dependency_count: int
    missing_required_field_count: int
    event_types: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "command_id": self.command_id,
            "action": self.action,
            "event_count": self.event_count,
            "first_event_type": self.first_event_type,
            "last_event_type": self.last_event_type,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_ms": self.duration_ms,
            "duration_status": self.duration_status,
            "timestamp_source": self.timestamp_source,
            "event_deltas_ms": list(self.event_deltas_ms),
            "completed": self.completed,
            "blocked": self.blocked,
            "local_sandbox_action_count": self.local_sandbox_action_count,
            "real_actuation_true_count": self.real_actuation_true_count,
            "unsafe_dependency_count": self.unsafe_dependency_count,
            "missing_required_field_count": self.missing_required_field_count,
            "event_types": list(self.event_types),
        }


@dataclass(slots=True)
class BackendTimingSummary:
    backend: str
    log_path: str
    report_path: str | None
    trace_path: str | None
    command_count: int
    event_count: int
    completed_command_count: int
    incomplete_command_count: int
    blocked_command_count: int
    local_sandbox_action_count: int
    real_actuation_true_count: int
    failure_event_count: int
    timeout_event_count: int
    orphan_event_count: int
    min_duration_ms: float | None
    mean_duration_ms: float | None
    median_duration_ms: float | None
    p95_duration_ms: float | None
    max_duration_ms: float | None
    per_event_type_counts: dict[str, int]
    missing_required_field_count: int
    unsafe_dependency_count: int
    trace_validation: dict[str, Any]
    timestamp_quality: dict[str, Any]
    special_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "log_path": self.log_path,
            "report_path": self.report_path,
            "trace_path": self.trace_path,
            "command_count": self.command_count,
            "event_count": self.event_count,
            "completed_command_count": self.completed_command_count,
            "incomplete_command_count": self.incomplete_command_count,
            "blocked_command_count": self.blocked_command_count,
            "local_sandbox_action_count": self.local_sandbox_action_count,
            "real_actuation_true_count": self.real_actuation_true_count,
            "failure_event_count": self.failure_event_count,
            "timeout_event_count": self.timeout_event_count,
            "orphan_event_count": self.orphan_event_count,
            "min_duration_ms": self.min_duration_ms,
            "mean_duration_ms": self.mean_duration_ms,
            "median_duration_ms": self.median_duration_ms,
            "p95_duration_ms": self.p95_duration_ms,
            "max_duration_ms": self.max_duration_ms,
            "per_event_type_counts": dict(self.per_event_type_counts),
            "missing_required_field_count": self.missing_required_field_count,
            "unsafe_dependency_count": self.unsafe_dependency_count,
            "trace_validation": dict(self.trace_validation),
            "timestamp_quality": dict(self.timestamp_quality),
            "special_metrics": dict(self.special_metrics),
        }


def read_jsonl_events(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"required lifecycle log missing: {source}")
    events: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {source}:{line_number}") from exc
            events.append(event)
    return events


def group_events_by_command(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        payload = _payload(event)
        command_id = payload.get("command_id")
        if command_id is None:
            continue
        groups.setdefault(str(command_id), []).append(event)
    for command_events in groups.values():
        command_events.sort(key=lambda event: _timestamp_ms(event) if _timestamp_ms(event) is not None else float("inf"))
    return groups


def analyse_backend(
    backend: str,
    log_path: str | Path,
    report_path: str | Path | None = None,
    trace_path: str | Path | None = None,
) -> tuple[BackendTimingSummary, list[CommandTiming]]:
    events = read_jsonl_events(log_path)
    groups = group_events_by_command(events)
    command_rows = [_command_timing(backend, command_id, command_events) for command_id, command_events in groups.items()]
    event_type_counts = Counter(str(event.get("event_type", "")) for event in events)
    durations = [row.duration_ms for row in command_rows if row.duration_ms is not None]
    stats = duration_stats(durations)
    report = _load_json(report_path)
    trace = _read_trace_validation(trace_path)
    special = _special_metrics(backend, command_rows, events, report)
    timestamp_quality = _timestamp_quality(events, command_rows)
    summary = BackendTimingSummary(
        backend=backend,
        log_path=str(log_path),
        report_path=str(report_path) if report_path else None,
        trace_path=str(trace_path) if trace_path else None,
        command_count=len(command_rows),
        event_count=len(events),
        completed_command_count=sum(1 for row in command_rows if row.completed),
        incomplete_command_count=sum(1 for row in command_rows if not row.completed),
        blocked_command_count=sum(1 for row in command_rows if row.blocked),
        local_sandbox_action_count=sum(_payload(event).get("local_sandbox_action") is True for event in events),
        real_actuation_true_count=sum(_has_real_actuation_true(event) for event in events),
        failure_event_count=sum(_is_failure_event(str(event.get("event_type", ""))) for event in events),
        timeout_event_count=sum("timeout" in str(event.get("event_type", "")).lower() for event in events),
        orphan_event_count=sum("orphan" in str(event.get("event_type", "")).lower() for event in events),
        min_duration_ms=stats["min_duration_ms"],
        mean_duration_ms=stats["mean_duration_ms"],
        median_duration_ms=stats["median_duration_ms"],
        p95_duration_ms=stats["p95_duration_ms"],
        max_duration_ms=stats["max_duration_ms"],
        per_event_type_counts=dict(sorted(event_type_counts.items())),
        missing_required_field_count=sum(_missing_required_field_count(event) for event in events),
        unsafe_dependency_count=sum(_has_unsafe_dependency(event) for event in events),
        trace_validation=trace,
        timestamp_quality=timestamp_quality,
        special_metrics=special,
    )
    return summary, command_rows


def analyse_default_lifecycle_logs(backends: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    specs = backends or DEFAULT_BACKENDS
    summary_type = DEFAULT_SUMMARY_TYPE
    claim_boundary = DEFAULT_CLAIM_BOUNDARY
    source_scope = "desktop_local"
    return analyse_lifecycle_logs(
        specs,
        summary_type=summary_type,
        claim_boundary=claim_boundary,
        source_scope=source_scope,
    )


def load_lifecycle_timing_config(config_path: str | Path) -> dict[str, Any]:
    data = load_yaml(config_path)
    if "lifecycle_timing" in data:
        data = dict(data["lifecycle_timing"])
    backends = data.get("backends")
    if not isinstance(backends, dict):
        raise ValueError("lifecycle timing config must define a backends mapping")
    normalized: dict[str, dict[str, str]] = {}
    for backend, spec in backends.items():
        if not isinstance(spec, dict):
            raise ValueError(f"backend {backend!r} spec must be a mapping")
        if "log" not in spec:
            raise ValueError(f"backend {backend!r} must define a log path")
        normalized[str(backend)] = {
            key: str(value)
            for key, value in spec.items()
            if key in {"log", "report", "trace"} and value is not None
        }
    return {
        "summary_type": str(data.get("summary_type", DEFAULT_SUMMARY_TYPE)),
        "source_scope": str(data.get("source_scope", "configured")),
        "claim_boundary": str(data.get("claim_boundary", DEFAULT_CLAIM_BOUNDARY)),
        "backends": normalized,
        "desktop_only_backends": [str(item) for item in data.get("desktop_only_backends", [])],
        "required_absent_backends": [str(item) for item in data.get("required_absent_backends", [])],
        "forbidden_paths": [str(item) for item in data.get("forbidden_paths", [])],
    }


def analyse_lifecycle_config(config_path: str | Path) -> dict[str, Any]:
    config = load_lifecycle_timing_config(config_path)
    existing_forbidden = [path for path in config.get("forbidden_paths", []) if Path(path).exists()]
    if existing_forbidden:
        raise ValueError("forbidden lifecycle timing path exists: " + ", ".join(existing_forbidden))
    summary = analyse_lifecycle_logs(
        config["backends"],
        summary_type=config["summary_type"],
        claim_boundary=config["claim_boundary"],
        source_scope=config["source_scope"],
    )
    summary["desktop_only_backends"] = list(config["desktop_only_backends"])
    summary["required_absent_backends"] = list(config["required_absent_backends"])
    return summary


def analyse_lifecycle_logs(
    backends: dict[str, dict[str, str]],
    *,
    summary_type: str = DEFAULT_SUMMARY_TYPE,
    claim_boundary: str = DEFAULT_CLAIM_BOUNDARY,
    source_scope: str = "desktop_local",
) -> dict[str, Any]:
    specs = backends
    backend_summaries: dict[str, BackendTimingSummary] = {}
    command_rows: list[CommandTiming] = []
    for backend, spec in specs.items():
        summary, rows = analyse_backend(
            backend=backend,
            log_path=spec["log"],
            report_path=spec.get("report"),
            trace_path=spec.get("trace"),
        )
        backend_summaries[backend] = summary
        command_rows.extend(rows)
    totals = {
        "backend_count": len(backend_summaries),
        "command_count": sum(summary.command_count for summary in backend_summaries.values()),
        "event_count": sum(summary.event_count for summary in backend_summaries.values()),
        "completed_command_count": sum(summary.completed_command_count for summary in backend_summaries.values()),
        "incomplete_command_count": sum(summary.incomplete_command_count for summary in backend_summaries.values()),
        "blocked_command_count": sum(summary.blocked_command_count for summary in backend_summaries.values()),
        "local_sandbox_action_count": sum(summary.local_sandbox_action_count for summary in backend_summaries.values()),
        "real_actuation_true_count": sum(summary.real_actuation_true_count for summary in backend_summaries.values()),
        "failure_event_count": sum(summary.failure_event_count for summary in backend_summaries.values()),
        "timeout_event_count": sum(summary.timeout_event_count for summary in backend_summaries.values()),
        "orphan_event_count": sum(summary.orphan_event_count for summary in backend_summaries.values()),
        "missing_required_field_count": sum(summary.missing_required_field_count for summary in backend_summaries.values()),
        "unsafe_dependency_count": sum(summary.unsafe_dependency_count for summary in backend_summaries.values()),
    }
    timestamp_audit = {backend: summary.timestamp_quality for backend, summary in backend_summaries.items()}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "summary_type": summary_type,
        "source_scope": source_scope,
        "claim_boundary": claim_boundary,
        "timing_interpretation": _overall_timing_interpretation(timestamp_audit),
        "timestamp_audit": timestamp_audit,
        "backends": {backend: summary.to_dict() for backend, summary in backend_summaries.items()},
        "totals": totals,
        "commands": [row.to_dict() for row in command_rows],
    }


def write_lifecycle_outputs(summary: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "lifecycle_timing_summary.json"
    md_path = target / "lifecycle_timing_summary.md"
    command_csv = target / "lifecycle_timing_by_command.csv"
    backend_csv = target / "lifecycle_timing_by_backend.csv"
    event_csv = target / "lifecycle_event_counts.csv"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_lifecycle_markdown(summary), encoding="utf-8")
    _write_command_csv(command_csv, summary["commands"])
    _write_backend_csv(backend_csv, summary["backends"])
    _write_event_counts_csv(event_csv, summary["backends"])
    return {
        "summary_md": md_path,
        "summary_json": json_path,
        "by_command_csv": command_csv,
        "by_backend_csv": backend_csv,
        "event_counts_csv": event_csv,
    }


def render_lifecycle_markdown(summary: dict[str, Any]) -> str:
    totals = summary["totals"]
    claim_boundary = summary.get("claim_boundary", DEFAULT_CLAIM_BOUNDARY)
    intro = (
        "The lifecycle timing analysis converts lifecycle logs into timing metrics. "
        "It does not implement or approve real HIL actuation."
    )
    lines = [
        "# Lifecycle Timing Summary",
        "",
        intro,
        "",
        f"Generated at: `{summary['generated_at']}`",
        f"Summary type: `{summary.get('summary_type', 'unknown')}`",
        f"Source scope: `{summary.get('source_scope', 'unknown')}`",
        f"Timing interpretation: `{summary.get('timing_interpretation', 'unknown')}`",
        "",
        "## Totals",
        "",
        f"- Backends analysed: {totals['backend_count']}",
        f"- Commands: {totals['command_count']}",
        f"- Events: {totals['event_count']}",
        f"- Completed commands: {totals['completed_command_count']}",
        f"- Incomplete commands: {totals['incomplete_command_count']}",
        f"- Blocked commands: {totals['blocked_command_count']}",
        f"- Local sandbox action events: {totals['local_sandbox_action_count']}",
        f"- Real-actuation true count: {totals['real_actuation_true_count']}",
        f"- Failure events: {totals['failure_event_count']}",
        f"- Timeout events: {totals['timeout_event_count']}",
        f"- Orphan events: {totals['orphan_event_count']}",
        f"- Missing required field count: {totals['missing_required_field_count']}",
        f"- Unsafe dependency count: {totals['unsafe_dependency_count']}",
        "",
        "## Backend Timing",
        "",
        "| Backend | Commands | Events | Blocked | Incomplete | Mean ms | Median ms | p95 ms | Trace failures/warnings |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for backend, data in summary["backends"].items():
        trace = data.get("trace_validation", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    backend,
                    str(data["command_count"]),
                    str(data["event_count"]),
                    str(data["blocked_command_count"]),
                    str(data["incomplete_command_count"]),
                    _fmt(data["mean_duration_ms"]),
                    _fmt(data["median_duration_ms"]),
                    _fmt(data["p95_duration_ms"]),
                    f"{trace.get('failures', 'unavailable')}/{trace.get('warnings', 'unavailable')}",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Timestamp Audit",
            "",
            "| Backend | Timestamp source inference | Precision status | Min positive delta ms | Timed commands | Zero-duration commands | Duration validity |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for backend, data in summary["backends"].items():
        quality = data.get("timestamp_quality", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    backend,
                    str(quality.get("timestamp_source_inference", "unknown")),
                    str(quality.get("precision_status", "unknown")),
                    _fmt(quality.get("min_positive_event_delta_ms")),
                    str(quality.get("timed_command_count", "unknown")),
                    str(quality.get("zero_duration_command_count", "unknown")),
                    str(quality.get("duration_validity", "unknown")),
                ]
            )
            + " |"
        )
    if summary.get("desktop_only_backends") or summary.get("required_absent_backends"):
        lines.extend(["", "## Scope Notes", ""])
        if summary.get("desktop_only_backends"):
            lines.append("- Desktop-only backends by design: " + ", ".join(summary["desktop_only_backends"]))
        if summary.get("required_absent_backends"):
            lines.append("- Required absent backends: " + ", ".join(summary["required_absent_backends"]))
    lines.extend(["", "## Claim Boundary", "", str(claim_boundary)])
    return "\n".join(lines)


def duration_stats(values: list[float | int]) -> dict[str, float | None]:
    clean = sorted(float(value) for value in values)
    if not clean:
        return {
            "min_duration_ms": None,
            "mean_duration_ms": None,
            "median_duration_ms": None,
            "p95_duration_ms": None,
            "max_duration_ms": None,
        }
    return {
        "min_duration_ms": round(clean[0], 6),
        "mean_duration_ms": round(mean(clean), 6),
        "median_duration_ms": round(median(clean), 6),
        "p95_duration_ms": round(_nearest_rank(clean, 0.95), 6),
        "max_duration_ms": round(clean[-1], 6),
    }


def compare_lifecycle_summaries(desktop: dict[str, Any], pi: dict[str, Any] | None) -> dict[str, Any]:
    if pi is None:
        return {
            "status": "pending_pi_results",
            "message": "Pi lifecycle timing summary is absent; no Pi evidence is claimed.",
            "desktop_summary_path": None,
            "pi_summary_path": None,
            "comparisons": [],
            "failures": [],
        }
    failures: list[str] = []
    if int(pi.get("totals", {}).get("real_actuation_true_count", 0)) > 0:
        failures.append("Pi summary contains real_actuation=true events.")
    desktop_backends = desktop.get("backends", {})
    pi_backends = pi.get("backends", {})
    timing_interpretation = _comparison_timing_interpretation(desktop, pi)
    common_backends = sorted(set(desktop_backends) & set(pi_backends))
    comparisons: list[dict[str, Any]] = []
    for backend in common_backends:
        desktop_backend = desktop_backends.get(backend, {})
        pi_backend = pi_backends.get(backend, {})
        comparisons.append(
            {
                "backend": backend,
                "desktop_command_count": desktop_backend.get("command_count"),
                "pi_command_count": pi_backend.get("command_count"),
                "desktop_event_count": desktop_backend.get("event_count"),
                "pi_event_count": pi_backend.get("event_count"),
                "desktop_mean_duration_ms": desktop_backend.get("mean_duration_ms"),
                "pi_mean_duration_ms": pi_backend.get("mean_duration_ms"),
                "desktop_median_duration_ms": desktop_backend.get("median_duration_ms"),
                "pi_median_duration_ms": pi_backend.get("median_duration_ms"),
                "desktop_p95_duration_ms": desktop_backend.get("p95_duration_ms"),
                "pi_p95_duration_ms": pi_backend.get("p95_duration_ms"),
                "mean_duration_delta_ms": _delta(pi_backend.get("mean_duration_ms"), desktop_backend.get("mean_duration_ms")),
                "median_duration_delta_ms": _delta(pi_backend.get("median_duration_ms"), desktop_backend.get("median_duration_ms")),
                "p95_duration_delta_ms": _delta(pi_backend.get("p95_duration_ms"), desktop_backend.get("p95_duration_ms")),
                "mean_duration_relative_delta": _relative_delta(pi_backend.get("mean_duration_ms"), desktop_backend.get("mean_duration_ms")),
                "duration_validity": _comparison_duration_validity(desktop_backend, pi_backend),
            }
        )
    desktop_only = sorted(set(desktop_backends) - set(pi_backends))
    pi_only = sorted(set(pi_backends) - set(desktop_backends))
    return {
        "status": "failed" if failures else "compared",
        "message": "Pi lifecycle timing comparison completed." if not failures else "Pi lifecycle timing comparison failed.",
        "timing_interpretation": timing_interpretation,
        "zero_delta_explanation": _zero_delta_explanation(comparisons, timing_interpretation),
        "comparisons": comparisons,
        "common_backends": common_backends,
        "desktop_only_backends": desktop_only,
        "pi_only_backends": pi_only,
        "scope_note": "Comparison uses common backends only; marker_fixture and dummy_fixture may be desktop-only by design.",
        "failures": failures,
    }


def write_comparison_outputs(result: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "lifecycle_timing_comparison.json"
    md_path = target / "lifecycle_timing_comparison.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_comparison_markdown(result), encoding="utf-8")
    return {"comparison_json": json_path, "comparison_md": md_path}


def render_comparison_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Lifecycle Timing Comparison",
        "",
        f"Status: `{result.get('status')}`",
        "",
        str(result.get("message", "")),
        "",
    ]
    if result.get("status") == "pending_pi_results":
        lines.append("No Pi lifecycle timing summary was found. No Pi evidence is claimed.")
        return "\n".join(lines)
    lines.extend(["", f"Timing interpretation: `{result.get('timing_interpretation', 'unknown')}`"])
    if result.get("zero_delta_explanation"):
        lines.append(str(result["zero_delta_explanation"]))
    lines.extend(["", "| Backend | Desktop commands | Pi commands | Desktop mean ms | Pi mean ms | Delta mean ms | Relative delta | Duration validity |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for row in result.get("comparisons", []):
        lines.append(
            f"| {row.get('backend')} | {row.get('desktop_command_count')} | {row.get('pi_command_count')} | {_fmt(row.get('desktop_mean_duration_ms'))} | {_fmt(row.get('pi_mean_duration_ms'))} | {_fmt(row.get('mean_duration_delta_ms'))} | {_fmt(row.get('mean_duration_relative_delta'))} | {row.get('duration_validity')} |"
        )
    if result.get("desktop_only_backends"):
        lines.extend(["", "Desktop-only backends by design: " + ", ".join(result["desktop_only_backends"])])
    if result.get("pi_only_backends"):
        lines.extend(["", "Pi-only backends: " + ", ".join(result["pi_only_backends"])])
    if result.get("failures"):
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {failure}" for failure in result["failures"])
    return "\n".join(lines)


def _command_timing(backend: str, command_id: str, events: list[dict[str, Any]]) -> CommandTiming:
    event_types = [str(event.get("event_type", "")) for event in events]
    timestamps = [_timestamp_ms(event) for event in events]
    valid_times = [value for value in timestamps if value is not None]
    duration = round(valid_times[-1] - valid_times[0], 6) if len(valid_times) >= 2 else None
    timestamp_source = _timestamp_source_inference([str(event.get("timestamp")) for event in events if isinstance(event.get("timestamp"), str)])
    deltas = [
        round(later - earlier, 6)
        for earlier, later in zip(valid_times, valid_times[1:])
    ]
    first_payload = _payload(events[0]) if events else {}
    return CommandTiming(
        backend=backend,
        command_id=command_id,
        action=_action_name(first_payload),
        event_count=len(events),
        first_event_type=event_types[0] if event_types else "",
        last_event_type=event_types[-1] if event_types else "",
        started_at=str(events[0].get("timestamp")) if events else None,
        completed_at=str(events[-1].get("timestamp")) if events and duration is not None else None,
        duration_ms=duration,
        duration_status=_command_duration_status(duration, timestamp_source),
        timestamp_source=timestamp_source,
        event_deltas_ms=deltas,
        completed=any(event_type in TERMINAL_EVENT_TYPES for event_type in event_types),
        blocked=any(event_type in BLOCKED_EVENT_TYPES for event_type in event_types),
        local_sandbox_action_count=sum(_payload(event).get("local_sandbox_action") is True for event in events),
        real_actuation_true_count=sum(_has_real_actuation_true(event) for event in events),
        unsafe_dependency_count=sum(_has_unsafe_dependency(event) for event in events),
        missing_required_field_count=sum(_missing_required_field_count(event) for event in events),
        event_types=event_types,
    )


def _special_metrics(
    backend: str, command_rows: list[CommandTiming], events: list[dict[str, Any]], report: dict[str, Any] | None
) -> dict[str, Any]:
    counts = Counter(str(event.get("event_type", "")) for event in events)
    action_counts = Counter(row.action for row in command_rows)
    metrics: dict[str, Any] = {}
    if backend.startswith("marker"):
        metrics.update(
            {
                "creates": action_counts.get("MARKER_CREATE", 0),
                "touches": action_counts.get("MARKER_TOUCH", 0),
                "deletes": action_counts.get("MARKER_DELETE", 0),
                "verifies_present": action_counts.get("MARKER_VERIFY_PRESENT", 0),
                "verifies_absent": action_counts.get("MARKER_VERIFY_ABSENT", 0),
                "create_duration_ms": duration_stats([row.duration_ms for row in command_rows if row.action == "MARKER_CREATE" and row.duration_ms is not None]),
                "delete_duration_ms": duration_stats([row.duration_ms for row in command_rows if row.action == "MARKER_DELETE" and row.duration_ms is not None]),
            }
        )
    if backend.startswith("dummy"):
        metrics.update(
            {
                "starts": counts.get("local_dummy_process_started", 0),
                "stops": counts.get("local_dummy_process_stopped", 0),
                "restarts": sum(
                    1
                    for event in events
                    if _payload(event).get("dummy_action") == "DUMMY_RESTART"
                    and event.get("event_type") == "local_dummy_process_started"
                ),
                "cleanups": counts.get("local_dummy_process_cleanup_completed", 0),
                "orphans": counts.get("local_dummy_process_orphan_detected", 0),
                "process_running_after_run": report.get("process_running_after_run") if report else None,
                "start_to_running_ms": _pair_stats(command_rows, "local_dummy_process_start_requested", "local_dummy_process_started"),
                "stop_to_stopped_ms": _pair_stats(command_rows, "local_dummy_process_stop_requested", "local_dummy_process_stopped"),
                "restart_duration_ms": duration_stats([row.duration_ms for row in command_rows if row.action == "DUMMY_RESTART" and row.duration_ms is not None]),
                "cleanup_duration_ms": _pair_stats(command_rows, "local_dummy_process_cleanup_started", "local_dummy_process_cleanup_completed"),
            }
        )
    return metrics


def _pair_stats(command_rows: list[CommandTiming], start_event: str, end_event: str) -> dict[str, float | None]:
    values: list[float] = []
    for row in command_rows:
        if start_event in row.event_types and end_event in row.event_types:
            start_index = row.event_types.index(start_event)
            end_index = row.event_types.index(end_event)
            if end_index > start_index:
                values.append(sum(row.event_deltas_ms[start_index:end_index]))
    return duration_stats(values)


def _write_command_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "backend",
        "command_id",
        "action",
        "event_count",
        "first_event_type",
        "last_event_type",
        "duration_ms",
        "duration_status",
        "timestamp_source",
        "event_deltas_ms",
        "completed",
        "blocked",
        "local_sandbox_action_count",
        "real_actuation_true_count",
        "unsafe_dependency_count",
        "missing_required_field_count",
        "event_types",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{key: row.get(key) for key in fieldnames if key not in {"event_deltas_ms", "event_types"}},
                    "event_deltas_ms": ";".join(_fmt(value) for value in row.get("event_deltas_ms", [])),
                    "event_types": ";".join(row.get("event_types", [])),
                }
            )


def _write_backend_csv(path: Path, backends: dict[str, Any]) -> None:
    fieldnames = [
        "backend",
        "command_count",
        "event_count",
        "completed_command_count",
        "incomplete_command_count",
        "blocked_command_count",
        "local_sandbox_action_count",
        "real_actuation_true_count",
        "failure_event_count",
        "timeout_event_count",
        "orphan_event_count",
        "min_duration_ms",
        "mean_duration_ms",
        "median_duration_ms",
        "p95_duration_ms",
        "max_duration_ms",
        "missing_required_field_count",
        "unsafe_dependency_count",
        "trace_failures",
        "trace_warnings",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for backend, data in backends.items():
            trace = data.get("trace_validation", {})
            writer.writerow(
                {
                    **{key: data.get(key) for key in fieldnames if key not in {"backend", "trace_failures", "trace_warnings"}},
                    "backend": backend,
                    "trace_failures": trace.get("failures"),
                    "trace_warnings": trace.get("warnings"),
                }
            )


def _write_event_counts_csv(path: Path, backends: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "event_type", "count"])
        writer.writeheader()
        for backend, data in backends.items():
            for event_type, count in sorted(data.get("per_event_type_counts", {}).items()):
                writer.writerow({"backend": backend, "event_type": event_type, "count": count})


def _read_trace_validation(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {"status": "unavailable", "failures": None, "warnings": None, "info": None}
    trace_path = Path(path)
    if not trace_path.exists():
        return {"status": "unavailable", "failures": None, "warnings": None, "info": None}
    data = _load_json(trace_path) or {}
    failures = data.get("failures", data.get("failure_count", 0))
    warnings = data.get("warnings", data.get("warning_count", 0))
    info = data.get("info", data.get("info_count", 0))
    if isinstance(failures, list):
        failures = len(failures)
    if isinstance(warnings, list):
        warnings = len(warnings)
    if isinstance(info, list):
        info = len(info)
    return {
        "status": "clean" if failures == 0 and warnings == 0 else "issues",
        "failures": failures,
        "warnings": warnings,
        "info": info,
    }


def _load_json(path: str | Path | None) -> dict[str, Any] | None:
    if not path:
        return None
    source = Path(path)
    if not source.exists():
        return None
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _timestamp_ms(event: dict[str, Any]) -> float | None:
    raw = event.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.timestamp() * 1000.0


def _timestamp_quality(events: list[dict[str, Any]], command_rows: list[CommandTiming]) -> dict[str, Any]:
    raw_timestamps = [event.get("timestamp") for event in events if isinstance(event.get("timestamp"), str)]
    parsed_values = [_timestamp_ms(event) for event in events]
    valid_values = [value for value in parsed_values if value is not None]
    event_deltas = [
        round(later - earlier, 6)
        for earlier, later in zip(valid_values, valid_values[1:])
    ]
    positive_deltas = [delta for delta in event_deltas if delta > 0]
    source = _timestamp_source_inference(raw_timestamps)
    subsecond_count = sum(_has_subsecond_precision(raw) for raw in raw_timestamps)
    unavailable_duration_count = sum(row.duration_ms is None for row in command_rows)
    zero_duration_count = sum(row.duration_ms == 0 for row in command_rows if row.duration_ms is not None)
    timed_count = sum(row.duration_ms is not None for row in command_rows)
    if not raw_timestamps:
        precision_status = "unavailable_no_timestamps"
    elif subsecond_count == 0:
        precision_status = "second_precision_only"
    else:
        precision_status = "subsecond_precision_present"
    if timed_count == 0:
        duration_validity = "unmeasurable_missing_timestamps"
    elif source == "fixed_epoch_sequence_clock":
        duration_validity = "synthetic_sequence_duration_not_wall_clock"
    elif zero_duration_count:
        duration_validity = "partially_unmeasurable_identical_timestamps"
    else:
        duration_validity = "measured_from_distinct_recorded_timestamps"
    return {
        "timestamp_count": len(raw_timestamps),
        "timestamp_parseable_count": len(valid_values),
        "timestamp_subsecond_count": subsecond_count,
        "timestamp_unique_count": len(set(raw_timestamps)),
        "timestamp_duplicate_count": len(raw_timestamps) - len(set(raw_timestamps)),
        "timestamp_source_inference": source,
        "precision_status": precision_status,
        "min_positive_event_delta_ms": min(positive_deltas) if positive_deltas else None,
        "zero_event_delta_count": sum(delta == 0 for delta in event_deltas),
        "negative_event_delta_count": sum(delta < 0 for delta in event_deltas),
        "timed_command_count": timed_count,
        "unavailable_duration_command_count": unavailable_duration_count,
        "zero_duration_command_count": zero_duration_count,
        "duration_validity": duration_validity,
        "duration_note": _duration_note(duration_validity),
    }


def _timestamp_source_inference(raw_timestamps: list[str]) -> str:
    parsed: list[datetime] = []
    for raw in raw_timestamps:
        try:
            parsed.append(datetime.fromisoformat(raw.replace("Z", "+00:00")))
        except ValueError:
            continue
    if not parsed:
        return "unavailable_or_unparseable"
    if all(value.date().isoformat() == "2026-01-01" for value in parsed):
        return "fixed_epoch_sequence_clock"
    return "recorded_timestamp_clock"


def _has_subsecond_precision(raw: str) -> bool:
    if "T" not in raw:
        return False
    time_part = raw.split("T", 1)[1]
    for separator in ("Z", "+", "-"):
        if separator in time_part:
            time_part = time_part.split(separator, 1)[0]
            break
    return "." in time_part


def _command_duration_status(duration: float | None, timestamp_source: str) -> str:
    if duration is None:
        return "unmeasurable_missing_timestamps"
    if timestamp_source == "fixed_epoch_sequence_clock":
        return "synthetic_sequence_duration_not_wall_clock"
    if duration == 0:
        return "unmeasurable_identical_timestamps"
    return "measured_from_distinct_recorded_timestamps"


def _duration_note(duration_validity: str) -> str:
    if duration_validity == "synthetic_sequence_duration_not_wall_clock":
        return "Durations are computed from fixed-epoch sequence timestamps and should not be read as wall-clock host or Pi latency."
    if duration_validity == "unmeasurable_missing_timestamps":
        return "Durations are unavailable because timestamps are missing or unparseable."
    if duration_validity == "partially_unmeasurable_identical_timestamps":
        return "Some command durations collapse to zero because start/end timestamps are identical."
    return "Durations are computed from distinct recorded timestamps."


def _overall_timing_interpretation(timestamp_audit: dict[str, dict[str, Any]]) -> str:
    validities = {row.get("duration_validity") for row in timestamp_audit.values()}
    if not validities:
        return "unavailable"
    if validities == {"synthetic_sequence_duration_not_wall_clock"}:
        return "synthetic_sequence_timestamps_not_wall_clock_latency"
    if "synthetic_sequence_duration_not_wall_clock" in validities:
        return "mixed_timestamp_sources_including_synthetic_sequence_timestamps"
    if "unmeasurable_missing_timestamps" in validities:
        return "partially_unmeasurable_missing_timestamps"
    return "recorded_timestamp_durations"


def _comparison_timing_interpretation(desktop: dict[str, Any], pi: dict[str, Any]) -> str:
    interpretations = {desktop.get("timing_interpretation"), pi.get("timing_interpretation")}
    if "synthetic_sequence_timestamps_not_wall_clock_latency" in interpretations:
        return "deltas_reflect_synthetic_sequence_timestamps_not_wall_clock_latency"
    if any(value and "synthetic" in str(value) for value in interpretations):
        return "deltas_include_synthetic_sequence_timestamp_inputs"
    return "deltas_computed_from_recorded_timestamps"


def _comparison_duration_validity(desktop_backend: dict[str, Any], pi_backend: dict[str, Any]) -> str:
    desktop_validity = desktop_backend.get("timestamp_quality", {}).get("duration_validity")
    pi_validity = pi_backend.get("timestamp_quality", {}).get("duration_validity")
    if "synthetic_sequence_duration_not_wall_clock" in {desktop_validity, pi_validity}:
        return "sequence_clock_delta_not_wall_clock_latency"
    if "unmeasurable_missing_timestamps" in {desktop_validity, pi_validity}:
        return "unmeasurable_missing_timestamps"
    if "partially_unmeasurable_identical_timestamps" in {desktop_validity, pi_validity}:
        return "partially_unmeasurable_identical_timestamps"
    return "recorded_timestamp_delta"


def _zero_delta_explanation(comparisons: list[dict[str, Any]], timing_interpretation: str) -> str | None:
    if not comparisons:
        return None
    delta_keys = ("mean_duration_delta_ms", "median_duration_delta_ms", "p95_duration_delta_ms")
    all_zero = all(row.get(key) == 0 for row in comparisons for key in delta_keys if row.get(key) is not None)
    if not all_zero:
        return None
    if "synthetic_sequence" in timing_interpretation:
        return (
            "All common-backend deltas are 0.0 ms because the compared logs use matching fixed-epoch "
            "sequence timestamps. This confirms lifecycle ordering parity, not measured wall-clock Pi latency."
        )
    return "All common-backend deltas are 0.0 ms for the available recorded timestamp durations."


def _payload(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, dict) else {}


def _action_name(payload: dict[str, Any]) -> str:
    return str(payload.get("action") or payload.get("marker_action") or payload.get("dummy_action") or "unknown")


def _missing_required_field_count(event: dict[str, Any]) -> int:
    missing = 0
    if "event_type" not in event:
        missing += 1
    if "timestamp" not in event:
        missing += 1
    payload = _payload(event)
    if event.get("event_type") == "episode_finished":
        return missing
    for field_name in REQUIRED_PAYLOAD_FIELDS:
        if field_name not in payload:
            missing += 1
    return missing


def _has_real_actuation_true(value: Any) -> bool:
    if isinstance(value, dict):
        return any((key == "real_actuation" and nested is True) or _has_real_actuation_true(nested) for key, nested in value.items())
    if isinstance(value, list):
        return any(_has_real_actuation_true(item) for item in value)
    return False


def _has_unsafe_dependency(event: dict[str, Any]) -> bool:
    payload = _payload(event)
    return payload.get("shield_dependency") is True or payload.get("pico_dependency") is True


def _is_failure_event(event_type: str) -> bool:
    lowered = event_type.lower()
    return any(marker in lowered for marker in FAILURE_EVENT_MARKERS)


def _nearest_rank(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    index = max(0, min(len(values) - 1, int((len(values) * percentile + 0.999999) - 1)))
    return values[index]


def _fmt(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _delta(pi_value: Any, desktop_value: Any) -> float | None:
    if pi_value is None or desktop_value is None:
        return None
    return round(float(pi_value) - float(desktop_value), 6)


def _relative_delta(pi_value: Any, desktop_value: Any) -> float | None:
    if pi_value is None or desktop_value in (None, 0):
        return None
    return round((float(pi_value) - float(desktop_value)) / float(desktop_value), 6)
