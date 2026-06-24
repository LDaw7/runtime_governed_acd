"""Calibration-readiness checks for mixed simulator + HIL dry-run logs."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.trace_validator import HIL_EVENT_TYPES, validate_log_path
from rgacd.envs.actions import action_names

TIMING_FIELDS: tuple[str, ...] = (
    "decision_to_command_created_ms",
    "command_created_to_received_ms",
    "received_to_accepted_ms",
    "accepted_to_would_execute_ms",
    "would_execute_to_completed_ms",
    "total_dry_run_command_lifecycle_ms",
)

HIL_TIMESTAMP_EVENTS: dict[str, str] = {
    "hil_command_created": "command_created_at",
    "hil_command_received": "command_received_at",
    "hil_command_accepted": "accepted_at",
    "hil_command_rejected": "rejected_at",
    "hil_action_would_execute": "would_execute_at",
    "hil_action_dry_run_completed": "completed_at",
}


@dataclass(slots=True)
class HILCalibrationCommand:
    command_id: str
    run_id: str = ""
    episode_id: str = ""
    step: int | None = None
    action: str = ""
    target: str = ""
    accepted: bool = False
    rejected: bool = False
    dry_run_false: bool = False
    simulated_latency_ms: int | None = None
    command_created_at: str | None = None
    command_received_at: str | None = None
    accepted_at: str | None = None
    rejected_at: str | None = None
    would_execute_at: str | None = None
    completed_at: str | None = None
    decision_timestamp: str | None = None
    final_action: str | None = None
    shield_decision_id: str | None = None
    joined_to_action_event: bool = False
    joined_to_shield_decision: bool = False
    monotonic_lifecycle: bool = True
    issues: list[str] = field(default_factory=list)

    def timing_values(self) -> dict[str, float | None]:
        return {
            "decision_to_command_created_ms": _delta_ms(
                self.decision_timestamp, self.command_created_at
            ),
            "command_created_to_received_ms": _delta_ms(
                self.command_created_at, self.command_received_at
            ),
            "received_to_accepted_ms": _delta_ms(self.command_received_at, self.accepted_at),
            "accepted_to_would_execute_ms": _delta_ms(
                self.accepted_at, self.would_execute_at
            ),
            "would_execute_to_completed_ms": _delta_ms(
                self.would_execute_at, self.completed_at
            ),
            "total_dry_run_command_lifecycle_ms": _delta_ms(
                self.command_created_at, self.completed_at
            ),
        }


def analyse_hil_calibration_readiness(
    logs: str | Path, output_dir: str | Path | None = None
) -> dict[str, Path | str]:
    log_path = Path(logs)
    target = Path(output_dir) if output_dir else (log_path.parent if log_path.is_dir() else log_path.parent)
    target.mkdir(parents=True, exist_ok=True)

    commands = _collect_commands(log_path)
    validation = validate_log_path(log_path)
    verdict = _recommendation(commands, validation)

    csv_path = target / "hil_calibration_readiness.csv"
    report_path = target / "hil_calibration_readiness_report.md"
    _write_csv(commands, csv_path)
    report_path.write_text(_render_report(commands, validation, verdict), encoding="utf-8")
    return {"csv": csv_path, "report": report_path, "verdict": verdict}


def _collect_commands(log_path: Path) -> list[HILCalibrationCommand]:
    by_command: dict[str, HILCalibrationCommand] = {}
    action_by_command: dict[str, dict[str, Any]] = {}
    action_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    shield_by_id: set[str] = set()

    for path in iter_log_files(log_path):
        for event in parse_jsonl(path):
            event_type = event["event_type"]
            payload = event["payload"]
            if event_type == "shield_evaluated":
                shield_id = payload.get("shield_decision_id")
                if shield_id:
                    shield_by_id.add(str(shield_id))
            if event_type == "action_executed":
                actuator = payload.get("actuator", {})
                actuator_metadata = actuator.get("metadata", {}) if isinstance(actuator, dict) else {}
                command_id = actuator_metadata.get("hil_command_id")
                if command_id:
                    action_by_command[str(command_id)] = event
                action_by_key[
                    (str(event["run_id"]), str(event["episode_id"]), int(event["step"]))
                ] = event
            if event_type not in HIL_EVENT_TYPES:
                continue
            command_id = str(payload.get("command_id", "missing"))
            command = by_command.setdefault(
                command_id, HILCalibrationCommand(command_id=command_id)
            )
            _update_command_from_event(command, event)

    for command in by_command.values():
        action_event = action_by_command.get(command.command_id)
        if action_event is None and command.run_id and command.episode_id and command.step is not None:
            action_event = action_by_key.get((command.run_id, command.episode_id, command.step))
        if action_event is not None:
            _join_action_event(command, action_event, shield_by_id)
        _finalize_command(command)

    return sorted(
        by_command.values(),
        key=lambda item: (item.run_id, item.episode_id, item.step if item.step is not None else -1, item.command_id),
    )


def _update_command_from_event(command: HILCalibrationCommand, event: dict[str, Any]) -> None:
    payload = event["payload"]
    command.run_id = str(payload.get("run_id") or command.run_id or event["run_id"])
    command.episode_id = str(payload.get("episode_id") or command.episode_id or event["episode_id"])
    if command.step is None:
        command.step = int(payload.get("step", event["step"]))
    command.action = str(payload.get("action") or command.action)
    command.target = str(payload.get("target") or command.target)
    if payload.get("dry_run") is not True:
        command.dry_run_false = True
        command.issues.append("dry_run_false")
    field = HIL_TIMESTAMP_EVENTS.get(event["event_type"])
    if field:
        setattr(command, field, str(event["timestamp"]))
    result = payload.get("result", {})
    if isinstance(result, dict) and result.get("simulated_latency_ms") is not None:
        command.simulated_latency_ms = int(result["simulated_latency_ms"])
    if event["event_type"] == "hil_command_accepted":
        command.accepted = True
    elif event["event_type"] == "hil_command_rejected":
        command.rejected = True


def _join_action_event(
    command: HILCalibrationCommand, action_event: dict[str, Any], shield_by_id: set[str]
) -> None:
    payload = action_event["payload"]
    command.joined_to_action_event = True
    command.decision_timestamp = str(
        payload.get("decision_timestamp") or payload.get("shield_timestamp") or action_event["timestamp"]
    )
    command.final_action = str(
        payload.get("current_final_action")
        or payload.get("commanded_action")
        or payload.get("action")
        or ""
    )
    shield_decision_id = payload.get("current_shield_decision_id") or payload.get("shield_decision_id")
    if shield_decision_id:
        command.shield_decision_id = str(shield_decision_id)
        command.joined_to_shield_decision = command.shield_decision_id in shield_by_id


def _finalize_command(command: HILCalibrationCommand) -> None:
    if command.accepted and command.rejected:
        command.issues.append("accepted_and_rejected")
    if command.accepted and not command.completed_at:
        command.issues.append("missing_completion")
    if command.accepted and not command.would_execute_at:
        command.issues.append("missing_would_execute")
    if command.rejected and command.would_execute_at:
        command.issues.append("rejected_would_execute")
    if command.rejected and command.completed_at:
        command.issues.append("rejected_completed")
    if not command.accepted and not command.rejected:
        command.issues.append("unresolved_command")
    if not command.run_id:
        command.issues.append("missing_run_id")
    if not command.episode_id:
        command.issues.append("missing_episode_id")
    if command.step is None:
        command.issues.append("missing_step")
    if not command.joined_to_action_event:
        command.issues.append("missing_action_join")
    if command.accepted and not command.final_action:
        command.issues.append("missing_final_action_join")
    if command.accepted and command.shield_decision_id and not command.joined_to_shield_decision:
        command.issues.append("missing_shield_decision_join")
    _check_monotonic_lifecycle(command)


def _check_monotonic_lifecycle(command: HILCalibrationCommand) -> None:
    timestamps = [
        command.command_created_at,
        command.command_received_at,
        command.accepted_at or command.rejected_at,
        command.would_execute_at,
        command.completed_at,
    ]
    parsed = [_parse_timestamp(value) for value in timestamps if value]
    if any(later < earlier for earlier, later in zip(parsed, parsed[1:])):
        command.monotonic_lifecycle = False
        command.issues.append("non_monotonic_lifecycle")


def _write_csv(commands: list[HILCalibrationCommand], path: Path) -> None:
    fieldnames = [
        "command_id",
        "run_id",
        "episode_id",
        "step",
        "action",
        "target",
        "accepted",
        "rejected",
        "dry_run_false",
        "simulated_latency_ms",
        "command_created_at",
        "command_received_at",
        "accepted_at",
        "rejected_at",
        "would_execute_at",
        "completed_at",
        "decision_timestamp",
        "final_action",
        "shield_decision_id",
        "joined_to_action_event",
        "joined_to_shield_decision",
        "monotonic_lifecycle",
        *TIMING_FIELDS,
        "issues",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for command in commands:
            row = {
                "command_id": command.command_id,
                "run_id": command.run_id,
                "episode_id": command.episode_id,
                "step": command.step if command.step is not None else "",
                "action": command.action,
                "target": command.target,
                "accepted": int(command.accepted),
                "rejected": int(command.rejected),
                "dry_run_false": int(command.dry_run_false),
                "simulated_latency_ms": command.simulated_latency_ms
                if command.simulated_latency_ms is not None
                else "",
                "command_created_at": command.command_created_at or "",
                "command_received_at": command.command_received_at or "",
                "accepted_at": command.accepted_at or "",
                "rejected_at": command.rejected_at or "",
                "would_execute_at": command.would_execute_at or "",
                "completed_at": command.completed_at or "",
                "decision_timestamp": command.decision_timestamp or "",
                "final_action": command.final_action or "",
                "shield_decision_id": command.shield_decision_id or "",
                "joined_to_action_event": int(command.joined_to_action_event),
                "joined_to_shield_decision": int(command.joined_to_shield_decision),
                "monotonic_lifecycle": int(command.monotonic_lifecycle),
                "issues": ";".join(sorted(set(command.issues))),
            }
            for field, value in command.timing_values().items():
                row[field] = "" if value is None else f"{value:.3f}"
            writer.writerow(row)


def _render_report(commands: list[HILCalibrationCommand], validation: Any, verdict: str) -> str:
    accepted = sum(1 for command in commands if command.accepted)
    rejected = sum(1 for command in commands if command.rejected)
    dry_run_false = sum(1 for command in commands if command.dry_run_false)
    run_count = len({command.run_id for command in commands if command.run_id})
    missing_actions = sorted(set(action_names()) - {command.action for command in commands})
    lines = [
        "# HIL Calibration Readiness Report",
        "",
        "## Summary",
        "",
        f"- Run count: {run_count}",
        f"- Command count: {len(commands)}",
        f"- Accepted commands: {accepted}",
        f"- Rejected commands: {rejected}",
        f"- Trace validation: {len(validation.failures)} failures / {len(validation.warnings)} warnings / {len(validation.infos)} info",
        f"- dry_run=false events: {dry_run_false}",
        f"- Dry-run status: {'all dry_run=true' if dry_run_false == 0 else 'dry-run safety violation detected'}",
        f"- Go/no-go recommendation: `{verdict}`",
        "",
        "## Timing Completeness",
        "",
        "| Timing field | Present | Missing | Mean ms | Min ms | Max ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    timing_stats = _timing_stats(commands)
    for field in TIMING_FIELDS:
        stats = timing_stats[field]
        lines.append(
            f"| {field} | {stats['present']} | {stats['missing']} | "
            f"{_fmt(stats['mean'])} | {_fmt(stats['min'])} | {_fmt(stats['max'])} |"
        )
    lines.extend(
        [
            "",
            "## Per-Action Timing",
            "",
            "| Action | Commands | Accepted | Mean lifecycle ms | Mean accepted-to-would-execute ms | Mean would-execute-to-completed ms | Mean simulated latency ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for action in action_names():
        rows = [command for command in commands if command.action == action]
        lines.append(
            f"| {action} | {len(rows)} | {sum(1 for row in rows if row.accepted)} | "
            f"{_fmt(_mean_timing(rows, 'total_dry_run_command_lifecycle_ms'))} | "
            f"{_fmt(_mean_timing(rows, 'accepted_to_would_execute_ms'))} | "
            f"{_fmt(_mean_timing(rows, 'would_execute_to_completed_ms'))} | "
            f"{_fmt(_mean_optional([row.simulated_latency_ms for row in rows]))} |"
        )
    lines.extend(
        [
            "",
            "## Joinability Check",
            "",
            "| Field | Present | Missing |",
            "| --- | ---: | ---: |",
            f"| run_id | {sum(1 for command in commands if command.run_id)} | {sum(1 for command in commands if not command.run_id)} |",
            f"| episode_id | {sum(1 for command in commands if command.episode_id)} | {sum(1 for command in commands if not command.episode_id)} |",
            f"| step | {sum(1 for command in commands if command.step is not None)} | {sum(1 for command in commands if command.step is None)} |",
            f"| final action join | {sum(1 for command in commands if command.final_action)} | {sum(1 for command in commands if not command.final_action)} |",
            f"| shield decision join | {sum(1 for command in commands if command.joined_to_shield_decision)} | {sum(1 for command in commands if command.accepted and command.shield_decision_id and not command.joined_to_shield_decision)} |",
            "",
            f"Missing action types: {', '.join(missing_actions) if missing_actions else 'None.'}",
            f"Rejected commands present: {'yes' if rejected else 'no'}",
            "",
            "## Missing Fields / Blockers",
            "",
        ]
    )
    blockers = _blockers(commands, validation)
    if blockers:
        for blocker in blockers:
            lines.append(f"- {blocker}")
    else:
        lines.append("- None. The dry-run log schema is ready for Pi dry-run deployment planning.")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This report analyses dry-run instrumentation only; it does not imply real HIL actuation.",
            "- Missing timing fields are reported as missing and are not fabricated.",
            "- Real Pi/Pico execution remains blocked until a separately reviewed implementation branch passes the go/no-go checklist.",
            "",
        ]
    )
    return "\n".join(lines)


def _timing_stats(commands: list[HILCalibrationCommand]) -> dict[str, dict[str, float | int | None]]:
    stats: dict[str, dict[str, float | int | None]] = {}
    for field in TIMING_FIELDS:
        values = [
            value
            for command in commands
            if (value := command.timing_values()[field]) is not None
        ]
        stats[field] = {
            "present": len(values),
            "missing": len(commands) - len(values),
            "mean": mean(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return stats


def _recommendation(commands: list[HILCalibrationCommand], validation: Any) -> str:
    if any(command.dry_run_false for command in commands):
        return "Not ready: dry-run safety violation"
    if validation.failures or validation.warnings:
        return "Not ready: trace validation failures"
    blockers = _blockers(commands, validation, include_trace=False, include_dry_run=False)
    if blockers:
        return "Not ready: missing timing/join fields"
    return "Ready for Pi dry-run deployment planning"


def _blockers(
    commands: list[HILCalibrationCommand],
    validation: Any,
    *,
    include_trace: bool = True,
    include_dry_run: bool = True,
) -> list[str]:
    blockers: list[str] = []
    if include_trace and (validation.failures or validation.warnings):
        blockers.append("Trace validation has failures or warnings.")
    if include_dry_run and any(command.dry_run_false for command in commands):
        blockers.append("At least one HIL event has dry_run=false.")
    if any(command.step is None or not command.run_id or not command.episode_id for command in commands):
        blockers.append("Some command IDs cannot be linked to run_id, episode_id, and step.")
    if any(not command.joined_to_action_event for command in commands):
        blockers.append("Some HIL commands cannot be joined to simulator action_executed events.")
    if any(command.accepted and not command.final_action for command in commands):
        blockers.append("Some accepted HIL commands cannot be joined to a final simulator action.")
    timing_stats = _timing_stats(commands)
    missing_timing = [field for field, stats in timing_stats.items() if stats["missing"]]
    if missing_timing:
        blockers.append(f"Missing timing fields: {', '.join(missing_timing)}.")
    missing_actions = sorted(set(action_names()) - {command.action for command in commands})
    if missing_actions:
        blockers.append(f"Missing action types in calibration matrix: {', '.join(missing_actions)}.")
    if any(not command.monotonic_lifecycle for command in commands):
        blockers.append("At least one command lifecycle has non-monotonic timestamps.")
    return blockers


def _mean_timing(commands: list[HILCalibrationCommand], field: str) -> float | None:
    values = [
        value for command in commands if (value := command.timing_values()[field]) is not None
    ]
    return mean(values) if values else None


def _mean_optional(values: list[int | float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return mean(present) if present else None


def _fmt(value: float | int | None) -> str:
    return "" if value is None else f"{float(value):.3f}"


def _delta_ms(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (_parse_timestamp(end) - _parse_timestamp(start)).total_seconds() * 1000.0


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
