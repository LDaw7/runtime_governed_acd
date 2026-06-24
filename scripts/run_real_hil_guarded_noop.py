"""Run the guarded no-op real-HIL scaffold."""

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

from rgacd.envs.actions import ActionName
from rgacd.hil.real_hil_guard import (
    RealHilCommand,
    RealHilGuardResult,
    evaluate_real_hil_guard,
    load_guard_config,
)
from rgacd.logging.schema import deterministic_timestamp, validate_event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real_hil_guarded_noop.yaml")
    parser.add_argument("--output-dir", default="results/real_hil_guarded_noop/")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    config = load_guard_config(args.config)
    actions = [action.value for action in ActionName]
    results: list[RealHilGuardResult] = []
    events: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        command = RealHilCommand.synthetic(action, index=index)
        result = evaluate_real_hil_guard(command, config, step=index)
        results.append(result)
        events.extend(result.lifecycle_events)

    events.append(
        {
            "run_id": "real_hil_guarded_noop",
            "episode_id": "episode_000",
            "step": len(actions),
            "timestamp": deterministic_timestamp(len(actions)),
            "component": "real_hil_guard",
            "event_type": "episode_finished",
            "payload": {"steps": len(actions), "dry_run": True, "real_actuation": False},
        }
    )

    _assert_safe(results, events, config.approval_file)

    log_path = logs_dir / "real_hil_guarded_noop_events.jsonl"
    with log_path.open("w", encoding="utf-8") as handle:
        for event in events:
            validate_event(event)
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")

    summary = _summary(results, events, log_path)
    json_path = output_dir / "real_hil_guarded_noop_report.json"
    md_path = output_dir / "real_hil_guarded_noop_report.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")

    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    print(f"Guarded no-op commands: {summary['command_count']}")
    print(f"Real actuation events: {summary['real_actuation_event_count']}")


def _assert_safe(
    results: list[RealHilGuardResult], events: list[dict[str, Any]], approval_file: Path
) -> None:
    if any(result.real_actuation for result in results):
        raise SystemExit("critical failure: guard result attempted real actuation")
    if any(event.get("payload", {}).get("real_actuation") is True for event in events):
        raise SystemExit("critical failure: lifecycle event attempted real actuation")
    if not approval_file.exists() and any(result.approval_status != "missing" for result in results):
        raise SystemExit("critical failure: approval template or absent approval was treated as approval")
    forbidden_command_fields = {"executable_command", "raw_command", "system_command"}
    for event in events:
        if forbidden_command_fields & set(event.get("payload", {})):
            raise SystemExit("critical failure: executable command field emitted")


def _summary(
    results: list[RealHilGuardResult], events: list[dict[str, Any]], log_path: Path
) -> dict[str, Any]:
    blocked_actions = [result.action for result in results if result.blocked]
    noop_lifecycle = [
        result.command_id
        for result in results
        if any(event["event_type"] == "action_completed_noop_lifecycle_only" for event in result.lifecycle_events)
    ]
    return {
        "command_count": len(results),
        "blocked_actions": blocked_actions,
        "noop_lifecycle_command_ids": noop_lifecycle,
        "approval_status": sorted({result.approval_status for result in results}),
        "readiness_status": sorted({result.readiness_status for result in results}),
        "real_actuation_result_count": sum(1 for result in results if result.real_actuation),
        "real_actuation_event_count": sum(1 for event in events if event.get("payload", {}).get("real_actuation") is True),
        "all_real_actuation_blocked": all(result.blocked and not result.real_actuation for result in results),
        "log_path": str(log_path),
        "results": [result.to_dict() for result in results],
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Guarded No-Op Real-HIL Report",
        "",
        "This report is guard/lifecycle evidence only. No real actuation occurred.",
        "",
        f"- Commands tested: {summary['command_count']}",
        f"- Blocked actions: {', '.join(summary['blocked_actions'])}",
        f"- NO_OP lifecycle-only command count: {len(summary['noop_lifecycle_command_ids'])}",
        f"- Approval status: {', '.join(summary['approval_status'])}",
        f"- Readiness status: {', '.join(summary['readiness_status'])}",
        f"- Real actuation result count: {summary['real_actuation_result_count']}",
        f"- Real actuation event count: {summary['real_actuation_event_count']}",
        f"- Log path: `{summary['log_path']}`",
        "",
        "Real HIL remains blocked.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
