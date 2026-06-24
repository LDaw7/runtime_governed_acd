"""Run the local dummy-process sandbox backend."""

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

from rgacd.hil.local_dummy_process_backend import (  # noqa: E402
    DUMMY_ACTIONS,
    LocalDummyCommand,
    LocalDummyProcessConfig,
    LocalDummyResult,
    cleanup_owned_process,
    execute_dummy_command,
    is_process_running,
    load_dummy_process_config,
)
from rgacd.logging.schema import deterministic_timestamp, validate_event  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local_dummy_process_backend.yaml")
    parser.add_argument("--output-dir", default="results/local_dummy_process_backend/")
    args = parser.parse_args()

    config = load_dummy_process_config(args.config)
    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if config.allow_test_local_dummy_approval:
        _prepare_fixture_sandbox(config.sandbox_root)

    commands = _fixture_commands() if config.allow_test_local_dummy_approval else _default_commands()
    results: list[LocalDummyResult] = []
    events: list[dict[str, Any]] = []
    try:
        for index, command in enumerate(commands):
            result = execute_dummy_command(command, config, step=index)
            results.append(result)
            events.extend(result.lifecycle_events)
    finally:
        if config.allow_test_local_dummy_approval and is_process_running(config):
            cleanup_owned_process(config)

    events.append(
        {
            "run_id": "local_dummy_process_backend",
            "episode_id": "episode_000",
            "step": len(commands),
            "timestamp": deterministic_timestamp(len(commands)),
            "component": "local_dummy_process",
            "event_type": "episode_finished",
            "payload": {
                "steps": len(commands),
                "dry_run": config.dry_run,
                "real_actuation": False,
                "local_sandbox_action": False,
            },
        }
    )
    _assert_safe(results, events, config)

    log_path = logs_dir / "local_dummy_process_backend_events.jsonl"
    with log_path.open("w", encoding="utf-8") as handle:
        for event in events:
            validate_event(event)
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")

    summary = _summary(results, events, config, log_path)
    json_path = output_dir / "local_dummy_process_backend_report.json"
    md_path = output_dir / "local_dummy_process_backend_report.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")

    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    print(f"Local dummy-process commands: {summary['command_count']}")
    print(f"Local sandbox action events: {summary['local_sandbox_action_event_count']}")
    print(f"Real actuation events: {summary['real_actuation_event_count']}")
    print(f"Process running after run: {summary['process_running_after_run']}")


def _default_commands() -> list[LocalDummyCommand]:
    return [
        LocalDummyCommand.synthetic(action, index=index)
        for index, action in enumerate(DUMMY_ACTIONS)
    ]


def _fixture_commands() -> list[LocalDummyCommand]:
    sequence = [
        "DUMMY_START",
        "DUMMY_VERIFY_RUNNING",
        "DUMMY_STOP",
        "DUMMY_VERIFY_STOPPED",
        "DUMMY_RESTART",
        "DUMMY_FORCE_CLEANUP",
        "DUMMY_VERIFY_STOPPED",
    ]
    return [LocalDummyCommand.synthetic(action, index=index) for index, action in enumerate(sequence)]


def _prepare_fixture_sandbox(sandbox_root: Path) -> None:
    sandbox_root.mkdir(parents=True, exist_ok=True)
    root = sandbox_root.resolve(strict=False)
    for child in root.iterdir():
        if child.is_symlink() or child.is_file():
            child.unlink()


def _assert_safe(
    results: list[LocalDummyResult],
    events: list[dict[str, Any]],
    config: LocalDummyProcessConfig,
) -> None:
    if any(result.real_actuation for result in results):
        raise SystemExit("critical failure: dummy result attempted real_actuation=true")
    if any(event.get("payload", {}).get("real_actuation") is True for event in events):
        raise SystemExit("critical failure: dummy event attempted real_actuation=true")
    forbidden_fields = {
        "raw_command",
        "system_command",
        "shell_command",
        "firewall_command",
        "traffic_control_command",
        "service_command",
        "network_command",
    }
    for event in events:
        payload = event.get("payload", {})
        if forbidden_fields & set(payload):
            raise SystemExit("critical failure: forbidden executable command field emitted")
        if payload.get("shell") is True:
            raise SystemExit("critical failure: shell execution flag emitted")
    if not config.allow_test_local_dummy_approval:
        if any(result.local_sandbox_action for result in results):
            raise SystemExit("critical failure: default config performed local dummy action")
        if any(event.get("payload", {}).get("local_sandbox_action") is True for event in events):
            raise SystemExit("critical failure: default config emitted local_sandbox_action=true")
    if is_process_running(config):
        raise SystemExit("critical failure: local dummy process remains running")


def _summary(
    results: list[LocalDummyResult],
    events: list[dict[str, Any]],
    config: LocalDummyProcessConfig,
    log_path: Path,
) -> dict[str, Any]:
    event_counts = _event_counts(events)
    return {
        "command_count": len(results),
        "blocked_actions": [result.dummy_action for result in results if result.blocked],
        "allowed_actions": [result.dummy_action for result in results if result.allowed],
        "reason_counts": _reason_counts(results),
        "event_counts": event_counts,
        "process_start_count": event_counts.get("local_dummy_process_started", 0),
        "process_stop_count": event_counts.get("local_dummy_process_stopped", 0),
        "process_cleanup_count": event_counts.get("local_dummy_process_cleanup_completed", 0),
        "orphan_count": event_counts.get("local_dummy_process_orphan_detected", 0),
        "local_sandbox_action_result_count": sum(1 for result in results if result.local_sandbox_action),
        "local_sandbox_action_event_count": sum(1 for event in events if event.get("payload", {}).get("local_sandbox_action") is True),
        "real_actuation_result_count": sum(1 for result in results if result.real_actuation),
        "real_actuation_event_count": sum(1 for event in events if event.get("payload", {}).get("real_actuation") is True),
        "process_running_after_run": is_process_running(config),
        "sandbox_root": str(config.sandbox_root),
        "sandbox_files_after_run": _sandbox_files(config.sandbox_root),
        "approval_status": sorted({result.approval_status for result in results}),
        "readiness_status": sorted({result.readiness_status for result in results}),
        "test_fixture_mode": config.allow_test_local_dummy_approval,
        "log_path": str(log_path),
        "results": [result.to_dict() for result in results],
    }


def _reason_counts(results: list[LocalDummyResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for reason in result.reason_codes:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type"))
        counts[event_type] = counts.get(event_type, 0) + 1
    return counts


def _sandbox_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    base = root.resolve(strict=False)
    return sorted(str(path.resolve(strict=False).relative_to(base)) for path in base.rglob("*") if path.is_file())


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Local Dummy-Process Backend Report",
        "",
        "This report covers local dummy-process sandbox actions only. It is not real HIL actuation evidence.",
        "",
        f"- Commands tested: {summary['command_count']}",
        f"- Test fixture mode: {str(summary['test_fixture_mode']).lower()}",
        f"- Blocked actions: {', '.join(summary['blocked_actions']) if summary['blocked_actions'] else 'None'}",
        f"- Allowed dummy actions: {', '.join(summary['allowed_actions']) if summary['allowed_actions'] else 'None'}",
        f"- Process starts: {summary['process_start_count']}",
        f"- Process stops: {summary['process_stop_count']}",
        f"- Process cleanups: {summary['process_cleanup_count']}",
        f"- Orphan detections: {summary['orphan_count']}",
        f"- Process running after run: {str(summary['process_running_after_run']).lower()}",
        f"- Local sandbox action result count: {summary['local_sandbox_action_result_count']}",
        f"- Local sandbox action event count: {summary['local_sandbox_action_event_count']}",
        f"- Real actuation result count: {summary['real_actuation_result_count']}",
        f"- Real actuation event count: {summary['real_actuation_event_count']}",
        f"- Approval status: {', '.join(summary['approval_status'])}",
        f"- Readiness status: {', '.join(summary['readiness_status'])}",
        f"- Sandbox root: `{summary['sandbox_root']}`",
        f"- Sandbox files after run: {', '.join(summary['sandbox_files_after_run']) if summary['sandbox_files_after_run'] else 'None'}",
        f"- Log path: `{summary['log_path']}`",
        "",
        "Real HIL remains blocked.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
