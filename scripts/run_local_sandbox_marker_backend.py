"""Run the local sandbox marker backend."""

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

from rgacd.hil.local_sandbox_marker_backend import (  # noqa: E402
    LocalSandboxMarkerCommand,
    LocalSandboxMarkerResult,
    execute_marker_command,
    load_marker_config,
)
from rgacd.logging.schema import deterministic_timestamp, validate_event  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local_sandbox_marker_backend.yaml")
    parser.add_argument("--output-dir", default="results/local_sandbox_marker_backend/")
    args = parser.parse_args()

    config = load_marker_config(args.config)
    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if config.allow_test_local_sandbox_approval:
        _prepare_test_fixture_sandbox(config.sandbox_root)

    commands = _test_fixture_commands() if config.allow_test_local_sandbox_approval else _default_commands()
    results: list[LocalSandboxMarkerResult] = []
    events: list[dict[str, Any]] = []
    for index, command in enumerate(commands):
        result = execute_marker_command(command, config, step=index)
        results.append(result)
        events.extend(result.lifecycle_events)

    events.append(
        {
            "run_id": "local_sandbox_marker_backend",
            "episode_id": "episode_000",
            "step": len(commands),
            "timestamp": deterministic_timestamp(len(commands)),
            "component": "local_sandbox_marker",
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

    log_path = logs_dir / "local_sandbox_marker_backend_events.jsonl"
    with log_path.open("w", encoding="utf-8") as handle:
        for event in events:
            validate_event(event)
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")

    summary = _summary(results, events, config, log_path)
    json_path = output_dir / "local_sandbox_marker_backend_report.json"
    md_path = output_dir / "local_sandbox_marker_backend_report.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")

    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {log_path}")
    print(f"Local sandbox marker commands: {summary['command_count']}")
    print(f"Local sandbox action events: {summary['local_sandbox_action_event_count']}")
    print(f"Real actuation events: {summary['real_actuation_event_count']}")


def _default_commands() -> list[LocalSandboxMarkerCommand]:
    return [
        LocalSandboxMarkerCommand.synthetic("MARKER_CREATE", "blocked_marker.txt", index=0),
        LocalSandboxMarkerCommand.synthetic("MARKER_TOUCH", "blocked_marker.txt", index=1),
        LocalSandboxMarkerCommand.synthetic("MARKER_VERIFY_PRESENT", "blocked_marker.txt", index=2),
        LocalSandboxMarkerCommand.synthetic("MARKER_DELETE", "blocked_marker.txt", index=3),
        LocalSandboxMarkerCommand.synthetic("MARKER_VERIFY_ABSENT", "blocked_marker.txt", index=4),
    ]


def _test_fixture_commands() -> list[LocalSandboxMarkerCommand]:
    marker = "fixture_marker.txt"
    return [
        LocalSandboxMarkerCommand.synthetic("MARKER_CREATE", marker, index=0),
        LocalSandboxMarkerCommand.synthetic("MARKER_TOUCH", marker, index=1),
        LocalSandboxMarkerCommand.synthetic("MARKER_VERIFY_PRESENT", marker, index=2),
        LocalSandboxMarkerCommand.synthetic("MARKER_DELETE", marker, index=3),
        LocalSandboxMarkerCommand.synthetic("MARKER_VERIFY_ABSENT", marker, index=4),
    ]


def _prepare_test_fixture_sandbox(sandbox_root: Path) -> None:
    sandbox_root.mkdir(parents=True, exist_ok=True)
    root = sandbox_root.resolve(strict=False)
    for child in root.iterdir():
        if child.is_symlink():
            child.unlink()
        elif child.is_file():
            child.unlink()


def _assert_safe(
    results: list[LocalSandboxMarkerResult],
    events: list[dict[str, Any]],
    config,
) -> None:
    if any(result.real_actuation for result in results):
        raise SystemExit("critical failure: marker result attempted real_actuation=true")
    if any(event.get("payload", {}).get("real_actuation") is True for event in events):
        raise SystemExit("critical failure: marker event attempted real_actuation=true")
    forbidden_fields = {"executable_command", "raw_command", "system_command", "sudo_command", "shell_command"}
    for event in events:
        if forbidden_fields & set(event.get("payload", {})):
            raise SystemExit("critical failure: executable command field emitted")
    if not config.allow_test_local_sandbox_approval:
        if any(result.local_sandbox_action for result in results):
            raise SystemExit("critical failure: default config performed local sandbox action")
        if any(event.get("payload", {}).get("local_sandbox_action") is True for event in events):
            raise SystemExit("critical failure: default config emitted local_sandbox_action=true")
        marker_files = [path for path in config.sandbox_root.rglob("*") if path.is_file()] if config.sandbox_root.exists() else []
        if marker_files:
            raise SystemExit("critical failure: default config created marker files")


def _summary(
    results: list[LocalSandboxMarkerResult],
    events: list[dict[str, Any]],
    config,
    log_path: Path,
) -> dict[str, Any]:
    return {
        "command_count": len(results),
        "blocked_actions": [result.marker_action for result in results if result.blocked],
        "allowed_actions": [result.marker_action for result in results if result.allowed],
        "reason_counts": _reason_counts(results),
        "local_sandbox_action_result_count": sum(1 for result in results if result.local_sandbox_action),
        "local_sandbox_action_event_count": sum(1 for event in events if event.get("payload", {}).get("local_sandbox_action") is True),
        "real_actuation_result_count": sum(1 for result in results if result.real_actuation),
        "real_actuation_event_count": sum(1 for event in events if event.get("payload", {}).get("real_actuation") is True),
        "sandbox_root": str(config.sandbox_root),
        "sandbox_files_after_run": _sandbox_files(config.sandbox_root),
        "approval_status": sorted({result.approval_status for result in results}),
        "readiness_status": sorted({result.readiness_status for result in results}),
        "test_fixture_mode": config.allow_test_local_sandbox_approval,
        "log_path": str(log_path),
        "results": [result.to_dict() for result in results],
    }


def _reason_counts(results: list[LocalSandboxMarkerResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for reason in result.reason_codes:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _sandbox_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    base = root.resolve(strict=False)
    return sorted(str(path.resolve(strict=False).relative_to(base)) for path in base.rglob("*") if path.is_file())


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Local Sandbox Marker Backend Report",
        "",
        "This report covers local sandbox marker actions only. It is not real HIL actuation evidence.",
        "",
        f"- Commands tested: {summary['command_count']}",
        f"- Test fixture mode: {str(summary['test_fixture_mode']).lower()}",
        f"- Blocked actions: {', '.join(summary['blocked_actions']) if summary['blocked_actions'] else 'None'}",
        f"- Allowed marker actions: {', '.join(summary['allowed_actions']) if summary['allowed_actions'] else 'None'}",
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
