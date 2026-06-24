"""Run a local HIL dry-run command smoke sequence.

No real system, network, firewall, service, GPIO, serial, or hardware commands
are executed by this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.envs.actions import ActionName
from rgacd.hil.command_schema import HILCommand
from rgacd.hil.dry_run_controller import DryRunHILController, DryRunLatencyConfig
from rgacd.hil.hil_logger import HILDryRunLogger
from rgacd.hil.safety_checks import run_safety_checks
from rgacd.hil.timestamping import deterministic_hil_timestamp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hil_dry_run.yaml")
    parser.add_argument("--output-dir", default="results/hil_dry_run/smoke")
    parser.add_argument("--actions", default=",".join(action.value for action in ActionName))
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()

    config = _load_config(args.config)
    settings = config["hil_dry_run"]
    if settings.get("allow_real_actuation"):
        raise RuntimeError("HIL dry-run script refuses allow_real_actuation=true")
    if settings.get("dry_run") is not True:
        raise RuntimeError("HIL dry-run script requires dry_run=true")

    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "hil_dry_run.jsonl"
    actions = _selected_actions(args.actions, args.steps)
    latency = settings["simulated_latency"]
    controller = DryRunHILController(
        DryRunLatencyConfig(
            command_receive_ms=int(latency["command_receive_ms"]),
            would_execute_ms=int(latency["would_execute_ms"]),
            completion_ms=int(latency["completion_ms"]),
        )
    )
    run_id = "hil_dry_run_smoke"
    episode_id = "episode_000"
    results = []
    rejected = 0

    with HILDryRunLogger(log_path) as logger:
        for step, action in enumerate(actions):
            command = HILCommand(
                command_id=f"hil-{step:03d}-{action.lower()}",
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                action=action,
                target=_target_for_action(action),
                issued_by="run_hil_dry_run",
                dry_run=True,
                created_at=deterministic_hil_timestamp(step, 0),
                metadata={"source": "smoke", "no_real_command_executed": True},
            )
            logger.log_command_created(command)
            received_at = deterministic_hil_timestamp(step, int(latency["command_receive_ms"]))
            logger.log_command_received(command, received_at)
            safety = run_safety_checks(
                command,
                allowed_targets=settings["allowed_targets"],
                reject_public_targets=bool(settings["safety"]["reject_public_targets"]),
                require_dry_run=bool(settings["safety"]["require_dry_run"]),
                require_local_target=bool(settings["safety"]["require_local_target"]),
            )
            if not safety.passed:
                rejected += 1
                logger.log_command_rejected(command, rejected_at=received_at, safety=safety)
                continue
            result = controller.handle_command(command)
            logger.log_command_accepted(command, result, safety)
            logger.log_would_execute(command, result)
            logger.log_dry_run_completed(command, result)
            results.append(result)
        logger.log_episode_finished(
            run_id=run_id,
            episode_id=episode_id,
            step=len(actions),
            timestamp=deterministic_hil_timestamp(len(actions), 0),
        )

    summary = _summary(
        output_dir=output_dir,
        log_path=log_path,
        accepted_results=results,
        rejected_count=rejected,
    )
    (output_dir / "hil_dry_run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "hil_dry_run_summary.md").write_text(
        _render_summary(summary), encoding="utf-8"
    )
    print(f"Wrote {log_path}")
    print(f"Wrote {output_dir / 'hil_dry_run_summary.md'}")
    print("No real commands were executed.")


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _selected_actions(actions_arg: str, steps: int) -> list[str]:
    requested = [item.strip() for item in actions_arg.split(",") if item.strip()]
    if not requested:
        requested = [action.value for action in ActionName]
    unknown = [action for action in requested if action not in {item.value for item in ActionName}]
    if unknown:
        raise ValueError(f"Unknown HIL dry-run action(s): {unknown}")
    return requested[:steps]


def _target_for_action(action: str) -> str:
    if action in {ActionName.RATE_LIMIT_SOURCE.value, ActionName.BLOCK_SOURCE_TEMP.value}:
        return "synthetic_source"
    if action in {ActionName.RESTART_SERVICE.value, ActionName.SAFE_MODE.value, ActionName.INCREASE_MONITORING.value}:
        return "lab_service"
    return "lab_namespace"


def _summary(
    *,
    output_dir: Path,
    log_path: Path,
    accepted_results: list[Any],
    rejected_count: int,
) -> dict[str, Any]:
    latencies = [int(result.simulated_latency_ms) for result in accepted_results]
    return {
        "dry_run_only": True,
        "no_real_commands_executed": True,
        "accepted_count": len(accepted_results),
        "rejected_count": rejected_count,
        "command_count": len(accepted_results) + rejected_count,
        "latency_min_ms": min(latencies) if latencies else None,
        "latency_max_ms": max(latencies) if latencies else None,
        "log_path": str(log_path),
        "output_dir": str(output_dir),
        "safety_checks_passed": rejected_count == 0,
    }


def _render_summary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# HIL Dry-Run Summary",
            "",
            "No real commands were executed.",
            "",
            f"Dry-run only: {summary['dry_run_only']}",
            f"Command count: {summary['command_count']}",
            f"Accepted count: {summary['accepted_count']}",
            f"Rejected count: {summary['rejected_count']}",
            f"Simulated latency range: {summary['latency_min_ms']}-{summary['latency_max_ms']} ms",
            f"Output log path: `{summary['log_path']}`",
            f"Safety checks passed: {summary['safety_checks_passed']}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
