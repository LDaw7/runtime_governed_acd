"""Run a Pi-safe local HIL dry-run command sequence.

This script records dry-run command lifecycle events only. It never executes
firewall, traffic-control, service, namespace, GPIO, serial, network, Pico,
Jetson, or hardware commands.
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
from rgacd.hil.pi_runtime_checks import hil_settings, run_pi_runtime_checks
from rgacd.hil.safety_checks import run_safety_checks
from rgacd.hil.timestamping import deterministic_hil_timestamp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hil_dry_run.yaml")
    parser.add_argument("--output-dir", default="results/hil_dry_run/pi_local_script/smoke")
    parser.add_argument("--actions", default=",".join(action.value for action in ActionName))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--device-label", default="pi_dry_run_local")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-pi", action="store_true", dest="require_pi")
    mode.add_argument("--no-require-pi", action="store_false", dest="require_pi")
    parser.set_defaults(require_pi=False)
    args = parser.parse_args()

    config = _load_config(args.config)
    settings = hil_settings(config)
    runtime = run_pi_runtime_checks(config, require_pi=bool(args.require_pi))
    if not runtime.passed:
        raise RuntimeError(f"Pi dry-run runtime checks failed: {', '.join(runtime.failures)}")

    output_dir = Path(args.output_dir)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "pi_hil_dry_run.jsonl"
    actions = _selected_actions(args.actions, args.steps)
    latency = settings["simulated_latency"]
    controller = DryRunHILController(
        DryRunLatencyConfig(
            command_receive_ms=int(latency["command_receive_ms"]),
            would_execute_ms=int(latency["would_execute_ms"]),
            completion_ms=int(latency["completion_ms"]),
        )
    )
    run_id = f"{args.device_label}_smoke"
    episode_id = "episode_000"
    results = []
    rejected = 0
    safety_failures: list[str] = []

    with HILDryRunLogger(log_path) as logger:
        for step, action in enumerate(actions):
            command = HILCommand(
                command_id=f"{args.device_label}:hil:{step:03d}:{action.lower()}",
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                action=action,
                target=_target_for_action(action),
                issued_by="run_pi_hil_dry_run_local",
                dry_run=True,
                created_at=deterministic_hil_timestamp(step, 0),
                metadata={
                    "source": "pi_local_script",
                    "device_label": args.device_label,
                    "no_real_command_executed": True,
                },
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
                safety_failures.extend(safety.reasons)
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
        safety_failures=safety_failures,
        device_label=args.device_label,
        platform_info=runtime.metadata,
        runtime_warnings=runtime.warnings,
    )
    (output_dir / "pi_hil_dry_run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "pi_hil_dry_run_summary.md").write_text(
        _render_summary(summary), encoding="utf-8"
    )
    print(f"Wrote {log_path}")
    print(f"Wrote {output_dir / 'pi_hil_dry_run_summary.md'}")
    print("No real commands were executed.")


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _selected_actions(actions_arg: str, steps: int) -> list[str]:
    requested = [item.strip() for item in actions_arg.split(",") if item.strip()]
    if not requested:
        requested = [action.value for action in ActionName]
    unknown = [action for action in requested if action not in {item.value for item in ActionName}]
    if unknown:
        raise ValueError(f"Unknown Pi HIL dry-run action(s): {unknown}")
    return requested[:steps]


def _target_for_action(action: str) -> str:
    if action in {ActionName.RATE_LIMIT_SOURCE.value, ActionName.BLOCK_SOURCE_TEMP.value}:
        return "synthetic_source"
    if action in {
        ActionName.RESTART_SERVICE.value,
        ActionName.SAFE_MODE.value,
        ActionName.INCREASE_MONITORING.value,
    }:
        return "lab_service"
    return "lab_namespace"


def _summary(
    *,
    output_dir: Path,
    log_path: Path,
    accepted_results: list[Any],
    rejected_count: int,
    safety_failures: list[str],
    device_label: str,
    platform_info: dict[str, Any],
    runtime_warnings: list[str],
) -> dict[str, Any]:
    latencies = [int(result.simulated_latency_ms) for result in accepted_results]
    return {
        "dry_run_only": True,
        "no_real_commands_executed": True,
        "device_label": device_label,
        "platform_info": platform_info,
        "python_version": platform_info.get("python_version"),
        "accepted_count": len(accepted_results),
        "rejected_count": rejected_count,
        "command_count": len(accepted_results) + rejected_count,
        "latency_min_ms": min(latencies) if latencies else None,
        "latency_max_ms": max(latencies) if latencies else None,
        "log_path": str(log_path),
        "output_dir": str(output_dir),
        "safety_checks_passed": rejected_count == 0 and not safety_failures,
        "safety_failures": sorted(set(safety_failures)),
        "runtime_warnings": list(runtime_warnings),
    }


def _render_summary(summary: dict[str, Any]) -> str:
    platform_info = summary["platform_info"]
    return "\n".join(
        [
            "# Pi HIL Dry-Run Summary",
            "",
            "No real commands were executed.",
            "",
            f"Dry-run only: {summary['dry_run_only']}",
            f"Device label: {summary['device_label']}",
            f"OS: {platform_info.get('os')}",
            f"Architecture: {platform_info.get('architecture')}",
            f"Python version: {summary['python_version']}",
            f"Hostname: {platform_info.get('hostname')}",
            f"Raspberry Pi likely detected: {platform_info.get('raspberry_pi_likely')}",
            f"Command count: {summary['command_count']}",
            f"Accepted count: {summary['accepted_count']}",
            f"Rejected count: {summary['rejected_count']}",
            f"Simulated latency range: {summary['latency_min_ms']}-{summary['latency_max_ms']} ms",
            f"Output log path: `{summary['log_path']}`",
            f"Safety checks passed: {summary['safety_checks_passed']}",
            f"Runtime warnings: {', '.join(summary['runtime_warnings']) if summary['runtime_warnings'] else 'None'}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
