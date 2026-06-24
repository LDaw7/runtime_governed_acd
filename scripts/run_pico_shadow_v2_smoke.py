"""Paired control/shadow Pico shadow v2 harness (smoke / matrix / fault replay).

Default mode is no-device: synthetic witness votes, never opening a serial
device. It runs paired control and shadow episodes through the real
``run_episode`` (optionally across a matrix of cells), then writes the parity
diff, observability report, trace validation, and manifest. A zero-drift result
is observability evidence only: it proves the shadow witnesses did not alter the
software lifecycle.

Physical mode (``device_execution: true`` AND ``allow_device_query: true``)
queries real witnesses over serial and is intended to run on the Raspberry Pi
with attached Picos. It is gated and must be run deliberately on that host; see
``docs/PICO_SHADOW_V2_PHYSICAL_RUN_RUNBOOK.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.pico_shadow_v2_comparator import (
    compare_paired_runs,
    write_comparison_outputs,
)
from rgacd.analysis.pico_shadow_v2_observability_report import analyse_pico_shadow_v2_logs
from rgacd.analysis.trace_validator import validate_log_path, write_validation_outputs
from rgacd.experiments.config import load_yaml
from rgacd.experiments.runner import (
    build_agent,
    build_environment,
    build_shield,
    run_episode,
)
from rgacd.experiments.seeding import make_run_id
from rgacd.hardware.simulated_actuator import SimulatedActuator
from rgacd.hil.pico_shadow_v2_inventory import validate_fixed_witness_inventory
from rgacd.hil.pico_shadow_v2_observability import HostMonotonicShadowBridge
from rgacd.logging.jsonl_logger import JSONLLogger
from rgacd.results.pico_shadow_v2_manifest import write_pico_shadow_v2_manifest


V2_SOURCE_FILES = [
    "src/rgacd/hil/pico_shadow_v2_inventory.py",
    "src/rgacd/hil/pico_shadow_v2_observability.py",
    "src/rgacd/analysis/pico_shadow_v2_comparator.py",
    "src/rgacd/analysis/pico_shadow_v2_observability_report.py",
    "src/rgacd/results/pico_shadow_v2_manifest.py",
    "src/rgacd/safety/pico_shadow_v2_path_audit.py",
]

HARNESS_SOURCE_FILES = [
    "scripts/run_pico_shadow_v2_smoke.py",
    "src/rgacd/experiments/runner.py",
]

GUARDED_LIFECYCLE_SOURCE_FILES = [
    "src/rgacd/agents/rl_stub.py",
    "src/rgacd/envs/base_env.py",
    "src/rgacd/envs/degraded_wrapper.py",
    "src/rgacd/shield/shield.py",
]

def _role_from_port(port: str, roles: list[str], role_by_port: dict[str, str]) -> str:
    if port in role_by_port:
        return role_by_port[port]
    for role in roles:
        if role in port:
            return role
    return roles[0] if roles else "unknown"


def _make_synthetic_vote_fn(
    profile: str, roles: list[str], role_by_port: dict[str, str]
):
    def synthetic_vote(port: str, **kwargs):
        role = _role_from_port(port, roles, role_by_port)
        if profile == "fault_mixed":
            if role == "action_rate":
                return None  # timeout path
            if role == "service_health":
                return {"role": role, "status": "MALFORMED", "parse_ok": False, "latency_ms": 12, "dry_run": True}
            status = "UNSAFE" if role == "noisy_witness" else "SAFE"
        elif profile == "core_safe_noisy_unsafe":
            status = "UNSAFE" if role == "noisy_witness" else "SAFE"
        else:
            status = "SAFE"
        return {"role": role, "status": status, "safe": status == "SAFE", "latency_ms": 11, "dry_run": True}

    return synthetic_vote


def _run_arm(
    arm_dir: Path,
    *,
    run_name: str,
    cell_name: str,
    env_name: str,
    agent_name: str,
    shield_variant: str,
    seed: int,
    max_steps: int,
    episode_length: int,
    attack_start_step: int,
    bridge: HostMonotonicShadowBridge | None,
    environment_config: str | None = None,
    shield_config: str | None = None,
    shield_overrides: dict | None = None,
) -> None:
    logs_dir = arm_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    arm = "shadow" if bridge is not None else "control"
    run_id = make_run_id(run_name, cell_name, arm, env_name, agent_name, str(seed))
    if environment_config:
        env, condition = build_environment(ROOT / environment_config)
    else:
        from rgacd.envs.base_env import BaseEnvConfig, CyberDefenceEnv

        env = CyberDefenceEnv(
            BaseEnvConfig(episode_length=episode_length, attack_start_step=attack_start_step)
        )
        condition = env_name
    shield = build_shield(
        ROOT / shield_config if shield_config else None,
        shield_overrides,
    )
    metadata = {
        "experiment": run_name,
        "cell": cell_name,
        "condition": condition,
        "environment": condition,
        "agent": agent_name,
        "base_agent": agent_name,
        "shield_variant": shield_variant,
        "seed": seed,
        "episode": 0,
    }
    with JSONLLogger(logs_dir / f"{run_id}.jsonl") as logger:
        run_episode(
            env=env,
            agent=build_agent(agent_name),
            shield=shield,
            actuator=SimulatedActuator(),
            pico_shadow_v2=bridge,
            logger=logger,
            run_id=run_id,
            episode_id="episode_000",
            seed=seed,
            max_steps=max_steps,
            metadata=metadata,
        )


def _shadow_bridge(
    inventory,
    *,
    device: bool,
    profile: str,
    roles: list[str],
    role_by_port: dict[str, str],
    command: str,
):
    if device:
        # Real serial query (Pico-attached host only). pico_serial is imported
        # lazily so no-device runs never import the device transport.
        return HostMonotonicShadowBridge(inventory, command=command)
    return HostMonotonicShadowBridge(
        inventory,
        query_vote_fn=_make_synthetic_vote_fn(profile, roles, role_by_port),
        command=command,
    )


def run_smoke(config_path: str | Path, output_dir: str | Path | None = None):
    cfg = load_yaml(config_path)["pico_shadow_v2_smoke"]
    inventory = cfg["pico_shadow_v2_witness_inventory"]
    validation = validate_fixed_witness_inventory(inventory)
    if not validation.ok:
        raise SystemExit("Reviewed inventory invalid: " + "; ".join(validation.errors))
    roles = [w.role for w in validation.witnesses]
    role_by_port = {w.port: w.role for w in validation.witnesses}

    device = bool(cfg.get("device_execution"))
    if device and not cfg.get("allow_device_query"):
        raise SystemExit("device_execution requires allow_device_query: true (explicit device authorization)")

    out = Path(output_dir or cfg.get("output_dir", "results/pico_shadow_v2_observability_smoke"))
    control_dir = out / "control"
    shadow_dir = out / "shadow"
    env_cfg = cfg.get("environment", {})
    run_name = cfg.get("name", "pico_shadow_v2_observability")
    command = cfg.get("query_command", "QUERY")
    defaults = {
        "env_name": env_cfg.get("name", "clean_simulation"),
        "environment_config": cfg.get("environment_config"),
        "episode_length": int(env_cfg.get("episode_length", 6)),
        "attack_start_step": int(env_cfg.get("attack_start_step", 99)),
        "agent": cfg.get("agent", "no_defence"),
        "shield_variant": cfg.get("shield_variant", "no_shield"),
        "shield_config": cfg.get("shield_config"),
        "shield_overrides": cfg.get("shield_overrides", {}),
        "synthetic_vote_profile": cfg.get("synthetic_vote_profile", "core_safe_noisy_unsafe"),
        "max_steps": int(cfg.get("max_steps", env_cfg.get("episode_length", 6))),
        "seeds": [int(s) for s in cfg.get("seeds", [1])],
    }
    cells = cfg.get("cells") or [{"name": defaults["agent"]}]

    for cell in cells:
        merged = {**defaults, **cell}
        cell_env = cell.get("environment", {})
        env_name = cell_env.get("name", merged["env_name"])
        episode_length = int(cell_env.get("episode_length", merged["episode_length"]))
        attack_start_step = int(cell_env.get("attack_start_step", merged["attack_start_step"]))
        agent_name = merged.get("agent", "no_defence")
        cell_name = str(merged.get("name", agent_name))
        shield_variant = merged.get("shield_variant", "no_shield")
        environment_config = merged.get("environment_config")
        shield_config = merged.get("shield_config")
        shield_overrides = merged.get("shield_overrides", {})
        if not isinstance(shield_overrides, dict):
            raise ValueError("shield_overrides must be a mapping")
        profile = merged.get("synthetic_vote_profile", "core_safe_noisy_unsafe")
        max_steps = int(merged.get("max_steps", episode_length))
        for seed in merged["seeds"]:
            seed = int(seed)
            common = dict(
                run_name=run_name,
                cell_name=cell_name,
                env_name=env_name,
                agent_name=agent_name,
                shield_variant=shield_variant,
                seed=seed,
                max_steps=max_steps,
                episode_length=episode_length,
                attack_start_step=attack_start_step,
                environment_config=environment_config,
                shield_config=shield_config,
                shield_overrides=shield_overrides,
            )
            _run_arm(control_dir, bridge=None, **common)
            bridge = _shadow_bridge(
                inventory,
                device=device,
                profile=profile,
                roles=roles,
                role_by_port=role_by_port,
                command=command,
            )
            _run_arm(shadow_dir, bridge=bridge, **common)

    result = compare_paired_runs(control_dir / "logs", shadow_dir / "logs")
    write_comparison_outputs(result, out)
    analyse_pico_shadow_v2_logs(shadow_dir / "logs", out)
    write_validation_outputs(validate_log_path(shadow_dir / "logs"), out)
    source_files = [*V2_SOURCE_FILES, *HARNESS_SOURCE_FILES]
    config_files = [str(config_path)]
    if defaults["environment_config"]:
        config_files.append(str(defaults["environment_config"]))
    if defaults["shield_config"]:
        source_files.extend(GUARDED_LIFECYCLE_SOURCE_FILES)
        config_files.append(str(defaults["shield_config"]))

    write_pico_shadow_v2_manifest(
        out,
        run_name=run_name,
        source_files=source_files,
        config_files=config_files,
        reviewed_inventory=inventory,
        observed_inventory=inventory,
        logs_for_safety_scan=out,
        pico_device_execution=device,
        generated_files=[
            str(out / "paired_parity_diff_report.md"),
            str(out / "pico_shadow_v2_observability_report.md"),
            str(out / "trace_validation_report.md"),
        ],
        command=["python", "scripts/run_pico_shadow_v2_smoke.py", "--config", str(config_path)],
        config_path=config_path,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pico_shadow_v2_observability_smoke.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    result = run_smoke(args.config, args.output_dir)
    print(
        f"zero_drift={result.zero_drift} matched_keys={result.matched_keys} "
        f"drifts={len(result.drifts)} shadow_pico_events={result.shadow_pico_event_count}"
    )
    if not result.zero_drift:
        raise SystemExit("Pico shadow v2 paired run detected drift")


if __name__ == "__main__":
    main()
