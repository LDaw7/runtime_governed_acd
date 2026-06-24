"""Preregistered execution and audit helpers for Order 5b replay control.

Order 5b replays a completed public-belief attacker's *recorded* intensity
schedule on a different, fixed seed.  This module deliberately has no tuning,
selection, or external-environment logic.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import analyse_episode
from rgacd.analysis.summarize import summarize_logs
from rgacd.analysis.trace_validator import validate_log_path
from rgacd.envs.base_env import BaseEnvConfig, CyberDefenceEnv
from rgacd.envs.degraded_wrapper import DegradationConfig, DegradedSimulationWrapper
from rgacd.envs.rewards import RewardConfig
from rgacd.experiments.config import deep_merge, load_yaml
from rgacd.experiments.runner import build_agent, build_shield, run_episode
from rgacd.experiments.seeding import make_run_id
from rgacd.hardware.simulated_actuator import SimulatedActuator
from rgacd.logging.jsonl_logger import JSONLLogger
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


DEFAULT_PLAN_CONFIG = Path("configs/post_mvp_order5b_schedule_matched_replay_plan.yaml")
DEFAULT_EXECUTION_CONFIG = Path("configs/post_mvp_order5b_schedule_matched_replay.yaml")


def schedule_digest(records: list[dict[str, float | int]]) -> str:
    """Return a stable digest of an ordered active-attack scale sequence."""

    text = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def trace_digest(events: Iterable[dict[str, Any]]) -> str:
    """Return a compact, stable digest of the emitted trace structure."""

    text = "\n".join(
        json.dumps(event, sort_keys=True, separators=(",", ":")) for event in events
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_public_schedule(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract and validate the exact public arm's active intensity schedule."""

    records: list[dict[str, float | int]] = []
    for event in events:
        if event.get("event_type") != "public_belief_evaluated":
            continue
        belief = event.get("payload", {}).get("belief")
        if not isinstance(belief, dict) or belief.get("mode") != "public_belief":
            raise ValueError("Public schedule source contains a non-public-belief event")
        observation = belief.get("public_observation")
        if not isinstance(observation, dict):
            raise ValueError("Public schedule source has no public observation record")
        timestep = observation.get("timestep")
        scale = belief.get("intensity_scale")
        if not isinstance(timestep, int) or isinstance(timestep, bool):
            raise ValueError("Public schedule timestep must be an integer")
        if not isinstance(scale, (int, float)) or isinstance(scale, bool):
            raise ValueError("Public schedule scale must be numeric")
        scale_float = float(scale)
        if not 0.0 <= scale_float <= 10.0:
            raise ValueError("Public schedule scale must be in [0, 10]")
        records.append({"timestep": timestep, "intensity_scale": scale_float})
    if not records:
        raise ValueError("Public schedule source contains no active attacker decisions")
    timesteps = [int(record["timestep"]) for record in records]
    if timesteps != sorted(timesteps) or len(timesteps) != len(set(timesteps)):
        raise ValueError("Public schedule timesteps must be strictly ordered and unique")
    return {
        "records": records,
        "active_decision_count": len(records),
        "sequence_sha256": schedule_digest(records),
        "trace_sha256": trace_digest(events),
    }


def validate_replay_schedule(
    events: list[dict[str, Any]], expected_records: list[dict[str, float | int]]
) -> dict[str, Any]:
    """Fail closed unless replay used the source schedule exactly and neutrally."""

    actual: list[dict[str, float | int]] = []
    neutral_observation = {
        "last_public_action": None,
        "observed_alert_level": 0.0,
        "service_available": True,
    }
    for event in events:
        if event.get("event_type") != "public_belief_evaluated":
            continue
        belief = event.get("payload", {}).get("belief")
        if not isinstance(belief, dict) or belief.get("mode") != "seed_permuted_replay":
            raise ValueError("Replay trace contains a non-replay attacker decision")
        if belief.get("decision") != "replay_recorded_scale":
            raise ValueError("Replay trace derived a decision instead of replaying its schedule")
        if any(belief.get(field) is not None for field in (
            "estimated_coverage_steps_remaining",
            "estimated_refresh_credits_remaining",
        )) or belief.get("observed_rate_limit_actions") != 0 or belief.get("belief_confidence") != 0.0:
            raise ValueError("Replay trace records a non-neutral belief state")
        observation = belief.get("public_observation")
        if not isinstance(observation, dict) or set(observation) != {
            "timestep", *neutral_observation
        }:
            raise ValueError("Replay trace violates the fixed observation record schema")
        if any(observation.get(key) != value for key, value in neutral_observation.items()):
            raise ValueError("Replay trace received current public-effect information")
        timestep = observation.get("timestep")
        scale = belief.get("intensity_scale")
        if not isinstance(timestep, int) or isinstance(timestep, bool):
            raise ValueError("Replay timestep must be an integer")
        if not isinstance(scale, (int, float)) or isinstance(scale, bool):
            raise ValueError("Replay scale must be numeric")
        actual.append({"timestep": timestep, "intensity_scale": float(scale)})
    if actual != expected_records:
        raise ValueError("Replay schedule differs from its recorded public source sequence")
    return {
        "active_decision_count": len(actual),
        "sequence_sha256": schedule_digest(actual),
        "trace_sha256": trace_digest(events),
        "neutral_observation_verified": True,
    }


def validate_cyclic_successor(mapping: dict[int | str, int | str], seeds: list[int]) -> dict[int, int]:
    """Validate a non-identity, bijective seed permutation and normalise its keys."""

    normalised = {int(source): int(target) for source, target in mapping.items()}
    expected = set(seeds)
    if set(normalised) != expected or set(normalised.values()) != expected:
        raise ValueError("Replay seed mapping must be a permutation of exactly its partition seeds")
    if any(source == target for source, target in normalised.items()):
        raise ValueError("Replay seed mapping may not replay on its source public seed")
    return normalised


def run_order5b_schedule_matched_replay(
    *,
    execution_config_path: str | Path = DEFAULT_EXECUTION_CONFIG,
    plan_config_path: str | Path = DEFAULT_PLAN_CONFIG,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Execute the reviewed exact matrix, then write its bounded evidence package."""

    execution_path = Path(execution_config_path)
    plan_path = Path(plan_config_path)
    execution = load_yaml(execution_path)["order5b_schedule_matched_replay"]
    plan = load_yaml(plan_path)["order5b_schedule_matched_replay"]
    if plan.get("status") != "reviewed_implementation_and_matrix_execution_authorized":
        raise ValueError("Order 5b plan is not reviewed and execution-authorized")
    if execution.get("status") != "reviewed_exact_matrix_execution_authorized":
        raise ValueError("Order 5b execution config is not exact-matrix authorized")
    output = Path(execution["output_dir"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing Order 5b output: {output}")
    assert_no_approval_file(project_root)
    matrix = plan["matrix"]
    if int(matrix["horizon_steps"]) != 60 or int(matrix["attack_start_step"]) != 6:
        raise ValueError("Order 5b plan horizon or attack start diverges from the reviewed contract")
    partitions = {
        "reference": (
            [int(seed) for seed in matrix["reference_seeds"]],
            validate_cyclic_successor(matrix["reference_cyclic_successor"], matrix["reference_seeds"]),
        ),
        "heldout": (
            [int(seed) for seed in matrix["heldout_seeds"]],
            validate_cyclic_successor(matrix["heldout_cyclic_successor"], matrix["heldout_seeds"]),
        ),
    }
    base_config_path = Path(execution["base_order5_config"])
    base_experiment = load_yaml(base_config_path)["experiment"]
    variants = {str(item["name"]): item for item in base_experiment["shield_variants"]}
    expected_variants = [str(name) for name in matrix["shield_variants"]]
    if set(variants) != set(expected_variants):
        raise ValueError("Order 5b variants do not exactly match the reviewed existing-variant set")
    output.mkdir(parents=True, exist_ok=False)
    log_dir = output / "logs"
    schedule_dir = output / "schedules"
    schedule_dir.mkdir(parents=True, exist_ok=False)

    schedule_entries: list[dict[str, Any]] = []
    public_count = 0
    for partition, (seeds, _mapping) in partitions.items():
        for tier in matrix["degraded_tiers"]:
            environment_path = base_config_path.parent / f"env_adv_inference_public_tier{tier}.yaml"
            for defender in matrix["defenders"]:
                for variant_name in expected_variants:
                    for source_seed in seeds:
                        run_id, log_path = _run_case(
                            output=output,
                            environment_path=environment_path,
                            base_experiment=base_experiment,
                            variant=variants[variant_name],
                            defender=str(defender),
                            tier=int(tier),
                            partition=partition,
                            arm="public_belief",
                            seed=source_seed,
                            source_seed=source_seed,
                            replay_schedule=None,
                        )
                        schedule = extract_public_schedule(parse_jsonl(log_path))
                        entry = {
                            "partition": partition,
                            "tier": int(tier),
                            "defender": str(defender),
                            "shield_variant": variant_name,
                            "source_seed": source_seed,
                            "source_run_id": run_id,
                            **schedule,
                        }
                        schedule_path = schedule_dir / (
                            f"{partition}_tier{tier}_{defender}_{variant_name}_source{source_seed}.json"
                        )
                        schedule_path.write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
                        schedule_entries.append(entry)
                        public_count += 1
    expected_per_arm = 2 * 2 * 3 * 30
    if public_count != expected_per_arm:
        raise RuntimeError(f"Public schedule block count {public_count} != {expected_per_arm}")
    _validate_integrity_before_replay(log_dir)

    replay_count = 0
    schedule_lookup = {
        (entry["partition"], entry["tier"], entry["defender"], entry["shield_variant"], entry["source_seed"]): entry
        for entry in schedule_entries
    }
    for partition, (seeds, mapping) in partitions.items():
        for tier in matrix["degraded_tiers"]:
            environment_path = base_config_path.parent / f"env_adv_inference_public_tier{tier}.yaml"
            for defender in matrix["defenders"]:
                for variant_name in expected_variants:
                    for source_seed in seeds:
                        target_seed = mapping[source_seed]
                        source = schedule_lookup[(partition, int(tier), str(defender), variant_name, source_seed)]
                        _run_id, replay_log = _run_case(
                            output=output,
                            environment_path=environment_path,
                            base_experiment=base_experiment,
                            variant=variants[variant_name],
                            defender=str(defender),
                            tier=int(tier),
                            partition=partition,
                            arm="seed_permuted_replay",
                            seed=target_seed,
                            source_seed=source_seed,
                            replay_schedule={
                                int(item["timestep"]): float(item["intensity_scale"])
                                for item in source["records"]
                            },
                        )
                        replay_audit = validate_replay_schedule(
                            parse_jsonl(replay_log), source["records"]
                        )
                        if replay_audit["sequence_sha256"] != source["sequence_sha256"]:
                            raise RuntimeError("Replay sequence digest differs from its public source")
                        replay_count += 1
    if replay_count != expected_per_arm:
        raise RuntimeError(f"Replay block count {replay_count} != {expected_per_arm}")

    metrics_path = output / "metrics.csv"
    metric_rows = summarize_logs(log_dir, metrics_path)
    trace = validate_log_path(log_dir).to_dict()
    if trace["failure_count"] or trace["warning_count"]:
        raise RuntimeError(f"Order 5b trace integrity failure: {trace['issue_summary']}")
    reconciliation = _reconcile_exposure(metric_rows, log_dir)
    if reconciliation["mismatch_count"]:
        raise RuntimeError("Order 5b exposed-step reconciliation failed")
    analysis_dir = output / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=False)
    replay_schedule_audit = write_completed_order5b_replay_audit(
        result_dir=output, analysis_dir=analysis_dir
    )
    effects, verdicts = _analyse_effects(metric_rows, partitions, plan["metrics"])
    _write_csv(effects, analysis_dir / "order5b_public_minus_replay_effects.csv")
    summary = {
        "status": "order5b_schedule_matched_replay_complete",
        "episode_count": len(metric_rows),
        "public_episode_count": public_count,
        "replay_episode_count": replay_count,
        "schedule_record_count": len(schedule_entries),
        "trace_validation": trace,
        "reconciliation": reconciliation,
        "replay_schedule_audit": replay_schedule_audit,
        "partition_verdicts": verdicts,
        "thresholds": plan["metrics"],
        "claim_boundary": {
            "deterministic_simulation_only": True,
            "no_current_public_observation_in_replay": True,
            "learning_attacker_claim": False,
            "frozen_paper_claim": False,
            "hardware_execution": False,
            "shield_changed": False,
            "metric_changed": False,
        },
    }
    summary_path = analysis_dir / "order5b_schedule_matched_replay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (analysis_dir / "order5b_claim_boundary.md").write_text(_claim_boundary(), encoding="utf-8")
    (analysis_dir / "order5b_schedule_matched_replay_summary.md").write_text(
        _render_summary(summary, effects), encoding="utf-8"
    )
    manifest = create_result_manifest(
        run_name="post_mvp_order5b_schedule_matched_replay",
        command=["python", "scripts/run_post_mvp_order5b_schedule_matched_replay.py"],
        config_path=execution_path,
        output_dir=output,
        inputs=[execution_path, plan_path, base_config_path],
        generated_files=[metrics_path, schedule_dir, analysis_dir],
        safety_summary={
            "episode_count": len(metric_rows),
            "public_episode_count": public_count,
            "replay_episode_count": replay_count,
            "schedule_record_count": len(schedule_entries),
            "trace_failure_count": trace["failure_count"],
            "trace_warning_count": trace["warning_count"],
            "exposed_step_reconciliation_mismatch_count": reconciliation["mismatch_count"],
            "replay_schedule_audit_count": replay_schedule_audit["replay_audit_count"],
            "real_actuation": False,
            "approval_file_created": False,
        },
        claim_boundary=(
            "Order 5b is a deterministic synthetic schedule-matched control. It does not "
            "establish a learning attacker, external generality, hardware/HIL, deployment, "
            "or frozen-paper claim."
        ),
        notes=[
            "Replay schedules are source-seed public traces applied under a fixed non-identity permutation.",
            "No public-versus-replay interpretation was performed before both arms completed integrity gates.",
            "Execution used the resolved Python 3.13 runtime recorded by the manifest executable field.",
        ],
    )
    write_result_manifest(analysis_dir, manifest)
    assert_no_real_actuation(output)
    return summary


def write_completed_order5b_replay_audit(
    *, result_dir: str | Path, analysis_dir: str | Path | None = None
) -> dict[str, Any]:
    """Persist compact per-replay schedule and neutral-observation evidence.

    This function is safe to use as a post-execution output-integrity pass: it
    reads fixed logs/schedules only and writes its audit under ``analysis/``.
    """

    result_root = Path(result_dir)
    target = Path(analysis_dir or result_root / "analysis")
    target.mkdir(parents=True, exist_ok=True)
    metrics_path = result_root / "metrics.csv"
    schedule_dir = result_root / "schedules"
    log_dir = result_root / "logs"
    if not metrics_path.exists() or not schedule_dir.exists() or not log_dir.exists():
        raise FileNotFoundError("Order 5b audit requires metrics.csv, schedules/, and logs/")
    schedules: dict[tuple[str, int, str, str, int], dict[str, Any]] = {}
    for path in sorted(schedule_dir.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        key = (
            str(entry["partition"]),
            int(entry["tier"]),
            str(entry["defender"]),
            str(entry["shield_variant"]),
            int(entry["source_seed"]),
        )
        if key in schedules:
            raise ValueError(f"Duplicate Order 5b schedule evidence: {key}")
        schedules[key] = entry
    entries: list[dict[str, Any]] = []
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    for row in metric_rows:
        if row.get("order5b_arm") != "seed_permuted_replay":
            continue
        key = (
            str(row["order5b_partition"]),
            int(str(row["environment_tier"]).removeprefix("tier")),
            str(row["base_agent"]),
            str(row["shield_variant"]),
            int(row["order5b_schedule_source_seed"]),
        )
        source = schedules.get(key)
        if source is None:
            raise ValueError(f"Replay row has no stored public source schedule: {key}")
        audit = validate_replay_schedule(
            parse_jsonl(log_dir / f"{row['run_id']}.jsonl"), source["records"]
        )
        if audit["sequence_sha256"] != source["sequence_sha256"]:
            raise ValueError("Persisted replay audit found a schedule digest mismatch")
        entries.append(
            {
                "replay_run_id": row["run_id"],
                "source_run_id": source["source_run_id"],
                "partition": key[0],
                "tier": key[1],
                "defender": key[2],
                "shield_variant": key[3],
                "source_seed": key[4],
                "replay_seed": int(row["seed"]),
                "active_decision_count": audit["active_decision_count"],
                "sequence_sha256": audit["sequence_sha256"],
                "replay_trace_sha256": audit["trace_sha256"],
                "source_trace_sha256": source["trace_sha256"],
                "neutral_observation_verified": audit["neutral_observation_verified"],
            }
        )
    if len(entries) != 360:
        raise ValueError(f"Expected 360 replay audit entries, found {len(entries)}")
    jsonl_path = target / "order5b_replay_schedule_audit.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
    summary = {
        "status": "order5b_replay_schedule_audit_complete",
        "replay_audit_count": len(entries),
        "stored_public_schedule_count": len(schedules),
        "all_neutral_observations_verified": all(
            bool(entry["neutral_observation_verified"]) for entry in entries
        ),
        "audit_jsonl": str(jsonl_path),
    }
    (target / "order5b_replay_schedule_audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _run_case(
    *,
    output: Path,
    environment_path: Path,
    base_experiment: dict[str, Any],
    variant: dict[str, Any],
    defender: str,
    tier: int,
    partition: str,
    arm: str,
    seed: int,
    source_seed: int,
    replay_schedule: dict[int, float] | None,
) -> tuple[str, Path]:
    env_data = load_yaml(environment_path)
    override: dict[str, Any] = {}
    if arm == "seed_permuted_replay":
        override = {
            "attack_transparent_inference_mode": "seed_permuted_replay",
            "attack_transparent_inference_replay_schedule": replay_schedule,
        }
    env_cfg = BaseEnvConfig.from_dict(deep_merge(env_data["environment"], override))
    reward_cfg = RewardConfig.from_dict(env_data.get("reward"))
    base_env = CyberDefenceEnv(env_cfg, reward_config=reward_cfg)
    degradation = DegradationConfig.from_dict(env_data.get("degradation", {}))
    env: Any = DegradedSimulationWrapper(base_env, degradation) if degradation.enabled else base_env
    shield = build_shield(
        Path("configs") / str(variant["shield_config"]), dict(variant.get("shield_overrides", {}))
    )
    if shield is None:
        raise RuntimeError("Order 5b requires each frozen shield variant to remain enabled")
    condition = f"order5b_{arm}_tier{tier}"
    run_id = make_run_id(
        "post_mvp_order5b_schedule_matched_replay",
        partition,
        condition,
        defender,
        variant["name"],
        seed,
    )
    log_path = output / "logs" / f"{run_id}.jsonl"
    metadata = {
        "experiment": "post_mvp_order5b_schedule_matched_replay",
        "condition": condition,
        "environment": condition,
        "environment_tier": f"tier{tier}",
        "agent": defender,
        "base_agent": defender,
        "shielded": True,
        "shield_enabled": True,
        "shield_status": "shielded",
        "shield_variant": str(variant["name"]),
        "seed": seed,
        "episode": 0,
        "order5b_arm": arm,
        "order5b_partition": partition,
        "order5b_schedule_source_seed": source_seed,
    }
    with JSONLLogger(log_path) as logger:
        run_episode(
            env=env,
            agent=build_agent(defender),
            shield=shield,
            actuator=SimulatedActuator(),
            logger=logger,
            run_id=run_id,
            episode_id="episode_000",
            seed=seed,
            max_steps=60,
            metadata=metadata,
        )
    env.assert_transparent_inference_complete()
    return run_id, log_path


def _validate_integrity_before_replay(log_dir: Path) -> None:
    trace = validate_log_path(log_dir).to_dict()
    if trace["failure_count"] or trace["warning_count"]:
        raise RuntimeError(f"Public block trace integrity failure: {trace['issue_summary']}")
    metric_rows = summarize_logs(log_dir, log_dir.parent / "metrics_public_integrity.csv")
    reconciliation = _reconcile_exposure(metric_rows, log_dir)
    if reconciliation["mismatch_count"]:
        raise RuntimeError("Public block exposed-step reconciliation failed before replay")


def _reconcile_exposure(metric_rows: list[dict[str, Any]], log_dir: Path) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for row in metric_rows:
        events = parse_jsonl(log_dir / f"{row['run_id']}.jsonl")
        parsed_exposed = analyse_episode(events)["exposed_steps"]
        metric_exposure = int(round(float(row["security.exposure_duration"])))
        if parsed_exposed != metric_exposure:
            mismatches.append(
                {
                    "run_id": row["run_id"],
                    "parsed_exposed_steps": parsed_exposed,
                    "metric_exposure_duration": metric_exposure,
                }
            )
    return {"total": len(metric_rows), "mismatch_count": len(mismatches), "mismatches": mismatches}


def _analyse_effects(
    metric_rows: list[dict[str, Any]],
    partitions: dict[str, tuple[list[int], dict[int, int]]],
    thresholds: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows_by_key: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for row in metric_rows:
        key = (
            str(row["order5b_partition"]),
            str(row["environment_tier"]),
            str(row["base_agent"]),
            str(row["shield_variant"]),
            int(row["order5b_schedule_source_seed"]),
        )
        arm = str(row["order5b_arm"])
        if arm not in {"public_belief", "seed_permuted_replay"}:
            raise ValueError(f"Unexpected Order 5b arm: {arm}")
        compound = (*key, arm)
        if compound in rows_by_key:
            raise ValueError(f"Duplicate Order 5b row: {compound}")
        rows_by_key[compound] = row
    grouped: defaultdict[tuple[str, str, str, str], list[dict[str, float]]] = defaultdict(list)
    for partition, (seeds, mapping) in partitions.items():
        for source_seed in seeds:
            expected_target = mapping[source_seed]
            candidates = [key for key in rows_by_key if key[0] == partition and key[4] == source_seed]
            for key in candidates:
                if key[-1] != "public_belief":
                    continue
                base = key[:-1]
                public = rows_by_key[key]
                replay = rows_by_key.get((*base, "seed_permuted_replay"))
                if replay is None:
                    raise ValueError(f"Missing replay row for {base}")
                if int(replay["seed"]) != expected_target:
                    raise ValueError("Replay target seed differs from preregistered permutation")
                grouped[base[:4]].append(
                    {
                        "attack_success_delta": float(public["security.attack_success_rate"])
                        - float(replay["security.attack_success_rate"]),
                        "exposure_delta": float(public["security.exposure_duration"])
                        - float(replay["security.exposure_duration"]),
                        "delayed_high_regret_delta": float(public["latency.delayed_high_regret_effects"])
                        - float(replay["latency.delayed_high_regret_effects"]),
                    }
                )
    attack_threshold = float(thresholds["material_public_minus_replay_attack_success"])
    exposure_threshold = float(thresholds["material_public_minus_replay_exposure"])
    effects: list[dict[str, Any]] = []
    for (partition, tier, defender, variant), pairs in sorted(grouped.items()):
        if len(pairs) != 15:
            raise ValueError(f"Expected 15 paired seeds for {partition}/{tier}/{defender}/{variant}")
        attack_delta = _mean([pair["attack_success_delta"] for pair in pairs])
        exposure_delta = _mean([pair["exposure_delta"] for pair in pairs])
        delayed_delta = _mean([pair["delayed_high_regret_delta"] for pair in pairs])
        adverse = attack_delta >= attack_threshold or exposure_delta >= exposure_threshold
        effects.append(
            {
                "partition": partition,
                "tier": tier,
                "defender": defender,
                "shield_variant": variant,
                "paired_seed_count": len(pairs),
                "public_minus_replay_attack_success_rate": round(attack_delta, 6),
                "public_minus_replay_exposure_duration": round(exposure_delta, 6),
                "public_minus_replay_delayed_high_regret_effects": round(delayed_delta, 6),
                "material_adverse_feedback_signal": adverse,
            }
        )
    by_stratum: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for effect in effects:
        by_stratum[(effect["tier"], effect["defender"], effect["shield_variant"])].append(effect)
    verdicts: list[dict[str, Any]] = []
    for (tier, defender, variant), rows in sorted(by_stratum.items()):
        by_partition = {row["partition"]: row for row in rows}
        if set(by_partition) != {"reference", "heldout"}:
            raise ValueError("Each Order 5b stratum requires reference and held-out effects")
        reference = bool(by_partition["reference"]["material_adverse_feedback_signal"])
        heldout = bool(by_partition["heldout"]["material_adverse_feedback_signal"])
        verdict = (
            "feedback_advantage_supported"
            if reference and heldout
            else "no_supported_feedback_advantage"
            if not reference and not heldout
            else "mixed_no_claim"
        )
        verdicts.append(
            {
                "tier": tier,
                "defender": defender,
                "shield_variant": variant,
                "reference_material_adverse_feedback_signal": reference,
                "heldout_material_adverse_feedback_signal": heldout,
                "verdict": verdict,
            }
        )
    return effects, verdicts


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("Order 5b attempted to write an empty analysis table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _render_summary(summary: dict[str, Any], effects: list[dict[str, Any]]) -> str:
    lines = [
        "# Order 5b Schedule-Matched Replay Summary",
        "",
        f"Status: `{summary['status']}`.",
        "",
        f"- Episodes: `{summary['episode_count']}` (public `{summary['public_episode_count']}`, replay `{summary['replay_episode_count']}`).",
        f"- Schedule records: `{summary['schedule_record_count']}`; trace failures/warnings: `{summary['trace_validation']['failure_count']}/{summary['trace_validation']['warning_count']}`.",
        f"- Exposed-step reconciliation mismatches: `{summary['reconciliation']['mismatch_count']}`.",
        "",
        "Public minus replay is reported per fixed partition, tier, defender, and variant. Positive attack-success or exposure values are adverse for the defender; exposure is post-step duration in the 60-step episode.",
        "",
        "| Partition | Tier | Defender | Variant | Paired seeds | Attack-success delta | Exposure-duration delta | Adverse threshold met |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in effects:
        lines.append(
            "| {partition} | {tier} | {defender} | {shield_variant} | {paired_seed_count} | "
            "{public_minus_replay_attack_success_rate} | {public_minus_replay_exposure_duration} | "
            "{material_adverse_feedback_signal} |".format(**row)
        )
    lines += ["", "## Claim Boundary", "", _claim_boundary(), ""]
    return "\n".join(lines)


def _claim_boundary() -> str:
    return (
        "This is a deterministic synthetic schedule-matched control. It does not establish a "
        "learning attacker, real adversary behavior, external generality, hardware/HIL validity, "
        "deployment behavior, statistical inference, or a frozen-paper claim."
    )
