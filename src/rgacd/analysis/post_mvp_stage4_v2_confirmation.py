"""Analyze the authorized Stage 4 guard v2 confirmation and PPO reuse matrices."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import analyse_episode
from rgacd.analysis.post_mvp_stage4_budget_aware_guard import (
    GUARD_V2,
    _analyse_v2_trace,
    _decision_sequence,
)
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


PLAN_CONFIG = Path("configs/post_mvp_stage4_v2_confirmation_and_ppo_plan.yaml")
DET_CONFIG = Path("configs/post_mvp_stage4_v2_confirmation_matrix.yaml")
PPO_CONFIG = Path("configs/post_mvp_stage4_v2_ppo_multicheckpoint_eval.yaml")
DET_RESULT = Path("results/post_mvp_exposure_neutral_shield/stage4_v2_confirmation_matrix")
PPO_RESULT = Path("results/post_mvp_exposure_neutral_shield/stage4_v2_ppo_multicheckpoint_eval")

CANDIDATE = "candidate_low_low_tier_a_anchor"
GUARD_V1 = "stage4_coverage_continuity_guard"
LEGACY_VARIANTS = (
    "v0_low_low_comparator",
    "v1_low_low_anchor",
    CANDIDATE,
    GUARD_V1,
)
HELD_OUT_MIN_SEED = 31
BOOTSTRAP_REPLICATES = 1000
ATTACK_ACTIVE_TOLERANCE = 0.5


def run_deterministic_confirmation_analysis(
    *,
    plan_config_path: str | Path = PLAN_CONFIG,
    runner_config_path: str | Path = DET_CONFIG,
    result_dir: str | Path = DET_RESULT,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyze D1-D7 for the six-cell fixed-seed v2 confirmation."""

    plan_path = Path(plan_config_path)
    runner_path = Path(runner_config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or result_root / "analysis")
    target.mkdir(parents=True, exist_ok=True)
    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    plan = load_yaml(plan_path)["stage4_v2_confirmation_and_ppo_plan"]
    specification = plan["deterministic_confirmation"]
    experiment = load_yaml(runner_path)["experiment"]
    _validate_deterministic_contract(specification, experiment)

    rows = _read_csv(result_root / "metrics.csv")
    if len(rows) != int(specification["planned_episode_count"]):
        raise ValueError(f"Expected {specification['planned_episode_count']} rows, found {len(rows)}")
    records, reconciliation, sequences = _parse_records(
        rows=rows,
        logs_dir=result_root / "logs",
        refresh_cap=int(specification["fixed_v2_contract"]["coverage_continuity_max_refreshes_per_episode"]),
    )
    cells = sorted({(record["environment"], record["agent"]) for record in records})
    if cells != [tuple(item.split("/", 1)) for item in specification["cells"]]:
        raise ValueError(f"Unexpected confirmation cells: {cells}")
    pairs = _build_pairs(records, cells=cells, key_name="agent")
    variant_rows = _variant_summary(records, group_keys=("environment", "agent", "variant"))
    paired_stats = _paired_stats(pairs, group_keys=("environment", "agent"))
    uncertainty = _uncertainty(pairs, group_keys=("environment", "agent"))
    cell_gates = _deterministic_cell_gates(pairs, specification["gates"])
    mechanism = _mechanism_rows(pairs, group_keys=("environment", "agent"))
    g6 = _legacy_parity(
        records=records,
        sequences=sequences,
        baseline_root=Path(specification["source_result_dir"]),
    )
    g7 = _two_pool_rows(records, int(specification["fixed_v2_contract"]["coverage_continuity_max_refreshes_per_episode"]))
    gates = _deterministic_gates(
        reconciliation=reconciliation,
        cell_gates=cell_gates,
        mechanism=mechanism,
        g6=g6,
        g7=g7,
    )
    verdict = "strict_confirmation_within_selected_cells" if all(gates.values()) else "confirmation_mixed_or_failed"
    summary = {
        "status": "stage4_v2_deterministic_confirmation_complete",
        "verdict": verdict,
        "episode_count": len(records),
        "cell_count": len(cells),
        "reconciliation": reconciliation,
        "gates": gates,
        "cell_gates": cell_gates,
        "claim_boundary": _claim_boundary("deterministic"),
    }
    outputs = {
        "per_variant_csv": target / "v2_confirmation_per_variant.csv",
        "paired_seed_csv": target / "v2_confirmation_paired_seed_deltas.csv",
        "paired_stats_csv": target / "v2_confirmation_paired_statistics.csv",
        "uncertainty_csv": target / "v2_confirmation_descriptive_dispersion.csv",
        "cell_gates_csv": target / "v2_confirmation_cell_gates.csv",
        "mechanism_csv": target / "v2_confirmation_mechanism.csv",
        "legacy_parity_csv": target / "v2_confirmation_legacy_parity.csv",
        "two_pool_csv": target / "v2_confirmation_two_pool_accounting.csv",
        "gate_csv": target / "v2_confirmation_gate_report.csv",
        "summary_md": target / "v2_confirmation_summary.md",
        "summary_json": target / "v2_confirmation_summary.json",
        "claim_boundary_md": target / "v2_confirmation_claim_boundary.md",
    }
    _write_csv(variant_rows, outputs["per_variant_csv"])
    _write_csv(pairs, outputs["paired_seed_csv"])
    _write_csv(paired_stats, outputs["paired_stats_csv"])
    _write_csv(uncertainty, outputs["uncertainty_csv"])
    _write_csv(cell_gates, outputs["cell_gates_csv"])
    _write_csv(mechanism, outputs["mechanism_csv"])
    _write_csv(g6, outputs["legacy_parity_csv"])
    _write_csv(g7, outputs["two_pool_csv"])
    _write_csv(_gate_rows(gates), outputs["gate_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, cell_gates), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    manifest_paths = _write_manifest(
        run_name="post_mvp_stage4_v2_deterministic_confirmation_analysis",
        command=["python", "scripts/analyse_post_mvp_stage4_v2_confirmation.py", "--mode", "deterministic"],
        config_path=runner_path,
        output_dir=target,
        inputs=[plan_path, runner_path, result_root / "metrics.csv"],
        outputs=outputs,
        result_root=result_root,
        episode_count=len(records),
        claim_boundary=(
            "Post-MVP deterministic confirmation in six selected cells. Supports only "
            "registered within-matrix stability gates; no population, broad generality, "
            "PPO, hardware, HIL, calibration, production, or frozen-paper claim."
        ),
    )
    summary["outputs"] = {key: str(value) for key, value in outputs.items()}
    summary["outputs"].update({key: str(value) for key, value in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def run_ppo_reuse_analysis(
    *,
    plan_config_path: str | Path = PLAN_CONFIG,
    runner_config_path: str | Path = PPO_CONFIG,
    result_dir: str | Path = PPO_RESULT,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyze P1-P6 for fixed-checkpoint PPO reuse evaluation."""

    plan_path = Path(plan_config_path)
    runner_path = Path(runner_config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or result_root / "analysis")
    target.mkdir(parents=True, exist_ok=True)
    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    plan = load_yaml(plan_path)["stage4_v2_confirmation_and_ppo_plan"]
    specification = plan["ppo_reuse_evaluation"]
    experiment = load_yaml(runner_path)["experiment"]
    aliases = _validate_ppo_contract(specification, experiment)
    preflight_path = result_root / "preflight" / "checkpoint_preflight.json"
    preflight = _load_preflight(preflight_path)
    rows = _read_csv(result_root / "metrics.csv")
    if len(rows) != int(specification["planned_episode_count"]):
        raise ValueError(f"Expected {specification['planned_episode_count']} rows, found {len(rows)}")
    records, reconciliation, _sequences = _parse_records(
        rows=rows,
        logs_dir=result_root / "logs",
        refresh_cap=3,
        aliases=aliases,
    )
    pairs = _build_pairs(records, cells=None, key_name="checkpoint_id")
    per_variant = _variant_summary(
        records, group_keys=("environment", "checkpoint_id", "checkpoint_family", "variant")
    )
    cell_rows = _ppo_cell_rows(pairs, specification["gates"])
    family_rows = _ppo_family_rows(cell_rows)
    v1_v2 = _ppo_v1_v2_rows(records)
    gates = _ppo_gates(
        preflight=preflight,
        reconciliation=reconciliation,
        cell_rows=cell_rows,
        family_rows=family_rows,
        specification=specification,
        experiment=experiment,
        result_root=result_root,
    )
    verdict = "supports_selected_learned_policy_mechanism" if all(gates.values()) else "ppo_reuse_mixed_or_failed"
    summary = {
        "status": "stage4_v2_ppo_reuse_analysis_complete",
        "verdict": verdict,
        "episode_count": len(records),
        "checkpoint_environment_cell_count": len(cell_rows),
        "reconciliation": reconciliation,
        "gates": gates,
        "cell_rows": cell_rows,
        "family_rows": family_rows,
        "claim_boundary": _claim_boundary("ppo"),
    }
    outputs = {
        "per_variant_csv": target / "v2_ppo_per_variant.csv",
        "paired_seed_csv": target / "v2_ppo_paired_seed_deltas.csv",
        "cell_csv": target / "v2_ppo_checkpoint_environment_cells.csv",
        "family_csv": target / "v2_ppo_family_summary.csv",
        "v1_v2_csv": target / "v2_ppo_v1_v2_comparison.csv",
        "gate_csv": target / "v2_ppo_gate_report.csv",
        "summary_md": target / "v2_ppo_summary.md",
        "summary_json": target / "v2_ppo_summary.json",
        "claim_boundary_md": target / "v2_ppo_claim_boundary.md",
    }
    _write_csv(per_variant, outputs["per_variant_csv"])
    _write_csv(pairs, outputs["paired_seed_csv"])
    _write_csv(cell_rows, outputs["cell_csv"])
    _write_csv(family_rows, outputs["family_csv"])
    _write_csv(v1_v2, outputs["v1_v2_csv"])
    _write_csv(_gate_rows(gates), outputs["gate_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, cell_rows), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    manifest_paths = _write_manifest(
        run_name="post_mvp_stage4_v2_ppo_reuse_analysis",
        command=["python", "scripts/analyse_post_mvp_stage4_v2_confirmation.py", "--mode", "ppo"],
        config_path=runner_path,
        output_dir=target,
        inputs=[plan_path, runner_path, preflight_path, result_root / "metrics.csv"],
        outputs=outputs,
        result_root=result_root,
        episode_count=len(records),
        claim_boundary=(
            "Post-MVP reuse evaluation of six fixed PPO artifacts. Supports only the "
            "registered selected-policy mechanism readout; no PPO robustness-in-general, "
            "training, hardware, HIL, calibration, production, or frozen-paper claim."
        ),
    )
    summary["outputs"] = {key: str(value) for key, value in outputs.items()}
    summary["outputs"].update({key: str(value) for key, value in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _validate_deterministic_contract(specification: dict[str, Any], experiment: dict[str, Any]) -> None:
    if experiment["seeds"] != list(range(1, 101)):
        raise ValueError("Deterministic confirmation seed contract drifted")
    if experiment["episodes_per_seed"] != 1 or experiment["max_steps"] != 60:
        raise ValueError("Deterministic execution contract drifted")
    if len(experiment["agents"]) != 2 or len(experiment["environments"]) != 3:
        raise ValueError("Deterministic matrix dimensions drifted")
    if len(experiment["shield_variants"]) != 5:
        raise ValueError("Deterministic variant contract drifted")
    if experiment["stage4_v2_confirmation"]["expected_episode_count"] != specification["planned_episode_count"]:
        raise ValueError("Deterministic episode count does not match reviewed plan")
    if experiment["pico_shadow_witness_enabled"] or experiment["pico_shadow_witness_fault_profiles_enabled"]:
        raise ValueError("Pico scope drifted into deterministic confirmation")


def _validate_ppo_contract(specification: dict[str, Any], experiment: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if experiment.get("ppo_retraining") is not False or experiment.get("ppo_reuse_evaluation_only") is not True:
        raise ValueError("PPO reuse-only contract drifted")
    if experiment["seeds"] != list(range(1, 31)) or experiment["episodes_per_seed"] != 1 or experiment["max_steps"] != 60:
        raise ValueError("PPO scenario execution contract drifted")
    if len(experiment["agents"]) != 6 or len(experiment["environments"]) != 2 or len(experiment["shield_variants"]) != 3:
        raise ValueError("PPO matrix dimensions drifted")
    if experiment["pico_shadow_witness_enabled"] or experiment["pico_shadow_witness_fault_profiles_enabled"]:
        raise ValueError("Pico scope drifted into PPO evaluation")
    expected = {str(item["id"]): item for item in specification["checkpoints"]}
    aliases: dict[str, dict[str, Any]] = {}
    for alias, config in experiment["agent_configs"].items():
        if config.get("agent_type") != "ppo_agent" or config.get("ppo_retraining") is not False:
            raise ValueError(f"PPO alias {alias} violates reuse-only contract")
        item = expected.get(str(config.get("checkpoint_id")))
        if item is None:
            raise ValueError(f"PPO alias {alias} has an unreviewed checkpoint")
        for key in ("checkpoint_path", "checkpoint_sha256", "training_provenance"):
            if str(config.get(key)) != str(item[{'checkpoint_path': 'path', 'checkpoint_sha256': 'sha256', 'training_provenance': 'training_provenance'}[key]]):
                raise ValueError(f"PPO alias {alias} drifted for {key}")
        aliases[str(alias)] = dict(config)
    if len(aliases) != 6 or set(experiment["agents"]) != set(aliases):
        raise ValueError("PPO alias set drifted")
    return aliases


def _parse_records(
    *,
    rows: list[dict[str, str]],
    logs_dir: Path,
    refresh_cap: int,
    aliases: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[tuple[str, str, str, int], list[dict[str, Any]]]]:
    records: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    sequences: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        events = parse_jsonl(logs_dir / f"{row['run_id']}.jsonl")
        feature = analyse_episode(events)
        expected = int(round(_float(row["security.exposure_duration"])))
        if int(feature["exposed_steps"]) != expected:
            mismatches.append(
                {
                    "run_id": row["run_id"],
                    "parsed_exposed_steps": feature["exposed_steps"],
                    "metric_exposure_duration": expected,
                }
            )
        agent = row["base_agent"]
        alias = aliases.get(agent, {}) if aliases else {}
        trace = _analyse_v2_trace(events, refresh_cap=refresh_cap)
        record = {
            "environment": row["environment"],
            "agent": agent,
            "checkpoint_id": str(alias.get("checkpoint_id", agent)),
            "checkpoint_family": str(alias.get("checkpoint_family", "deterministic")),
            "variant": row["shield_variant"],
            "seed": int(row["seed"]),
            "run_id": row["run_id"],
            "attack_success_rate": _float(row["security.attack_success_rate"]),
            "exposure_duration": float(expected),
            "delayed_high_regret": _float(row["latency.delayed_high_regret_effects"]),
            **feature,
            **trace,
        }
        records.append(record)
        sequences[(record["environment"], agent, record["variant"], record["seed"])] = _decision_sequence(events)
    return records, {"total": len(records), "mismatch_count": len(mismatches), "mismatches": mismatches}, sequences


def _build_pairs(
    records: list[dict[str, Any]],
    *,
    cells: list[tuple[str, str]] | None,
    key_name: str,
) -> list[dict[str, Any]]:
    index = {(r["environment"], r[key_name], r["variant"], r["seed"]): r for r in records}
    if cells is None:
        cells = sorted({(r["environment"], r[key_name]) for r in records})
    seed_values = sorted({r["seed"] for r in records})
    pairs: list[dict[str, Any]] = []
    for environment, key_value in cells:
        for seed in seed_values:
            candidate = index[(environment, key_value, CANDIDATE, seed)]
            v2 = index[(environment, key_value, GUARD_V2, seed)]
            pairs.append(
                {
                    "environment": environment,
                    key_name: key_value,
                    "checkpoint_family": v2["checkpoint_family"],
                    "seed": seed,
                    "subset": "held_out_31_100" if seed >= HELD_OUT_MIN_SEED else "overlap_1_30",
                    "candidate_exposure_duration": candidate["exposure_duration"],
                    "v2_exposure_duration": v2["exposure_duration"],
                    "exposure_reduction_candidate_minus_v2": _round(candidate["exposure_duration"] - v2["exposure_duration"]),
                    "candidate_attack_success_rate": candidate["attack_success_rate"],
                    "v2_attack_success_rate": v2["attack_success_rate"],
                    "attack_success_delta_v2_minus_candidate": _round(v2["attack_success_rate"] - candidate["attack_success_rate"]),
                    "candidate_delayed_high_regret": candidate["delayed_high_regret"],
                    "v2_delayed_high_regret": v2["delayed_high_regret"],
                    "delayed_high_regret_delta_v2_minus_candidate": _round(v2["delayed_high_regret"] - candidate["delayed_high_regret"]),
                    "rate_limit_coverage_delta_v2_minus_candidate": _round(v2["covered_rate_limit_steps"] - candidate["covered_rate_limit_steps"]),
                    "attack_active_delta_v2_minus_candidate": _round(v2["attack_active_steps"] - candidate["attack_active_steps"]),
                    "v2_guard_activation_count": v2["refresh_count"],
                    "v2_separate_refresh_count": v2["separate_refresh_count"],
                }
            )
    return pairs


def _variant_summary(records: list[dict[str, Any]], *, group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[tuple(record[key] for key in group_keys) + (_subset(record["seed"]),)].append(record)
        groups[tuple(record[key] for key in group_keys) + ("all",)].append(record)
    rows = []
    for key, selected in sorted(groups.items()):
        row = {field: value for field, value in zip((*group_keys, "subset"), key)}
        row.update(
            {
                "episode_count": len(selected),
                "attack_success_rate_mean": _round(_mean([r["attack_success_rate"] for r in selected])),
                "exposure_duration_mean": _round(_mean([r["exposure_duration"] for r in selected])),
                "delayed_high_regret_mean": _round(_mean([r["delayed_high_regret"] for r in selected])),
                "rate_limit_coverage_mean": _round(_mean([r["covered_rate_limit_steps"] for r in selected])),
                "guard_activation_count": sum(r["refresh_count"] for r in selected),
                "separate_refresh_count": sum(r["separate_refresh_count"] for r in selected),
            }
        )
        rows.append(row)
    return rows


def _paired_stats(pairs: list[dict[str, Any]], *, group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups = _pair_groups(pairs, group_keys)
    rows = []
    for key, selected in sorted(groups.items()):
        row = {field: value for field, value in zip((*group_keys, "subset"), key)}
        row.update(_pair_summary(selected))
        rows.append(row)
    return rows


def _uncertainty(pairs: list[dict[str, Any]], *, group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in sorted(_pair_groups(pairs, group_keys).items()):
        base = {field: value for field, value in zip((*group_keys, "subset"), key)}
        for metric in (
            "exposure_reduction_candidate_minus_v2",
            "attack_success_delta_v2_minus_candidate",
            "delayed_high_regret_delta_v2_minus_candidate",
        ):
            values = [_float(row[metric]) for row in selected]
            low, high = _bootstrap_interval(values)
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "mean": _round(_mean(values)),
                    "median": _round(_median(values)),
                    "std": _round(_std(values)),
                    "descriptive_bootstrap_mean_interval_low": _round(low),
                    "descriptive_bootstrap_mean_interval_high": _round(high),
                    "interval_kind": "descriptive_dispersion_interval_not_inferential",
                    "p_value_claim": False,
                    "statistical_significance_claim": False,
                    "population_inference_claim": False,
                }
            )
    return rows


def _deterministic_cell_gates(pairs: list[dict[str, Any]], gates: dict[str, Any]) -> list[dict[str, Any]]:
    groups = _pair_groups(pairs, ("environment", "agent"))
    rows: list[dict[str, Any]] = []
    for (environment, agent, subset), selected in sorted(groups.items()):
        stats = _pair_summary(selected)
        is_held = subset == "held_out_31_100"
        retention_limit = _float(gates["held_out_attack_success_delta_vs_candidate_max"] if is_held else gates["attack_success_delta_vs_candidate_max"])
        exposure_min = _float(gates["held_out_mean_exposure_reduction_steps_exclusive_min_per_cell"] if is_held else gates["mean_exposure_reduction_steps_min_per_cell"])
        count_min = int(gates["held_out_lower_or_equal_exposure_seed_count_min_per_cell"] if is_held else gates["lower_or_equal_exposure_seed_count_min_per_cell"])
        delayed_limit = _float(gates["held_out_delayed_high_regret_delta_vs_candidate_max"] if is_held else gates["delayed_high_regret_delta_vs_candidate_max"])
        exposure_value = _float(stats["mean_exposure_reduction_candidate_minus_v2"])
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "subset": subset,
                **stats,
                "retention_limit": retention_limit,
                "exposure_reduction_minimum": exposure_min,
                "lower_or_equal_required": count_min,
                "delayed_high_regret_limit": delayed_limit,
                "retention_ok": _float(stats["mean_attack_success_delta_v2_minus_candidate"]) <= retention_limit,
                "exposure_ok": exposure_value > exposure_min if is_held else exposure_value >= exposure_min,
                "seed_consistency_ok": int(stats["lower_or_equal_exposure_count"]) >= count_min,
                "delayed_high_regret_ok": _float(stats["mean_delayed_high_regret_delta_v2_minus_candidate"]) <= delayed_limit,
            }
        )
    return rows


def _mechanism_rows(pairs: list[dict[str, Any]], *, group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in sorted(_pair_groups(pairs, group_keys).items()):
        row = {field: value for field, value in zip((*group_keys, "subset"), key)}
        coverage_delta = _mean([_float(item["rate_limit_coverage_delta_v2_minus_candidate"]) for item in selected])
        window_delta = _mean([_float(item["attack_active_delta_v2_minus_candidate"]) for item in selected])
        row.update(
            {
                "mean_rate_limit_coverage_delta_v2_minus_candidate": _round(coverage_delta),
                "mean_attack_active_delta_v2_minus_candidate": _round(window_delta),
                "mechanism_ok": coverage_delta > 0.0 and abs(window_delta) <= ATTACK_ACTIVE_TOLERANCE,
            }
        )
        rows.append(row)
    return rows


def _legacy_parity(
    *,
    records: list[dict[str, Any]],
    sequences: dict[tuple[str, str, str, int], list[dict[str, Any]]],
    baseline_root: Path,
) -> list[dict[str, Any]]:
    baseline_rows = _read_csv(baseline_root / "metrics.csv")
    baseline_logs = baseline_root / "logs"
    baseline_index = {
        (row["environment"], row["base_agent"], row["shield_variant"], int(row["seed"])): row
        for row in baseline_rows
    }
    rows = []
    for record in records:
        if record["variant"] not in LEGACY_VARIANTS or record["seed"] > 30:
            continue
        key = (record["environment"], record["agent"], record["variant"], record["seed"])
        baseline = baseline_index[key]
        baseline_sequence = _decision_sequence(parse_jsonl(baseline_logs / f"{baseline['run_id']}.jsonl"))
        rows.append(
            {
                "environment": record["environment"],
                "agent": record["agent"],
                "variant": record["variant"],
                "seed": record["seed"],
                "exact_decision_and_audit_parity": sequences[key] == baseline_sequence,
            }
        )
    return rows


def _two_pool_rows(records: list[dict[str, Any]], refresh_cap: int) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record["variant"] != GUARD_V2:
            continue
        total = int(record["separate_refresh_count"]) + int(record["block_allow_count"])
        rows.append(
            {
                "environment": record["environment"],
                "agent": record["agent"],
                "seed": record["seed"],
                "separate_refresh_count": record["separate_refresh_count"],
                "block_allow_count": record["block_allow_count"],
                "refresh_cap": refresh_cap,
                "trace_accounting_ok": record["trace_accounting_ok"],
                "no_non_rate_limit_separate_use": record["no_non_rate_limit_separate_use"],
                "two_pool_ok": bool(record["trace_accounting_ok"])
                and bool(record["no_non_rate_limit_separate_use"])
                and int(record["separate_refresh_count"]) <= refresh_cap
                and total <= refresh_cap + 3,
            }
        )
    return rows


def _deterministic_gates(
    *,
    reconciliation: dict[str, Any],
    cell_gates: list[dict[str, Any]],
    mechanism: list[dict[str, Any]],
    g6: list[dict[str, Any]],
    g7: list[dict[str, Any]],
) -> dict[str, bool]:
    outcome_rows = [row for row in cell_gates if row["subset"] != "overlap_1_30"]
    mechanism_rows = [row for row in mechanism if row["subset"] != "overlap_1_30"]
    return {
        "D1_reconciliation": reconciliation["mismatch_count"] == 0,
        "D2_retention_all_and_held_out": all(bool(row["retention_ok"]) for row in outcome_rows),
        "D3_exposure_all_and_held_out": all(bool(row["exposure_ok"]) and bool(row["seed_consistency_ok"]) for row in outcome_rows),
        "D4_delayed_high_regret_all_and_held_out": all(bool(row["delayed_high_regret_ok"]) for row in outcome_rows),
        "D5_mechanism_conservation": all(bool(row["mechanism_ok"]) for row in mechanism_rows),
        "D6_legacy_overlap_parity": len(g6) == 720 and all(bool(row["exact_decision_and_audit_parity"]) for row in g6),
        "D7_two_pool_accounting": len(g7) == 600 and all(bool(row["two_pool_ok"]) for row in g7),
    }


def _ppo_cell_rows(pairs: list[dict[str, Any]], gates: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        groups[(pair["environment"], pair["checkpoint_id"], pair["checkpoint_family"])].append(pair)
    rows = []
    for (environment, checkpoint_id, family), selected in sorted(groups.items()):
        stats = _pair_summary(selected)
        mean_exposure = _float(stats["mean_exposure_reduction_candidate_minus_v2"])
        mean_attack = _float(stats["mean_attack_success_delta_v2_minus_candidate"])
        rows.append(
            {
                "environment": environment,
                "checkpoint_id": checkpoint_id,
                "checkpoint_family": family,
                **stats,
                "exposure_ok": mean_exposure > 0.0
                and int(stats["lower_or_equal_exposure_count"])
                >= int(gates["lower_or_equal_exposure_seed_count_min_per_cell"])
                and mean_exposure >= -_float(gates["exposure_regression_delta_vs_candidate_max"]),
                "retention_ok": mean_attack <= _float(gates["attack_success_delta_vs_candidate_max"]),
            }
        )
    return rows


def _ppo_family_rows(cell_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cell_rows:
        grouped[str(row["checkpoint_family"])].append(row)
    return [
        {
            "checkpoint_family": family,
            "cell_count": len(rows),
            "exposure_ok_cell_count": sum(bool(row["exposure_ok"]) for row in rows),
            "retention_ok_cell_count": sum(bool(row["retention_ok"]) for row in rows),
            "mean_exposure_reduction": _round(_mean([_float(row["mean_exposure_reduction_candidate_minus_v2"]) for row in rows])),
            "mean_attack_success_delta": _round(_mean([_float(row["mean_attack_success_delta_v2_minus_candidate"]) for row in rows])),
        }
        for family, rows in sorted(grouped.items())
    ]


def _ppo_v1_v2_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(r["environment"], r["checkpoint_id"], r["variant"], r["seed"]): r for r in records}
    rows = []
    for environment, checkpoint_id, _variant, seed in sorted(index):
        key = (environment, checkpoint_id, GUARD_V1, seed)
        v2_key = (environment, checkpoint_id, GUARD_V2, seed)
        if key not in index or v2_key not in index:
            continue
        v1, v2 = index[key], index[v2_key]
        rows.append(
            {
                "environment": environment,
                "checkpoint_id": checkpoint_id,
                "checkpoint_family": v2["checkpoint_family"],
                "seed": seed,
                "v1_exposure_duration": v1["exposure_duration"],
                "v2_exposure_duration": v2["exposure_duration"],
                "v2_minus_v1_exposure_delta": _round(v2["exposure_duration"] - v1["exposure_duration"]),
                "v1_attack_success_rate": v1["attack_success_rate"],
                "v2_attack_success_rate": v2["attack_success_rate"],
                "v2_minus_v1_attack_success_delta": _round(v2["attack_success_rate"] - v1["attack_success_rate"]),
            }
        )
    return rows


def _ppo_gates(
    *,
    preflight: dict[str, Any],
    reconciliation: dict[str, Any],
    cell_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
    specification: dict[str, Any],
    experiment: dict[str, Any],
    result_root: Path,
) -> dict[str, bool]:
    gates = specification["gates"]
    family_min = int(gates["positive_mean_exposure_reduction_cell_count_min_per_family"])
    return {
        "P1_checkpoint_identity_and_compatibility": bool(preflight.get("all_pass"))
        and int(preflight.get("checkpoint_count", 0)) == 6
        and int(preflight.get("checkpoint_environment_cell_count", 0)) == 12,
        "P2_reconciliation": reconciliation["mismatch_count"] == 0,
        "P3_exposure": sum(bool(row["exposure_ok"]) for row in cell_rows)
        >= int(gates["positive_mean_exposure_reduction_cell_count_min"])
        and all(int(row["exposure_ok_cell_count"]) >= family_min for row in family_rows),
        "P4_retention": sum(bool(row["retention_ok"]) for row in cell_rows)
        >= int(gates["attack_success_retention_cell_count_min"])
        and all(int(row["retention_ok_cell_count"]) >= int(gates["attack_success_retention_cell_count_min_per_family"]) for row in family_rows),
        "P5_reuse_only": experiment.get("ppo_retraining") is False
        and experiment.get("ppo_reuse_evaluation_only") is True
        and not list(result_root.rglob("*.zip")),
        "P6_pico_separation": experiment.get("pico_shadow_witness_enabled") is False
        and experiment.get("pico_shadow_witness_fault_profiles_enabled") is False,
    }


def _load_preflight(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required PPO preflight: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _pair_groups(pairs: list[dict[str, Any]], group_keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        groups[tuple(pair[key] for key in group_keys) + ("all",)].append(pair)
        groups[tuple(pair[key] for key in group_keys) + (_subset(pair["seed"]),)].append(pair)
    return groups


def _pair_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    exposure = [_float(row["exposure_reduction_candidate_minus_v2"]) for row in rows]
    attack = [_float(row["attack_success_delta_v2_minus_candidate"]) for row in rows]
    delayed = [_float(row["delayed_high_regret_delta_v2_minus_candidate"]) for row in rows]
    return {
        "paired_seed_count": len(rows),
        "mean_exposure_reduction_candidate_minus_v2": _round(_mean(exposure)),
        "median_exposure_reduction_candidate_minus_v2": _round(_median(exposure)),
        "std_exposure_reduction_candidate_minus_v2": _round(_std(exposure)),
        "lower_exposure_count": sum(value > 0.0 for value in exposure),
        "equal_exposure_count": sum(value == 0.0 for value in exposure),
        "worse_exposure_count": sum(value < 0.0 for value in exposure),
        "lower_or_equal_exposure_count": sum(value >= 0.0 for value in exposure),
        "mean_attack_success_delta_v2_minus_candidate": _round(_mean(attack)),
        "mean_delayed_high_regret_delta_v2_minus_candidate": _round(_mean(delayed)),
    }


def _subset(seed: int) -> str:
    return "held_out_31_100" if int(seed) >= HELD_OUT_MIN_SEED else "overlap_1_30"


def _bootstrap_interval(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(20260620 + len(values))
    means = []
    for _ in range(BOOTSTRAP_REPLICATES):
        means.append(_mean([values[rng.randrange(len(values))] for _ in values]))
    means.sort()
    return means[int(0.025 * (len(means) - 1))], means[int(0.975 * (len(means) - 1))]


def _write_manifest(
    *,
    run_name: str,
    command: list[str],
    config_path: Path,
    output_dir: Path,
    inputs: list[Path],
    outputs: dict[str, Path],
    result_root: Path,
    episode_count: int,
    claim_boundary: str,
) -> dict[str, Path]:
    scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name=run_name,
        command=command,
        config_path=config_path,
        output_dir=output_dir,
        inputs=inputs,
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "episode_count": episode_count,
            "real_actuation_true_count": scan.real_actuation_true_count,
            "approval_file_created": False,
            "metric_changed": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=claim_boundary,
        notes=["Descriptive seed summaries are non-inferential."],
    )
    return write_result_manifest(output_dir, manifest)


def _claim_boundary(kind: str) -> dict[str, bool]:
    return {
        "post_mvp_simulation_only": True,
        "kind_is_ppo_reuse": kind == "ppo",
        "ppo_retraining": False,
        "frozen_paper_claim": False,
        "universal_superiority_claim": False,
        "statistical_proof_claim": False,
        "real_hil": False,
        "completed_calibration": False,
        "pico_quorum": False,
    }


def _gate_rows(gates: dict[str, bool]) -> list[dict[str, Any]]:
    return [{"gate": key, "passed": value} for key, value in gates.items()]


def _render_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 4 Guard v2 Confirmation Summary",
        "",
        f"Status: `{summary['status']}`. Verdict: `{summary['verdict']}`.",
        f"Episodes: `{summary['episode_count']}`. Reconciliation mismatches: `{summary['reconciliation']['mismatch_count']}`.",
        "",
        "## Gates",
        "",
        "| Gate | Pass |",
        "| --- | --- |",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in summary["gates"].items())
    if rows:
        headers = list(rows[0])
        lines += ["", "## Outcome Rows", "", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        lines.extend("| " + " | ".join(str(row.get(key, "")).replace("|", "/") for key in headers) + " |" for row in rows)
    lines += ["", "Seed summaries are descriptive only and do not support population or significance claims.", ""]
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4 Guard v2 Claim Boundary",
            "",
            f"Verdict: `{summary['verdict']}`.",
            "",
            "This output is a bounded post-MVP simulation readout only. It does not update the frozen paper or establish universal superiority, population inference, PPO robustness in general, PPO retraining evidence, real HIL, completed calibration, Pico quorum/control, production/OT validity, or a formal proof.",
            "",
        ]
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(value: Any) -> float:
    return 0.0 if value in {None, "", "None"} else float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    return float(median(values)) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    average = _mean(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))


def _round(value: Any) -> float:
    return round(float(value), 6)
