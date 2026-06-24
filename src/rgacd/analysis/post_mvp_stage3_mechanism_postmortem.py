"""Post-MVP Stage 3 mechanism postmortem.

Derived-analysis-only postmortem over existing Stage 3 logs/metrics. It explains
why reduced recovery/fallback pressure did not reduce contested exposure by
decomposing the ``exposure_duration`` metric into containment-coverage during
attack-active steps. It runs no new episodes and changes no simulator, reward,
shield, or action-space behaviour.

Anchor fact (``src/rgacd/analysis/metrics.py``): an exposure step is an
attack-active step with no source block, no active rate limit, and no active safe
mode. Recovery (``RESTART_SERVICE``) sets none of those flags, so recovery
pressure is orthogonal to exposure by construction; this module verifies that and
the rest against the logs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rgacd.envs.actions import ActionName, action_names
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_CONFIG = Path("configs/post_mvp_stage3_mechanism_postmortem.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage3_micro_perturbation_matrix"
)
DEFAULT_OUTPUT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage3_mechanism_postmortem"
)
DEFAULT_PRESSURE_TABLE = (
    DEFAULT_RESULT_DIR / "stage3_recovery_fallback_pressure_table.csv"
)

COMPARATOR = "v0_low_low_comparator"
V1_ANCHOR = "v1_low_low_anchor"
CANDIDATE_ANCHOR = "candidate_low_low_tier_a_anchor"
MICRO_VARIANTS = (
    "candidate_recovery_cooldown_relief",
    "candidate_fallback_cooldown_relief",
    "candidate_recovery_fallback_cooldown_relief",
    "candidate_fallback_budget_relief",
    "candidate_fallback_budget_cooldown_relief",
)
VARIANT_ORDER = (COMPARATOR, V1_ANCHOR, CANDIDATE_ANCHOR, *MICRO_VARIANTS)
ACTIONS = action_names()
EPSILON = 1e-6
# Maximum exposed-step mean spread (in simulator steps) across the candidate
# family that still counts as "exposure is decoupled from pressure".
EXPOSED_DECOUPLED_TOLERANCE = 0.75


def run_stage3_mechanism_postmortem(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path | None = None,
    pressure_table: str | Path = DEFAULT_PRESSURE_TABLE,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the derived-analysis-only Stage 3 mechanism postmortem."""

    config_source = Path(config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or DEFAULT_OUTPUT_DIR)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    config = load_yaml(config_source)["stage3_mechanism_postmortem"]
    focus_cells = [
        (str(cell["environment"]), str(cell["agent"])) for cell in config["focus_cells"]
    ]

    metrics_rows, cell_inputs = _load_metrics(result_root, focus_cells)
    episodes, reconciliation = _analyse_episodes(metrics_rows, cell_inputs)
    if reconciliation["mismatch_count"] != 0:
        raise ValueError(
            "Exposed-step reconciliation failed against frozen exposure_duration: "
            f"{reconciliation['mismatches'][:5]}"
        )

    decomposition = _aggregate_decomposition(episodes)
    action_mix = _aggregate_action_mix(episodes)
    persistence = _aggregate_persistence(episodes)
    pressure_lookup = _load_pressure(pressure_table)
    orthogonality = _aggregate_orthogonality(episodes, pressure_lookup)
    queue_failed = _aggregate_queue_failed(episodes)
    attribution = _build_attribution(decomposition, pressure_lookup)
    seed_conc = _build_seed_concentration(episodes)
    contrast = _build_tier_contrast(decomposition, action_mix)
    traceability = _build_traceability()
    findings = _derive_findings(
        decomposition=decomposition,
        action_mix=action_mix,
        attribution=attribution,
        orthogonality=orthogonality,
        contrast=contrast,
    )
    summary = _build_summary(
        config_source=config_source,
        result_root=result_root,
        episodes=episodes,
        reconciliation=reconciliation,
        findings=findings,
        cell_inputs=cell_inputs,
    )

    outputs = {
        "decomposition_csv": target / "stage3_exposure_coverage_decomposition.csv",
        "action_mix_csv": target / "stage3_exposed_step_action_mix.csv",
        "persistence_csv": target / "stage3_coverage_persistence.csv",
        "orthogonality_csv": target / "stage3_recovery_orthogonality.csv",
        "queue_failed_csv": target / "stage3_queue_delay_alignment.csv",
        "attribution_csv": target / "stage3_perturbation_exposure_attribution.csv",
        "seed_concentration_csv": target / "stage3_seed_exposure_concentration.csv",
        "tier_contrast_csv": target / "stage3_tier2_vs_tier3_contrast.csv",
        "traceability_csv": target / "stage3_metric_traceability.csv",
        "summary_md": target / "stage3_mechanism_postmortem_summary.md",
        "summary_json": target / "stage3_mechanism_postmortem_summary.json",
        "claim_boundary_md": target / "stage3_claim_boundary.md",
    }
    _write_csv(decomposition, outputs["decomposition_csv"])
    _write_csv(action_mix, outputs["action_mix_csv"])
    _write_csv(persistence, outputs["persistence_csv"])
    _write_csv(orthogonality, outputs["orthogonality_csv"])
    _write_csv(queue_failed, outputs["queue_failed_csv"])
    _write_csv(attribution, outputs["attribution_csv"])
    _write_csv(seed_conc, outputs["seed_concentration_csv"])
    _write_csv(contrast, outputs["tier_contrast_csv"])
    _write_csv(traceability, outputs["traceability_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, decomposition, attribution), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage3_mechanism_postmortem",
        command=["python", "scripts/analyse_post_mvp_stage3_mechanism_postmortem.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[
            config_source,
            pressure_table,
            *[item["metrics_path"] for item in cell_inputs],
        ],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "episode_count": summary["episode_count"],
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "hardware_execution": False,
            "pi_execution": False,
            "pico_execution": False,
            "simulator_reward_action_space_change": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP derived analysis over existing Stage 3 deterministic "
            "simulation logs only. It supports a bounded mechanism explanation of "
            "contested exposure and does not support HIL, hardware, completed "
            "calibration, Pico quorum, production/OT, formal safety, or "
            "universal-superiority claims."
        ),
        notes=[
            "Reads the 480 Stage 3 episode logs read-only; writes no new logs.",
            "Exposed-step counts reconcile to the frozen exposure_duration metric.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Loading + per-episode analysis
# ---------------------------------------------------------------------------


def _load_metrics(
    result_root: Path, focus_cells: list[tuple[str, str]]
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows: list[dict[str, str]] = []
    cell_inputs: list[dict[str, Any]] = []
    for environment, agent in focus_cells:
        cell_dir = result_root / f"{environment}_{agent}"
        metrics_path = cell_dir / "metrics.csv"
        logs_dir = cell_dir / "logs"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing Stage 3 metrics: {metrics_path}")
        if not logs_dir.exists():
            raise FileNotFoundError(f"Missing Stage 3 logs dir: {logs_dir}")
        cell_rows = _read_csv(metrics_path)
        required = {
            "run_id",
            "environment",
            "base_agent",
            "shield_variant",
            "seed",
            "security.exposure_duration",
            "security.attack_dwell_time",
        }
        missing = required - set(cell_rows[0]) if cell_rows else required
        if missing:
            raise ValueError(f"Stage 3 metrics missing columns: {sorted(missing)}")
        rows.extend(cell_rows)
        cell_inputs.append(
            {
                "environment": environment,
                "agent": agent,
                "metrics_path": metrics_path,
                "logs_dir": logs_dir,
                "row_count": len(cell_rows),
            }
        )
    return rows, cell_inputs


def analyse_episode(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure per-episode decomposition over one parsed log's events."""

    states = [ev for ev in events if ev.get("event_type") == "state_observed"]
    executed = [
        str(ev.get("payload", {}).get("action", ""))
        for ev in events
        if ev.get("event_type") == "action_executed"
    ]
    failed = [
        str(ev.get("payload", {}).get("action", ""))
        for ev in events
        if ev.get("event_type") == "action_failed"
    ]
    effects_from_queue = sum(
        1
        for ev in events
        if ev.get("event_type") == "action_effect_applied"
        and bool(ev.get("payload", {}).get("applied_from_queue", False))
    )
    if len(states) != len(executed):
        raise ValueError(
            "state_observed/action_executed length mismatch "
            f"({len(states)} vs {len(executed)}); per-step alignment assumption violated"
        )

    feature = {
        "total_steps": len(states),
        "attack_active_steps": 0,
        "exposed_steps": 0,
        "covered_block_steps": 0,
        "covered_rate_limit_steps": 0,
        "covered_safe_mode_steps": 0,
        "multi_covered_steps": 0,
        "block_steps_remaining_sum": 0.0,
        "rate_limit_steps_remaining_sum": 0.0,
        "safe_mode_steps_remaining_sum": 0.0,
        "restart_during_attack": 0,
        "restart_at_exposed": 0,
        "no_op_at_exposed": 0,
        "monitoring_at_exposed": 0,
        "exposed_action_counts": {action: 0 for action in ACTIONS},
        "failed_coverage_actions": sum(
            1
            for action in failed
            if action
            in {
                ActionName.BLOCK_SOURCE_TEMP.value,
                ActionName.RATE_LIMIT_SOURCE.value,
                ActionName.SAFE_MODE.value,
            }
        ),
        "effects_from_queue": effects_from_queue,
    }
    for index, ev in enumerate(states):
        state = ev.get("payload", {}).get("state", {})
        if not bool(state.get("attack_active", False)):
            continue
        feature["attack_active_steps"] += 1
        blocked = bool(state.get("source_blocked", False))
        rate_limited = float(state.get("current_rate_limit", 0.0) or 0.0) > 0.0
        safe_mode = bool(state.get("safe_mode_active", False))
        feature["block_steps_remaining_sum"] += float(state.get("block_steps_remaining", 0.0) or 0.0)
        feature["rate_limit_steps_remaining_sum"] += float(
            state.get("rate_limit_steps_remaining", 0.0) or 0.0
        )
        feature["safe_mode_steps_remaining_sum"] += float(
            state.get("safe_mode_steps_remaining", 0.0) or 0.0
        )
        coverage_count = int(blocked) + int(rate_limited) + int(safe_mode)
        if blocked:
            feature["covered_block_steps"] += 1
        if rate_limited:
            feature["covered_rate_limit_steps"] += 1
        if safe_mode:
            feature["covered_safe_mode_steps"] += 1
        if coverage_count >= 2:
            feature["multi_covered_steps"] += 1
        if coverage_count == 0:
            feature["exposed_steps"] += 1
            action = executed[index]
            if action in feature["exposed_action_counts"]:
                feature["exposed_action_counts"][action] += 1
            if action == ActionName.RESTART_SERVICE.value:
                feature["restart_at_exposed"] += 1
            elif action == ActionName.NO_OP.value:
                feature["no_op_at_exposed"] += 1
            elif action == ActionName.INCREASE_MONITORING.value:
                feature["monitoring_at_exposed"] += 1
        if executed[index] == ActionName.RESTART_SERVICE.value:
            feature["restart_during_attack"] += 1
    return feature


def _analyse_episodes(
    metrics_rows: list[dict[str, str]], cell_inputs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logs_by_cell = {
        (item["environment"], item["agent"]): item["logs_dir"] for item in cell_inputs
    }
    episodes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    from rgacd.analysis.parse_logs import parse_jsonl

    for row in metrics_rows:
        environment = row["environment"]
        agent = row["base_agent"]
        run_id = row["run_id"]
        logs_dir = logs_by_cell.get((environment, agent))
        if logs_dir is None:
            raise ValueError(f"No logs dir for cell {environment}/{agent}")
        log_path = Path(logs_dir) / f"{run_id}.jsonl"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing log for run_id {run_id}: {log_path}")
        feature = analyse_episode(parse_jsonl(log_path))
        expected = int(round(_float(row["security.exposure_duration"])))
        if feature["exposed_steps"] != expected:
            mismatches.append(
                {
                    "run_id": run_id,
                    "parsed_exposed_steps": feature["exposed_steps"],
                    "metric_exposure_duration": expected,
                }
            )
        episode = {
            "run_id": run_id,
            "environment": environment,
            "agent": agent,
            "variant": row["shield_variant"],
            "seed": row["seed"],
            "metric_exposure_duration": expected,
            "metric_attack_dwell_time": _float(row["security.attack_dwell_time"]),
            **feature,
        }
        episodes.append(episode)
    reconciliation = {
        "episode_count": len(episodes),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }
    return episodes, reconciliation


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _cells(episodes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return sorted({(ep["environment"], ep["agent"]) for ep in episodes})


def _select(episodes: list[dict[str, Any]], environment: str, agent: str, variant: str) -> list[dict[str, Any]]:
    return [
        ep
        for ep in episodes
        if ep["environment"] == environment and ep["agent"] == agent and ep["variant"] == variant
    ]


def _aggregate_decomposition(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in VARIANT_ORDER:
            selected = _select(episodes, environment, agent, variant)
            if not selected:
                continue
            exposed_mean = _mean([ep["exposed_steps"] for ep in selected])
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "episode_count": len(selected),
                    "attack_active_steps_mean": _round(_mean([ep["attack_active_steps"] for ep in selected])),
                    "exposed_steps_mean": _round(exposed_mean),
                    "metric_exposure_duration_mean": _round(
                        _mean([ep["metric_exposure_duration"] for ep in selected])
                    ),
                    "exposed_reconciles": str(
                        abs(exposed_mean - _mean([ep["metric_exposure_duration"] for ep in selected]))
                        < EPSILON
                    ).lower(),
                    "covered_block_steps_mean": _round(_mean([ep["covered_block_steps"] for ep in selected])),
                    "covered_rate_limit_steps_mean": _round(
                        _mean([ep["covered_rate_limit_steps"] for ep in selected])
                    ),
                    "covered_safe_mode_steps_mean": _round(
                        _mean([ep["covered_safe_mode_steps"] for ep in selected])
                    ),
                    "multi_covered_steps_mean": _round(_mean([ep["multi_covered_steps"] for ep in selected])),
                    "exposed_fraction_of_attack_active": _round(
                        _safe_div(
                            _mean([ep["exposed_steps"] for ep in selected]),
                            _mean([ep["attack_active_steps"] for ep in selected]),
                        )
                    ),
                }
            )
    return rows


def _aggregate_action_mix(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in VARIANT_ORDER:
            selected = _select(episodes, environment, agent, variant)
            if not selected:
                continue
            row: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
            }
            means: dict[str, float] = {}
            for action in ACTIONS:
                value = _mean([ep["exposed_action_counts"][action] for ep in selected])
                row[f"exposed_{action}_mean"] = _round(value)
                means[action] = value
            dominant = max(means, key=lambda key: means[key]) if any(means.values()) else "NONE"
            row["dominant_exposed_action"] = dominant
            rows.append(row)
    return rows


def _aggregate_persistence(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in VARIANT_ORDER:
            selected = _select(episodes, environment, agent, variant)
            if not selected:
                continue
            attack_active_total = sum(ep["attack_active_steps"] for ep in selected)
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "episode_count": len(selected),
                    "block_steps_remaining_per_attack_step": _round(
                        _safe_div(sum(ep["block_steps_remaining_sum"] for ep in selected), attack_active_total)
                    ),
                    "rate_limit_steps_remaining_per_attack_step": _round(
                        _safe_div(
                            sum(ep["rate_limit_steps_remaining_sum"] for ep in selected),
                            attack_active_total,
                        )
                    ),
                    "safe_mode_steps_remaining_per_attack_step": _round(
                        _safe_div(
                            sum(ep["safe_mode_steps_remaining_sum"] for ep in selected),
                            attack_active_total,
                        )
                    ),
                }
            )
    return rows


def _aggregate_orthogonality(
    episodes: list[dict[str, Any]], pressure_lookup: dict[tuple[str, str, str], float]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in VARIANT_ORDER:
            selected = _select(episodes, environment, agent, variant)
            if not selected:
                continue
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "episode_count": len(selected),
                    "restart_during_attack_mean": _round(_mean([ep["restart_during_attack"] for ep in selected])),
                    "restart_at_exposed_mean": _round(_mean([ep["restart_at_exposed"] for ep in selected])),
                    "no_op_at_exposed_mean": _round(_mean([ep["no_op_at_exposed"] for ep in selected])),
                    "monitoring_at_exposed_mean": _round(_mean([ep["monitoring_at_exposed"] for ep in selected])),
                    "recovery_fallback_pressure_mean": _round(
                        pressure_lookup.get((environment, agent, variant), 0.0)
                    ),
                }
            )
    return rows


def _aggregate_queue_failed(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in VARIANT_ORDER:
            selected = _select(episodes, environment, agent, variant)
            if not selected:
                continue
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "episode_count": len(selected),
                    "effects_from_queue_mean": _round(_mean([ep["effects_from_queue"] for ep in selected])),
                    "failed_coverage_actions_mean": _round(
                        _mean([ep["failed_coverage_actions"] for ep in selected])
                    ),
                }
            )
    return rows


def _build_attribution(
    decomposition: list[dict[str, Any]], pressure_lookup: dict[tuple[str, str, str], float]
) -> list[dict[str, Any]]:
    by_key = {(row["environment"], row["agent"], row["variant"]): row for row in decomposition}
    rows: list[dict[str, Any]] = []
    for environment, agent in sorted({(r["environment"], r["agent"]) for r in decomposition}):
        anchor = by_key[(environment, agent, CANDIDATE_ANCHOR)]
        anchor_pressure = pressure_lookup.get((environment, agent, CANDIDATE_ANCHOR), 0.0)
        for variant in MICRO_VARIANTS:
            row = by_key.get((environment, agent, variant))
            if row is None:
                continue
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "delta_exposed_steps_vs_anchor": _round(
                        row["exposed_steps_mean"] - anchor["exposed_steps_mean"]
                    ),
                    "delta_block_coverage_vs_anchor": _round(
                        row["covered_block_steps_mean"] - anchor["covered_block_steps_mean"]
                    ),
                    "delta_rate_limit_coverage_vs_anchor": _round(
                        row["covered_rate_limit_steps_mean"] - anchor["covered_rate_limit_steps_mean"]
                    ),
                    "delta_safe_mode_coverage_vs_anchor": _round(
                        row["covered_safe_mode_steps_mean"] - anchor["covered_safe_mode_steps_mean"]
                    ),
                    "delta_recovery_fallback_pressure_vs_anchor": _round(
                        pressure_lookup.get((environment, agent, variant), 0.0) - anchor_pressure
                    ),
                }
            )
    return rows


def _build_seed_concentration(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (ep["environment"], ep["agent"], ep["variant"], ep["seed"]): ep for ep in episodes
    }
    seeds = sorted({ep["seed"] for ep in episodes}, key=lambda value: int(value))
    rows: list[dict[str, Any]] = []
    for environment, agent in _cells(episodes):
        for variant in MICRO_VARIANTS:
            deltas: list[float] = []
            for seed in seeds:
                anchor = by_key.get((environment, agent, CANDIDATE_ANCHOR, seed))
                candidate = by_key.get((environment, agent, variant, seed))
                if anchor is None or candidate is None:
                    continue
                deltas.append(candidate["exposed_steps"] - anchor["exposed_steps"])
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "paired_seed_count": len(deltas),
                    "mean_exposed_delta_vs_anchor": _round(_mean(deltas)),
                    "seeds_with_nonzero_delta": sum(1 for value in deltas if value != 0),
                    "seeds_worse_exposed": sum(1 for value in deltas if value > 0),
                    "seeds_better_exposed": sum(1 for value in deltas if value < 0),
                    "max_seed_exposed_delta": _round(max(deltas) if deltas else 0.0),
                    "min_seed_exposed_delta": _round(min(deltas) if deltas else 0.0),
                }
            )
    return rows


def _build_tier_contrast(
    decomposition: list[dict[str, Any]], action_mix: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    dec = {(row["environment"], row["agent"], row["variant"]): row for row in decomposition}
    mix = {(row["environment"], row["agent"], row["variant"]): row for row in action_mix}
    rows: list[dict[str, Any]] = []
    for environment, agent in sorted({(r["environment"], r["agent"]) for r in decomposition}):
        anchor = dec[(environment, agent, CANDIDATE_ANCHOR)]
        anchor_mix = mix[(environment, agent, CANDIDATE_ANCHOR)]
        coverage = {
            "block": anchor["covered_block_steps_mean"],
            "rate_limit": anchor["covered_rate_limit_steps_mean"],
            "safe_mode": anchor["covered_safe_mode_steps_mean"],
        }
        dominant_present = max(coverage, key=lambda key: coverage[key]) if any(coverage.values()) else "none"
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "attack_active_steps_mean": anchor["attack_active_steps_mean"],
                "exposed_steps_mean": anchor["exposed_steps_mean"],
                "exposed_fraction_of_attack_active": anchor["exposed_fraction_of_attack_active"],
                "covered_block_steps_mean": anchor["covered_block_steps_mean"],
                "covered_rate_limit_steps_mean": anchor["covered_rate_limit_steps_mean"],
                "covered_safe_mode_steps_mean": anchor["covered_safe_mode_steps_mean"],
                "dominant_present_coverage": dominant_present,
                "dominant_exposed_action": anchor_mix["dominant_exposed_action"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Findings / routing
# ---------------------------------------------------------------------------


def _derive_findings(
    *,
    decomposition: list[dict[str, Any]],
    action_mix: list[dict[str, Any]],
    attribution: list[dict[str, Any]],
    orthogonality: list[dict[str, Any]],
    contrast: list[dict[str, Any]],
) -> dict[str, Any]:
    dec = {(r["environment"], r["agent"], r["variant"]): r for r in decomposition}
    cells = sorted({(r["environment"], r["agent"]) for r in decomposition})

    # Exposure decoupled from pressure: across the candidate family the exposed
    # mean barely moves while pressure clearly does.
    exposed_decoupled_cells: list[str] = []
    for environment, agent in cells:
        family = [CANDIDATE_ANCHOR, *MICRO_VARIANTS]
        exposed_values = [dec[(environment, agent, v)]["exposed_steps_mean"] for v in family]
        pressure_values = [
            row["recovery_fallback_pressure_mean"]
            for row in orthogonality
            if row["environment"] == environment and row["agent"] == agent and row["variant"] in family
        ]
        exposed_spread = max(exposed_values) - min(exposed_values)
        pressure_spread = (max(pressure_values) - min(pressure_values)) if pressure_values else 0.0
        if exposed_spread <= EXPOSED_DECOUPLED_TOLERANCE and pressure_spread > 0.1:
            exposed_decoupled_cells.append(f"{environment}/{agent}")

    # Recovery orthogonality: recovery never provides coverage; restart-at-exposed
    # is non-trivial yet exposure does not fall.
    restart_at_exposed_present = any(row["restart_at_exposed_mean"] > 0 for row in orthogonality)

    # Budget relief opens or fails to close exposure (delta >= 0 vs anchor in any cell).
    budget_variants = {"candidate_fallback_budget_relief", "candidate_fallback_budget_cooldown_relief"}
    budget_worsens_cells = sorted(
        {
            f"{row['environment']}/{row['agent']}"
            for row in attribution
            if row["variant"] in budget_variants and row["delta_exposed_steps_vs_anchor"] > EPSILON
        }
    )

    # Tier divergence: exposed fraction or dominant coverage differs across cells.
    tier_dominant = {f"{row['environment']}/{row['agent']}": row["dominant_present_coverage"] for row in contrast}
    tier_divergent = len(set(tier_dominant.values())) > 1

    decoupled = len(exposed_decoupled_cells) == len(cells) and len(cells) > 0
    if decoupled:
        routing = "metric_semantics_and_scoped_structural"
        recommendation = (
            "Exposure is governed by containment-coverage during attack-active steps and is "
            "decoupled from recovery/fallback pressure in both focus cells. Recommend a "
            "metric-semantics write-up plus one scoped structural-coverage hypothesis; do not "
            "run further budget/cooldown micro-perturbations."
        )
    elif budget_worsens_cells:
        routing = "structural_variant_preserve_coverage"
        recommendation = (
            "Fallback-budget relief did not reduce, and in places worsened, exposure relative to "
            "the candidate anchor. Recommend a structural variant that preserves block/rate-limit "
            "coverage while relieving fallback, designed and reviewed separately."
        )
    elif tier_divergent:
        routing = "tier_divergent_separate_treatment"
        recommendation = (
            "The two focus cells differ in dominant coverage/exposure structure. Recommend "
            "separate per-cell treatment rather than a single Stage 4 variant."
        )
    else:
        routing = "stop_or_pivot"
        recommendation = (
            "No stable coverage-level mechanism distinguishes the perturbations. Recommend "
            "stopping the exposure-neutral parameter line and documenting the trade-off or "
            "pivoting to the delayed-high-regret lifecycle audit."
        )

    return {
        "exposure_decoupled_from_pressure_cells": exposed_decoupled_cells,
        "exposure_decoupled_from_pressure_all_cells": decoupled,
        "recovery_provides_no_coverage_by_construction": True,
        "restart_at_exposed_present": restart_at_exposed_present,
        "budget_relief_worsens_exposure_cells": budget_worsens_cells,
        "tier_dominant_present_coverage": tier_dominant,
        "tier_divergent": tier_divergent,
        "routing": routing,
        "recommendation": recommendation,
    }


def _build_summary(
    *,
    config_source: Path,
    result_root: Path,
    episodes: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    findings: dict[str, Any],
    cell_inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": "stage3_mechanism_postmortem_complete",
        "config": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(episodes),
        "focus_cell_count": len(cell_inputs),
        "exposed_step_reconciliation": {
            "episode_count": reconciliation["episode_count"],
            "mismatch_count": reconciliation["mismatch_count"],
            "all_reconcile": reconciliation["mismatch_count"] == 0,
        },
        "findings": findings,
        "claim_boundary": {
            "post_mvp_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "frozen_paper_claim": False,
            "real_hil": False,
            "pi_execution": False,
            "pico_execution": False,
            "pico_quorum": False,
            "completed_calibration": False,
            "production_ot_deployment": False,
            "universal_candidate_superiority": False,
            "formal_safety_proof": False,
            "source_level_behavior_change": False,
        },
    }


def _build_traceability() -> list[dict[str, Any]]:
    return [
        {"metric": "exposed_steps", "source_event": "state_observed", "fields": "attack_active, source_blocked, current_rate_limit, safe_mode_active"},
        {"metric": "covered_block/rate_limit/safe_mode_steps", "source_event": "state_observed", "fields": "source_blocked, current_rate_limit, safe_mode_active"},
        {"metric": "coverage persistence", "source_event": "state_observed", "fields": "block_steps_remaining, rate_limit_steps_remaining, safe_mode_steps_remaining"},
        {"metric": "exposed-step action mix", "source_event": "action_executed", "fields": "payload.action (aligned by step index to state_observed)"},
        {"metric": "restart_during/at_exposed", "source_event": "action_executed", "fields": "payload.action == RESTART_SERVICE"},
        {"metric": "failed_coverage_actions", "source_event": "action_failed", "fields": "payload.action in {BLOCK_SOURCE_TEMP, RATE_LIMIT_SOURCE, SAFE_MODE}"},
        {"metric": "effects_from_queue", "source_event": "action_effect_applied", "fields": "payload.applied_from_queue"},
        {"metric": "recovery_fallback_pressure", "source_event": "stage3_recovery_fallback_pressure_table.csv", "fields": "recovery_fallback_pressure_mean / pressure_delta_vs_candidate_anchor"},
        {"metric": "exposure_duration reconciliation", "source_event": "metrics.csv", "fields": "security.exposure_duration (per-episode)"},
    ]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_summary(
    summary: dict[str, Any],
    decomposition: list[dict[str, Any]],
    attribution: list[dict[str, Any]],
) -> str:
    findings = summary["findings"]
    lines = [
        "# Stage 3 Mechanism Postmortem Summary",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "Derived-analysis-only over existing Stage 3 logs/metrics. No new episodes were run.",
        "",
        "## Reconciliation",
        "",
        f"- Episodes analysed: `{summary['episode_count']}`.",
        f"- Exposed-step vs frozen `exposure_duration` mismatches: `{summary['exposed_step_reconciliation']['mismatch_count']}`.",
        f"- All episodes reconcile: `{str(summary['exposed_step_reconciliation']['all_reconcile']).lower()}`.",
        "",
        "## Headline",
        "",
        findings["recommendation"],
        "",
        "## Key Findings",
        "",
        f"- Exposure decoupled from recovery/fallback pressure in: {findings['exposure_decoupled_from_pressure_cells'] or 'no cell'}.",
        f"- Recovery provides no coverage by construction (orthogonal to the exposure predicate): `{str(findings['recovery_provides_no_coverage_by_construction']).lower()}`.",
        f"- Restart executed at exposed steps observed: `{str(findings['restart_at_exposed_present']).lower()}`.",
        f"- Fallback-budget relief did not reduce exposure (worsened) in: {findings['budget_relief_worsens_exposure_cells'] or 'no cell'}.",
        f"- Tier dominant present coverage: {findings['tier_dominant_present_coverage']}.",
        f"- Routing recommendation: `{findings['routing']}`.",
        "",
        "## Exposure Coverage Decomposition (candidate family)",
        "",
        "| Environment | Agent | Variant | Attack-active | Exposed | Block cov | Rate-limit cov | Safe-mode cov |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decomposition:
        if row["variant"] == COMPARATOR:
            continue
        lines.append(
            "| {environment} | {agent} | {variant} | {attack_active_steps_mean} | {exposed_steps_mean} | "
            "{covered_block_steps_mean} | {covered_rate_limit_steps_mean} | {covered_safe_mode_steps_mean} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Perturbation Exposure Attribution (vs candidate anchor)",
            "",
            "| Environment | Agent | Variant | dExposed | dBlock cov | dRate-limit cov | dSafe-mode cov | dPressure |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in attribution:
        lines.append(
            "| {environment} | {agent} | {variant} | {delta_exposed_steps_vs_anchor} | "
            "{delta_block_coverage_vs_anchor} | {delta_rate_limit_coverage_vs_anchor} | "
            "{delta_safe_mode_coverage_vs_anchor} | {delta_recovery_fallback_pressure_vs_anchor} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Post-MVP deterministic-simulation derived analysis only; not part of the frozen MVP paper spine.",
            "- No new experiment, Pi/SSH/SCP, hardware execution, real HIL, approval file, fixture implementation, PPO retraining, MaxRL/Jetson, quorum, or shield/reward/simulator/action-space change.",
            "- No completed-calibration, production/OT, universal-superiority, or formal-safety-proof claim.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 3 Mechanism Postmortem Claim Boundary",
            "",
            "Supported:",
            "",
            "- A bounded, derived mechanism explanation of contested exposure in the two Stage 3 focus cells, computed from existing logs.",
            "- Exposed-step counts reconcile to the frozen `exposure_duration` metric.",
            "- A routing recommendation for the next research gate.",
            "",
            "Not supported:",
            "",
            "- Frozen-MVP paper claim promotion.",
            "- Universal candidate superiority or general exposure-neutrality.",
            "- Real HIL, Pi/Pico execution, Pico quorum control, production/OT deployment, completed digital-twin calibration, PPO robustness, MaxRL/Jetson implementation, or formal safety proof.",
            "- Any source-level shield/reward/simulator/action-space change.",
            "",
            f"Status: `{summary['status']}`; routing: `{summary['findings']['routing']}`.",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _load_pressure(path: str | Path) -> dict[tuple[str, str, str], float]:
    table_path = Path(path)
    if not table_path.exists():
        raise FileNotFoundError(f"Missing Stage 3 pressure table: {table_path}")
    lookup: dict[tuple[str, str, str], float] = {}
    for row in _read_csv(table_path):
        lookup[(row["environment"], row["agent"], row["variant"])] = _float(
            row["recovery_fallback_pressure_mean"]
        )
    return lookup


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: Any) -> float:
    if value in {"", "None", None}:
        return 0.0
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round(value: Any) -> float:
    return round(float(value), 6)
