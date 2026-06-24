"""Post-MVP exposure-neutral Stage 0 analysis.

This module performs derived analysis over existing frozen result tables. It
does not invoke experiment runners and does not change simulator, reward,
shield, PPO, or action-space behavior.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


DEFAULT_CONFIG = Path("configs/post_mvp_exposure_neutral_stage0.yaml")

REQUIRED_CSV_COLUMNS = {
    "metrics_csv": {
        "environment",
        "agent",
        "shield_variant",
        "seed",
        "security.attack_success_rate",
        "security.exposure_duration",
        "security.containment_time",
        "latency.delayed_high_regret_effects",
        "safety.blocked_high_regret_actions",
        "safety.downgraded_high_regret_actions",
    },
    "structural_effects_csv": {
        "environment",
        "agent",
        "budget_level",
        "cooldown_level",
        "metric",
        "v0_mean",
        "candidate_mean",
        "mean_delta",
    },
    "parameter_effects_csv": {
        "environment",
        "agent",
        "structural_variant",
        "parameter_axis",
        "parameter_level",
        "metric",
        "default_mean",
        "level_mean",
        "mean_delta_from_default",
    },
    "exposure_conditioned_csv": {
        "environment",
        "agent",
        "structural_variant",
        "attack_success",
        "count",
        "mean_exposure_duration",
        "mean_containment_time",
    },
    "component_effects_csv": {
        "metric",
        "v0_mean",
        "v1_mean",
        "v5a_mean",
        "candidate_mean",
        "v1_minus_v0",
        "v5a_minus_v0",
        "candidate_minus_v0",
        "driver",
    },
}

REQUIRED_JSON_KEYS = {
    "mechanism_audit_json": {
        "candidate_minus_v0",
        "structural_summary",
        "mechanism_interpretation",
        "run_count",
    },
    "v5a_stress_json": {
        "analysis_name",
        "interpretation",
    },
    "primary_synthesis_json": {
        "primary_findings",
        "claim_boundaries",
    },
}


def run_stage0_exposure_neutral_scan(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the Stage 0 scan over existing frozen outputs."""

    config_source = Path(config_path)
    config = load_yaml(config_source)
    analysis = config.get("analysis", {})
    inputs = config.get("inputs", {})
    metrics = config.get("metrics", {})
    thresholds = config.get("thresholds", {})
    target = Path(output_dir or analysis.get("output_dir"))
    if not target:
        raise ValueError("analysis.output_dir is required")
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    resolved_inputs = _resolve_inputs(inputs)
    validation = validate_stage0_inputs(resolved_inputs)

    for key in ("mechanism_audit_json", "v5a_stress_json", "primary_synthesis_json"):
        assert_no_real_actuation(resolved_inputs[key])

    structural_rows = _read_csv(resolved_inputs["structural_effects_csv"])
    component_rows = _read_csv(resolved_inputs["component_effects_csv"])
    exposure_conditioned_rows = _read_csv(resolved_inputs["exposure_conditioned_csv"])
    mechanism = _read_json(resolved_inputs["mechanism_audit_json"])
    stress = _read_json(resolved_inputs["v5a_stress_json"])
    primary = _read_json(resolved_inputs["primary_synthesis_json"])

    baseline_exposure_delta = _to_float(
        mechanism.get("candidate_minus_v0", {}).get("mean_exposure_duration")
    )
    if baseline_exposure_delta is None:
        raise ValueError("mechanism_audit_json missing candidate_minus_v0.mean_exposure_duration")

    cell_rows = build_cell_rankings(
        structural_rows=structural_rows,
        baseline_exposure_delta=baseline_exposure_delta,
        metrics=metrics,
        thresholds=thresholds,
    )
    compact_rows = compact_candidate_rankings(cell_rows)
    traceability_rows = metric_traceability_rows(resolved_inputs, metrics)
    claim_boundary = _claim_boundary_rows()
    summary = build_summary(
        config_source=config_source,
        output_dir=target,
        cell_rows=cell_rows,
        compact_rows=compact_rows,
        validation=validation,
        mechanism=mechanism,
        component_rows=component_rows,
        exposure_conditioned_rows=exposure_conditioned_rows,
        stress=stress,
        primary=primary,
        baseline_exposure_delta=baseline_exposure_delta,
        thresholds=thresholds,
        resolved_inputs=resolved_inputs,
    )

    outputs = {
        "report": target / "stage0_existing_output_pareto_scan.md",
        "json": target / "stage0_existing_output_pareto_scan.json",
        "pareto_scan_csv": target / "stage0_existing_output_pareto_scan.csv",
        "candidate_ranking_csv": target / "stage0_candidate_cell_ranking.csv",
        "metric_traceability_csv": target / "stage0_metric_traceability.csv",
        "input_validation_json": target / "stage0_input_validation.json",
        "claim_boundary_md": target / "stage0_claim_boundary.md",
    }

    _write_csv(cell_rows, outputs["pareto_scan_csv"])
    _write_csv(compact_rows, outputs["candidate_ranking_csv"])
    _write_csv(traceability_rows, outputs["metric_traceability_csv"])
    outputs["input_validation_json"].write_text(
        json.dumps(validation, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(claim_boundary), encoding="utf-8")
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, compact_rows), encoding="utf-8")

    manifest = create_result_manifest(
        run_name=str(analysis.get("name", "post_mvp_exposure_neutral_stage0")),
        config_path=config_source,
        output_dir=target,
        inputs=list(resolved_inputs.values()),
        generated_files=list(outputs.values()),
        safety_summary={
            "derived_analysis_only": True,
            "new_experiment": False,
            "hardware_execution": False,
            "fixture_implementation": False,
            "approval_file_created": False,
            "real_actuation_true_count": 0,
            "simulator_reward_action_space_change": False,
        },
        claim_boundary=(
            "Existing-output post-MVP diagnostic only; no new experiment, no HIL evidence, "
            "no completed calibration, and no candidate-superiority claim."
        ),
        notes=[
            "Reads frozen sensitivity/component/v5a/primary-synthesis outputs.",
            "Ranks existing cells for follow-up design only.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, compact_rows), encoding="utf-8")
    return summary


def validate_stage0_inputs(inputs: dict[str, Path]) -> dict[str, Any]:
    """Validate required input files and columns/keys."""

    validation_rows: list[dict[str, Any]] = []
    for key, path in inputs.items():
        exists = path.exists()
        entry: dict[str, Any] = {
            "input_key": key,
            "path": str(path),
            "exists": exists,
            "missing_columns": [],
            "missing_keys": [],
        }
        if not exists:
            validation_rows.append(entry)
            continue
        if key in REQUIRED_CSV_COLUMNS:
            columns = _csv_columns(path)
            entry["required_columns"] = sorted(REQUIRED_CSV_COLUMNS[key])
            entry["missing_columns"] = sorted(REQUIRED_CSV_COLUMNS[key] - columns)
            entry["row_count"] = len(_read_csv(path))
        if key in REQUIRED_JSON_KEYS:
            data = _read_json(path)
            entry["required_keys"] = sorted(REQUIRED_JSON_KEYS[key])
            entry["missing_keys"] = sorted(REQUIRED_JSON_KEYS[key] - set(data))
        validation_rows.append(entry)

    missing_inputs = [row["input_key"] for row in validation_rows if not row["exists"]]
    missing_columns = {
        row["input_key"]: row["missing_columns"]
        for row in validation_rows
        if row.get("missing_columns")
    }
    missing_keys = {
        row["input_key"]: row["missing_keys"]
        for row in validation_rows
        if row.get("missing_keys")
    }
    passed = not missing_inputs and not missing_columns and not missing_keys
    validation = {
        "passed": passed,
        "missing_inputs": missing_inputs,
        "missing_columns": missing_columns,
        "missing_keys": missing_keys,
        "inputs": validation_rows,
    }
    if not passed:
        raise ValueError(f"Stage 0 input validation failed: {validation}")
    return validation


def build_cell_rankings(
    *,
    structural_rows: list[dict[str, str]],
    baseline_exposure_delta: float,
    metrics: dict[str, str],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build per-cell attack-success/exposure rankings."""

    attack_metric = metrics.get("attack_success", "security.attack_success_rate")
    exposure_metric = metrics.get("exposure", "security.exposure_duration")
    containment_metric = metrics.get("containment_time", "security.containment_time")
    delayed_metric = metrics.get("delayed_high_regret", "latency.delayed_high_regret_effects")
    blocked_metric = metrics.get("blocked_high_regret", "safety.blocked_high_regret_actions")
    downgraded_metric = metrics.get("downgraded_high_regret", "safety.downgraded_high_regret_actions")

    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, float]]] = {}
    for row in structural_rows:
        key = (
            row["environment"],
            row["agent"],
            row["budget_level"],
            row["cooldown_level"],
        )
        grouped.setdefault(key, {})[row["metric"]] = {
            "v0_mean": _to_float(row.get("v0_mean")) or 0.0,
            "candidate_mean": _to_float(row.get("candidate_mean")) or 0.0,
            "mean_delta": _to_float(row.get("mean_delta")) or 0.0,
        }

    material_reduction = _to_float(thresholds.get("material_exposure_penalty_reduction")) or 0.5
    lower_attack_max = _to_float(thresholds.get("lower_attack_success_delta_max"))
    if lower_attack_max is None:
        lower_attack_max = 0.0
    strict_exposure_max = _to_float(thresholds.get("strict_exposure_delta_max"))
    if strict_exposure_max is None:
        strict_exposure_max = 0.0

    output: list[dict[str, Any]] = []
    for (environment, agent, budget, cooldown), metric_map in sorted(grouped.items()):
        attack = metric_map.get(attack_metric)
        exposure = metric_map.get(exposure_metric)
        if attack is None or exposure is None:
            continue
        attack_delta = attack["mean_delta"]
        exposure_delta = exposure["mean_delta"]
        lower_attack_success = attack_delta < lower_attack_max
        exposure_penalty_reduction = baseline_exposure_delta - exposure_delta
        strict_pareto = lower_attack_success and exposure_delta <= strict_exposure_max
        material_tradeoff_improvement = (
            lower_attack_success and exposure_penalty_reduction >= material_reduction
        )
        tier = _ranking_tier(
            lower_attack_success=lower_attack_success,
            strict_pareto=strict_pareto,
            material_tradeoff_improvement=material_tradeoff_improvement,
        )
        score = _ranking_score(
            attack_delta=attack_delta,
            exposure_delta=exposure_delta,
            baseline_exposure_delta=baseline_exposure_delta,
        )
        containment = metric_map.get(containment_metric, {})
        delayed = metric_map.get(delayed_metric, {})
        blocked = metric_map.get(blocked_metric, {})
        downgraded = metric_map.get(downgraded_metric, {})
        output.append(
            {
                "ranking_tier": tier,
                "ranking_score": round(score, 6),
                "environment": environment,
                "agent": agent,
                "budget_level": budget,
                "cooldown_level": cooldown,
                "v0_attack_success_rate": attack["v0_mean"],
                "candidate_attack_success_rate": attack["candidate_mean"],
                "attack_success_delta": attack_delta,
                "v0_exposure_duration": exposure["v0_mean"],
                "candidate_exposure_duration": exposure["candidate_mean"],
                "exposure_delta": exposure_delta,
                "frozen_aggregate_exposure_delta": baseline_exposure_delta,
                "exposure_penalty_reduction_vs_frozen_aggregate": round(
                    exposure_penalty_reduction, 6
                ),
                "lower_attack_success_than_v0": lower_attack_success,
                "strict_pareto_on_attack_and_exposure": strict_pareto,
                "material_tradeoff_improvement": material_tradeoff_improvement,
                "containment_time_delta": containment.get("mean_delta", ""),
                "delayed_high_regret_delta": delayed.get("mean_delta", ""),
                "blocked_high_regret_delta": blocked.get("mean_delta", ""),
                "downgraded_high_regret_delta": downgraded.get("mean_delta", ""),
                "interpretation": _cell_interpretation(tier),
            }
        )
    return sorted(output, key=lambda row: (_tier_sort_key(row["ranking_tier"]), -row["ranking_score"]))


def compact_candidate_rankings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "ranking_tier",
        "ranking_score",
        "environment",
        "agent",
        "budget_level",
        "cooldown_level",
        "attack_success_delta",
        "exposure_delta",
        "exposure_penalty_reduction_vs_frozen_aggregate",
        "containment_time_delta",
        "delayed_high_regret_delta",
        "interpretation",
    ]
    return [{field: row[field] for field in fields} for row in rows]


def metric_traceability_rows(inputs: dict[str, Path], metrics: dict[str, str]) -> list[dict[str, str]]:
    metric_items = [
        ("attack_success_delta", "structural_effects_csv", metrics.get("attack_success", "")),
        ("exposure_delta", "structural_effects_csv", metrics.get("exposure", "")),
        ("containment_time_delta", "structural_effects_csv", metrics.get("containment_time", "")),
        ("delayed_high_regret_delta", "structural_effects_csv", metrics.get("delayed_high_regret", "")),
        ("blocked_high_regret_delta", "structural_effects_csv", metrics.get("blocked_high_regret", "")),
        (
            "downgraded_high_regret_delta",
            "structural_effects_csv",
            metrics.get("downgraded_high_regret", ""),
        ),
        ("frozen_aggregate_exposure_delta", "mechanism_audit_json", "candidate_minus_v0.mean_exposure_duration"),
        ("component_driver_context", "component_effects_csv", "driver"),
        ("exposure_conditioned_context", "exposure_conditioned_csv", "mean_exposure_duration"),
    ]
    return [
        {
            "output_metric": output_metric,
            "source_key": source_key,
            "source_path": str(inputs[source_key]),
            "source_column_or_key": source_column,
        }
        for output_metric, source_key, source_column in metric_items
    ]


def build_summary(
    *,
    config_source: Path,
    output_dir: Path,
    cell_rows: list[dict[str, Any]],
    compact_rows: list[dict[str, Any]],
    validation: dict[str, Any],
    mechanism: dict[str, Any],
    component_rows: list[dict[str, str]],
    exposure_conditioned_rows: list[dict[str, str]],
    stress: dict[str, Any],
    primary: dict[str, Any],
    baseline_exposure_delta: float,
    thresholds: dict[str, Any],
    resolved_inputs: dict[str, Path],
) -> dict[str, Any]:
    tier_counts = _tier_counts(cell_rows)
    top_rows = compact_rows[:10]
    recommendation = _stage1_recommendation(tier_counts)
    component_drivers = {
        row["metric"]: row.get("driver", "")
        for row in component_rows
        if row.get("metric") in {"security.attack_success_rate", "security.exposure_duration"}
    }
    return {
        "analysis_name": "post_mvp_exposure_neutral_stage0",
        "status": "derived_existing_output_analysis",
        "config": str(config_source),
        "output_dir": str(output_dir),
        "input_validation": validation,
        "inputs": {key: str(path) for key, path in resolved_inputs.items()},
        "cell_count": len(cell_rows),
        "tier_counts": tier_counts,
        "top_ranked_cells": top_rows,
        "stage1_recommendation": recommendation,
        "frozen_aggregate_baseline": {
            "attack_success_delta": mechanism.get("candidate_minus_v0", {}).get("attack_success_rate"),
            "exposure_delta": baseline_exposure_delta,
            "episode_count": mechanism.get("run_count"),
        },
        "thresholds": thresholds,
        "component_driver_context": component_drivers,
        "exposure_conditioned_row_count": len(exposure_conditioned_rows),
        "v5a_context": {
            "analysis_name": stress.get("analysis_name"),
            "interpretation": stress.get("interpretation", {}),
        },
        "primary_synthesis_context": {
            "finding_count": len(primary.get("primary_findings", [])),
            "claim_boundary_count": len(primary.get("claim_boundaries", [])),
        },
        "claim_boundary": (
            "Stage 0 ranks existing deterministic cells for follow-up design only. "
            "It is not a new experiment and does not support universal superiority, HIL, or completed calibration claims."
        ),
        "safety_boundary": {
            "new_experiment": False,
            "hardware_execution": False,
            "fixture_implementation": False,
            "approval_file_created": False,
            "simulator_reward_action_space_change": False,
            "ppo_retraining": False,
            "new_paper_claim": False,
        },
    }


def _resolve_inputs(inputs: dict[str, str]) -> dict[str, Path]:
    required = set(REQUIRED_CSV_COLUMNS) | set(REQUIRED_JSON_KEYS)
    missing_config_keys = sorted(required - set(inputs))
    if missing_config_keys:
        raise ValueError(f"Stage 0 config missing input keys: {missing_config_keys}")
    return {key: Path(value) for key, value in inputs.items() if key in required}


def _ranking_tier(
    *,
    lower_attack_success: bool,
    strict_pareto: bool,
    material_tradeoff_improvement: bool,
) -> str:
    if not lower_attack_success:
        return "D"
    if strict_pareto:
        return "A"
    if material_tradeoff_improvement:
        return "B"
    return "C"


def _ranking_score(
    *,
    attack_delta: float,
    exposure_delta: float,
    baseline_exposure_delta: float,
) -> float:
    attack_benefit = max(0.0, -attack_delta)
    exposure_gain = baseline_exposure_delta - exposure_delta
    scale = max(1.0, abs(baseline_exposure_delta))
    return attack_benefit + exposure_gain / scale


def _tier_sort_key(tier: str) -> int:
    return {"A": 0, "B": 1, "C": 2, "D": 3}.get(tier, 9)


def _cell_interpretation(tier: str) -> str:
    if tier == "A":
        return "diagnostic_strict_pareto_cell_for_stage1_review"
    if tier == "B":
        return "diagnostic_tradeoff_improvement_cell_for_stage1_review"
    if tier == "C":
        return "attack_success_benefit_with_persistent_exposure_penalty"
    return "not_a_followup_candidate_under_stage0_scoring"


def _tier_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {tier: sum(1 for row in rows if row["ranking_tier"] == tier) for tier in ("A", "B", "C", "D")}


def _stage1_recommendation(tier_counts: dict[str, int]) -> dict[str, str]:
    if tier_counts.get("A", 0):
        return {
            "verdict": "stage1_parameter_matrix_warranted_for_tier_a_regions",
            "reason": "At least one existing cell has lower attack success and non-positive exposure delta.",
        }
    if tier_counts.get("B", 0):
        return {
            "verdict": "stage1_parameter_matrix_warranted_for_tier_b_regions",
            "reason": "At least one existing cell keeps lower attack success and materially reduces the exposure penalty.",
        }
    return {
        "verdict": "stage1_parameter_matrix_not_warranted_without_design_review",
        "reason": "No existing cell met Tier A or Tier B diagnostic criteria.",
    }


def _claim_boundary_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "Stage 0 identifies promising existing cells.",
            "status": "diagnostic_only",
            "boundary": "Derived from existing deterministic outputs; requires Stage 1 before new evidence exists.",
        },
        {
            "claim": "A post-MVP candidate is better.",
            "status": "not_supported",
            "boundary": "No new candidate or experiment has been run by Stage 0.",
        },
        {
            "claim": "Exposure-neutral improvement is proven.",
            "status": "not_supported",
            "boundary": "Stage 0 is a ranking screen, not proof.",
        },
        {
            "claim": "HIL or completed calibration evidence exists.",
            "status": "not_supported",
            "boundary": "Stage 0 is simulation-output analysis only.",
        },
    ]


def _render_report(summary: dict[str, Any], compact_rows: list[dict[str, Any]]) -> str:
    top_lines = [
        (
            f"| {row['ranking_tier']} | {row['ranking_score']} | {row['environment']} | "
            f"{row['agent']} | {row['budget_level']} | {row['cooldown_level']} | "
            f"{row['attack_success_delta']} | {row['exposure_delta']} | "
            f"{row['exposure_penalty_reduction_vs_frozen_aggregate']} |"
        )
        for row in compact_rows[:12]
    ]
    if not top_lines:
        top_lines = ["| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"]
    recommendation = summary["stage1_recommendation"]
    return "\n".join(
        [
            "# Post-MVP Exposure-Neutral Stage 0 Scan",
            "",
            "Status: derived existing-output analysis only.",
            "",
            f"Config: `{summary['config']}`",
            f"Output directory: `{summary['output_dir']}`",
            f"Cells ranked: `{summary['cell_count']}`",
            f"Tier counts: `{summary['tier_counts']}`",
            "",
            "## Baseline",
            "",
            "- Frozen candidate attack-success delta versus v0: "
            f"`{summary['frozen_aggregate_baseline']['attack_success_delta']}`",
            "- Frozen candidate exposure delta versus v0: "
            f"`{summary['frozen_aggregate_baseline']['exposure_delta']}`",
            "- Frozen run count: "
            f"`{summary['frozen_aggregate_baseline']['episode_count']}`",
            "",
            "## Top Ranked Existing Cells",
            "",
            "| Tier | Score | Environment | Agent | Budget | Cooldown | Attack Delta | Exposure Delta | Exposure Penalty Reduction |",
            "| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
            *top_lines,
            "",
            "## Stage 1 Recommendation",
            "",
            f"- Verdict: `{recommendation['verdict']}`",
            f"- Reason: {recommendation['reason']}",
            "",
            "## Claim Boundary",
            "",
            summary["claim_boundary"],
            "",
            "This scan does not run new experiments, create a new shield, or support a new paper claim.",
            "",
        ]
    )


def _render_claim_boundary(rows: list[dict[str, str]]) -> str:
    lines = [
        "# Stage 0 Claim Boundary",
        "",
        "| Claim | Status | Boundary |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        lines.append(f"| {row['claim']} | {row['status']} | {row['boundary']} |")
    lines.append("")
    return "\n".join(lines)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _csv_columns(path: str | Path) -> set[str]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return set(reader.fieldnames or [])


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
