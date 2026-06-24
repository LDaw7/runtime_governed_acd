"""Post-MVP Stage 3 micro-perturbation matrix analysis."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_DESIGN_CONFIG = Path("configs/post_mvp_stage3_micro_perturbation_design.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage3_micro_perturbation_matrix"
)
DEFAULT_STAGE2_DIRECT_TABLE = Path(
    "results/post_mvp_exposure_neutral_shield/stage2_confirmation_matrix/"
    "stage2_direct_comparison_table.csv"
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
KEY_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.attack_dwell_time",
    "security.exposure_duration",
    "safety.shield_intervention_rate",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "safety.reason_budget_recovery_exhausted_count",
    "safety.reason_budget_fallback_exhausted_count",
    "safety.reason_cooldown_recovery_active_count",
    "safety.reason_cooldown_fallback_active_count",
    "latency.delayed_high_regret_effects",
)
PRESSURE_METRICS = (
    "safety.reason_budget_recovery_exhausted_count",
    "safety.reason_budget_fallback_exhausted_count",
    "safety.reason_cooldown_recovery_active_count",
    "safety.reason_cooldown_fallback_active_count",
)
PRIMARY_OVERLAP_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "latency.delayed_high_regret_effects",
)
EPSILON = 1e-6


def run_stage3_micro_perturbation_analysis(
    *,
    design_config_path: str | Path = DEFAULT_DESIGN_CONFIG,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path | None = None,
    stage2_direct_table: str | Path = DEFAULT_STAGE2_DIRECT_TABLE,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Summarise the authorized Stage 3 deterministic simulation-only matrix."""

    config_source = Path(design_config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or result_root)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    design = load_yaml(config_source)["stage3_design"]
    rows, cell_inputs = load_stage3_metrics(design, result_root)
    validate_stage3_rows(rows, design)

    grouped = build_metric_summary(rows, design)
    direct_rows = build_direct_comparisons(grouped)
    seed_rows = build_seed_paired_summary(rows, design)
    pressure_rows = build_pressure_table(grouped)
    overlap_rows = build_v1_candidate_overlap(grouped)
    stage2_anchor_exposure = load_stage2_anchor_exposure(stage2_direct_table)
    pass_fail_rows = build_pass_fail_rows(
        direct_rows=direct_rows,
        seed_rows=seed_rows,
        pressure_rows=pressure_rows,
        design=design,
        stage2_anchor_exposure=stage2_anchor_exposure,
    )
    trace_validation = build_trace_validation(rows, result_root, cell_inputs)
    summary = build_summary(
        design=design,
        rows=rows,
        cell_inputs=cell_inputs,
        direct_rows=direct_rows,
        seed_rows=seed_rows,
        pressure_rows=pressure_rows,
        overlap_rows=overlap_rows,
        pass_fail_rows=pass_fail_rows,
        trace_validation=trace_validation,
        result_root=result_root,
        config_source=config_source,
    )

    outputs = {
        "combined_metrics_csv": target / "stage3_combined_metrics.csv",
        "metric_summary_csv": target / "stage3_metric_summary_table.csv",
        "direct_comparison_csv": target / "stage3_direct_comparison_table.csv",
        "seed_paired_csv": target / "stage3_seed_paired_table.csv",
        "pressure_csv": target / "stage3_recovery_fallback_pressure_table.csv",
        "overlap_csv": target / "stage3_v1_candidate_overlap_table.csv",
        "pass_fail_csv": target / "stage3_pass_fail_table.csv",
        "pass_fail_report": target / "stage3_pass_fail_report.md",
        "trace_validation_report": target / "stage3_trace_validation_report.md",
        "claim_boundary_md": target / "stage3_claim_boundary.md",
        "summary_md": target / "stage3_micro_perturbation_summary.md",
        "summary_json": target / "stage3_micro_perturbation_summary.json",
        "config_snapshot_tier2": target / "config_snapshot_degraded_tier2_heuristic_defender.yaml",
        "config_snapshot_tier3": target / "config_snapshot_degraded_tier3_risky_autonomous_stub.yaml",
    }
    _write_csv(rows, outputs["combined_metrics_csv"])
    _write_csv(grouped, outputs["metric_summary_csv"])
    _write_csv(direct_rows, outputs["direct_comparison_csv"])
    _write_csv(seed_rows, outputs["seed_paired_csv"])
    _write_csv(pressure_rows, outputs["pressure_csv"])
    _write_csv(overlap_rows, outputs["overlap_csv"])
    _write_csv(pass_fail_rows, outputs["pass_fail_csv"])
    outputs["pass_fail_report"].write_text(
        render_pass_fail_report(summary, pass_fail_rows), encoding="utf-8"
    )
    outputs["trace_validation_report"].write_text(
        render_trace_validation_report(trace_validation), encoding="utf-8"
    )
    outputs["claim_boundary_md"].write_text(render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_md"].write_text(render_summary_report(summary, pass_fail_rows), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _write_config_snapshots(outputs)

    manifest = create_result_manifest(
        run_name="post_mvp_stage3_micro_perturbation_analysis",
        command=["python", "scripts/analyse_post_mvp_stage3_micro_perturbation.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[
            config_source,
            stage2_direct_table,
            *[item["metrics_path"] for item in cell_inputs],
        ],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "stage3_matrix_executed_after_explicit_user_authorization": True,
            "episode_count": summary["episode_count"],
            "hardware_execution": False,
            "pi_execution": False,
            "pico_execution": False,
            "pico_shadow_witness": False,
            "approval_file_created": False,
            "real_actuation_true_count": 0,
            "fixture_implementation": False,
            "ppo_retraining": False,
            "simulator_reward_action_space_change": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP deterministic simulation-only Stage 3 result. It is not part "
            "of the frozen MVP paper evidence spine and does not support HIL, "
            "hardware, completed calibration, Pico quorum, production/OT, formal "
            "safety, or universal-superiority claims."
        ),
        notes=[
            "Analyses two authorized per-cell Stage 3 simulation outputs.",
            "Source converted configs retain fail-closed guardrail metadata.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["summary_md"].write_text(render_summary_report(summary, pass_fail_rows), encoding="utf-8")
    return summary


def load_stage3_metrics(
    design: dict[str, Any],
    result_root: Path,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows: list[dict[str, str]] = []
    cell_inputs: list[dict[str, Any]] = []
    for cell in design["focus_cells"]:
        environment = str(cell["environment"])
        agent = str(cell["agent"])
        cell_dir = result_root / f"{environment}_{agent}"
        metrics_path = cell_dir / "metrics.csv"
        logs_dir = cell_dir / "logs"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing Stage 3 metrics: {metrics_path}")
        cell_rows = _read_csv(metrics_path)
        for row in cell_rows:
            row["stage3_cell"] = f"{environment}/{agent}"
            rows.append(row)
        cell_inputs.append(
            {
                "environment": environment,
                "agent": agent,
                "cell_dir": str(cell_dir),
                "metrics_path": metrics_path,
                "logs_dir": logs_dir,
                "row_count": len(cell_rows),
                "log_count": len(list(logs_dir.glob("*.jsonl"))) if logs_dir.exists() else 0,
            }
        )
    return rows, cell_inputs


def validate_stage3_rows(rows: list[dict[str, str]], design: dict[str, Any]) -> None:
    if not rows:
        raise ValueError("Stage 3 metrics are empty")
    required = {
        "run_id",
        "environment",
        "base_agent",
        "shield_variant",
        "seed",
        "episode",
        *KEY_METRICS,
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Stage 3 metrics missing columns: {sorted(missing)}")
    expected_variants = [str(variant["name"]) for variant in design["shield_variants"]]
    expected_cells = {
        (str(cell["environment"]), str(cell["agent"])) for cell in design["focus_cells"]
    }
    expected_seeds = {str(seed) for seed in design["seeds"]}
    actual_cells = {(row["environment"], row["base_agent"]) for row in rows}
    actual_variants = {row["shield_variant"] for row in rows}
    actual_seeds = {row["seed"] for row in rows}
    if actual_cells != expected_cells:
        raise ValueError(f"Stage 3 cells mismatch: {sorted(actual_cells)}")
    if actual_variants != set(expected_variants):
        raise ValueError(f"Stage 3 variants mismatch: {sorted(actual_variants)}")
    if actual_seeds != expected_seeds:
        raise ValueError(f"Stage 3 seeds mismatch: {sorted(actual_seeds)}")
    if len(rows) != int(design["planned_episode_count"]):
        raise ValueError(f"Stage 3 row count mismatch: {len(rows)}")


def build_metric_summary(
    rows: list[dict[str, str]],
    design: dict[str, Any],
) -> list[dict[str, Any]]:
    variants = [str(variant["name"]) for variant in design["shield_variants"]]
    cells = sorted({(row["environment"], row["base_agent"]) for row in rows})
    summary_rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        for variant in variants:
            selected = [
                row
                for row in rows
                if row["environment"] == environment
                and row["base_agent"] == agent
                and row["shield_variant"] == variant
            ]
            if not selected:
                continue
            output: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
            }
            for metric in KEY_METRICS:
                output[metric] = _round(_mean([_float(row[metric]) for row in selected]))
            output["recovery_fallback_pressure"] = _round(
                sum(float(output[metric]) for metric in PRESSURE_METRICS)
            )
            summary_rows.append(output)
    return summary_rows


def build_direct_comparisons(grouped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["environment"], row["agent"], row["variant"]): row for row in grouped}
    cells = sorted({(row["environment"], row["agent"]) for row in grouped})
    rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        comparator = by_key[(environment, agent, COMPARATOR)]
        for row in grouped:
            if row["environment"] != environment or row["agent"] != agent:
                continue
            if row["variant"] == COMPARATOR:
                continue
            output: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "comparator": COMPARATOR,
                "variant": row["variant"],
                "episode_count": row["episode_count"],
            }
            for metric in KEY_METRICS:
                output[f"{metric}_mean"] = row[metric]
                output[f"{metric}_comparator_mean"] = comparator[metric]
                output[f"{metric}_delta"] = _round(float(row[metric]) - float(comparator[metric]))
            output["recovery_fallback_pressure_mean"] = row["recovery_fallback_pressure"]
            output["recovery_fallback_pressure_comparator_mean"] = comparator[
                "recovery_fallback_pressure"
            ]
            output["recovery_fallback_pressure_delta"] = _round(
                float(row["recovery_fallback_pressure"])
                - float(comparator["recovery_fallback_pressure"])
            )
            output["lower_attack_success"] = str(
                output["security.attack_success_rate_delta"] < 0
            ).lower()
            output["exposure_improved_or_equal"] = str(
                output["security.exposure_duration_delta"] <= 0
            ).lower()
            output["attack_and_exposure_improved"] = str(
                output["security.attack_success_rate_delta"] < 0
                and output["security.exposure_duration_delta"] <= 0
            ).lower()
            rows.append(output)
    return rows


def build_seed_paired_summary(
    rows: list[dict[str, str]],
    design: dict[str, Any],
) -> list[dict[str, Any]]:
    by_key = {
        (
            row["environment"],
            row["base_agent"],
            row["shield_variant"],
            row["seed"],
        ): row
        for row in rows
    }
    variants = [str(variant["name"]) for variant in design["shield_variants"]]
    cells = sorted({(row["environment"], row["base_agent"]) for row in rows})
    seeds = sorted({row["seed"] for row in rows}, key=lambda value: int(value))
    output_rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        for variant in variants:
            if variant == COMPARATOR:
                continue
            attack_deltas: list[float] = []
            exposure_deltas: list[float] = []
            containment_deltas: list[float] = []
            delayed_deltas: list[float] = []
            pressure_deltas: list[float] = []
            for seed in seeds:
                baseline = by_key.get((environment, agent, COMPARATOR, seed))
                candidate = by_key.get((environment, agent, variant, seed))
                if baseline is None or candidate is None:
                    continue
                attack_delta = _delta(candidate, baseline, "security.attack_success_rate")
                exposure_delta = _delta(candidate, baseline, "security.exposure_duration")
                attack_deltas.append(attack_delta)
                exposure_deltas.append(exposure_delta)
                containment_deltas.append(_delta(candidate, baseline, "security.containment_time"))
                delayed_deltas.append(
                    _delta(candidate, baseline, "latency.delayed_high_regret_effects")
                )
                pressure_deltas.append(_pressure(candidate) - _pressure(baseline))
            output_rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "paired_seed_count": len(attack_deltas),
                    "attack_delta_mean": _round(_mean(attack_deltas)),
                    "attack_delta_stdev": _round(_sample_stdev(attack_deltas)),
                    "exposure_delta_mean": _round(_mean(exposure_deltas)),
                    "exposure_delta_stdev": _round(_sample_stdev(exposure_deltas)),
                    "containment_time_delta_mean": _round(_mean(containment_deltas)),
                    "delayed_high_regret_delta_mean": _round(_mean(delayed_deltas)),
                    "pressure_delta_mean": _round(_mean(pressure_deltas)),
                    "lower_attack_seed_count": sum(delta < 0 for delta in attack_deltas),
                    "exposure_improved_or_equal_seed_count": sum(
                        delta <= 0 for delta in exposure_deltas
                    ),
                    "attack_and_exposure_improved_seed_count": sum(
                        attack < 0 and exposure <= 0
                        for attack, exposure in zip(attack_deltas, exposure_deltas, strict=True)
                    ),
                }
            )
    return output_rows


def build_pressure_table(grouped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["environment"], row["agent"], row["variant"]): row for row in grouped}
    cells = sorted({(row["environment"], row["agent"]) for row in grouped})
    output_rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        comparator = by_key[(environment, agent, COMPARATOR)]
        anchor = by_key[(environment, agent, CANDIDATE_ANCHOR)]
        for row in grouped:
            if row["environment"] != environment or row["agent"] != agent:
                continue
            pressure = float(row["recovery_fallback_pressure"])
            pressure_vs_anchor = _round(pressure - float(anchor["recovery_fallback_pressure"]))
            output: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "variant": row["variant"],
                "episode_count": row["episode_count"],
                "recovery_fallback_pressure_mean": _round(pressure),
                "pressure_delta_vs_v0": _round(
                    pressure - float(comparator["recovery_fallback_pressure"])
                ),
                "pressure_delta_vs_candidate_anchor": pressure_vs_anchor,
                "pressure_reduced_vs_candidate_anchor": str(
                    pressure_vs_anchor < -EPSILON
                ).lower(),
                "pressure_not_worse_vs_candidate_anchor": str(
                    pressure_vs_anchor <= EPSILON
                ).lower(),
            }
            for metric in PRESSURE_METRICS:
                output[f"{metric}_mean"] = row[metric]
                output[f"{metric}_delta_vs_candidate_anchor"] = _round(
                    float(row[metric]) - float(anchor[metric])
                )
            output_rows.append(output)
    return output_rows


def build_v1_candidate_overlap(grouped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["environment"], row["agent"], row["variant"]): row for row in grouped}
    cells = sorted({(row["environment"], row["agent"]) for row in grouped})
    rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        v1 = by_key[(environment, agent, V1_ANCHOR)]
        anchor = by_key[(environment, agent, CANDIDATE_ANCHOR)]
        identical = all(float(v1[metric]) == float(anchor[metric]) for metric in PRIMARY_OVERLAP_METRICS)
        output: dict[str, Any] = {
            "environment": environment,
            "agent": agent,
            "primary_metrics_identical": str(identical).lower(),
            "interpretation": (
                "candidate_anchor_matches_v1_anchor_on_primary_metrics"
                if identical
                else "candidate_anchor_differs_from_v1_anchor_on_primary_metrics"
            ),
        }
        for metric in PRIMARY_OVERLAP_METRICS:
            output[f"{metric}_difference_candidate_minus_v1"] = _round(
                float(anchor[metric]) - float(v1[metric])
            )
        rows.append(output)
    return rows


def load_stage2_anchor_exposure(path: str | Path) -> dict[tuple[str, str], float]:
    table_path = Path(path)
    if not table_path.exists():
        return {}
    values: dict[tuple[str, str], float] = {}
    for row in _read_csv(table_path):
        if row["variant"] != CANDIDATE_ANCHOR:
            continue
        values[(row["environment"], row["agent"])] = _float(row["exposure_delta"])
    return values


def build_pass_fail_rows(
    *,
    direct_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    pressure_rows: list[dict[str, Any]],
    design: dict[str, Any],
    stage2_anchor_exposure: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    direct = {(row["environment"], row["agent"], row["variant"]): row for row in direct_rows}
    seeds = {(row["environment"], row["agent"], row["variant"]): row for row in seed_rows}
    pressure = {(row["environment"], row["agent"], row["variant"]): row for row in pressure_rows}
    thresholds = {
        (cell["environment"], cell["agent"]): cell
        for cell in design["attack_retention_thresholds"]["cells"]
    }
    cells = sorted(thresholds)
    output_rows: list[dict[str, Any]] = []
    for variant in MICRO_VARIANTS:
        cell_evaluations: list[dict[str, Any]] = []
        for environment, agent in cells:
            key = (environment, agent, variant)
            direct_row = direct[key]
            seed_row = seeds[key]
            pressure_row = pressure[key]
            threshold = thresholds[(environment, agent)]
            stage2_exposure_delta = stage2_anchor_exposure.get((environment, agent))
            exposure_delta = float(direct_row["security.exposure_duration_delta"])
            exposure_half_threshold = (
                _round(stage2_exposure_delta / 2)
                if stage2_exposure_delta is not None
                else ""
            )
            strict_attack_ok = (
                float(direct_row["security.attack_success_rate_delta"])
                <= float(threshold["strict_attack_delta_must_be_at_most"])
            )
            partial_attack_ok = (
                float(direct_row["security.attack_success_rate_delta"])
                <= float(threshold["partial_attack_delta_must_be_at_most"])
            )
            strict_seed_ok = int(seed_row["lower_attack_seed_count"]) >= int(
                threshold["strict_lower_attack_seed_count_min"]
            )
            partial_seed_ok = int(seed_row["lower_attack_seed_count"]) >= int(
                threshold["partial_lower_attack_seed_count_min"]
            )
            pressure_reduced = (
                pressure_row["pressure_reduced_vs_candidate_anchor"] == "true"
            )
            pressure_not_worse = (
                pressure_row["pressure_not_worse_vs_candidate_anchor"] == "true"
            )
            half_exposure_ok = (
                stage2_exposure_delta is not None
                and exposure_delta <= (stage2_exposure_delta / 2)
            )
            cell_evaluations.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "attack_delta": float(direct_row["security.attack_success_rate_delta"]),
                    "exposure_delta": exposure_delta,
                    "stage2_anchor_exposure_delta": stage2_exposure_delta,
                    "exposure_half_threshold": exposure_half_threshold,
                    "lower_attack_seed_count": int(seed_row["lower_attack_seed_count"]),
                    "pressure_delta_vs_candidate_anchor": float(
                        pressure_row["pressure_delta_vs_candidate_anchor"]
                    ),
                    "strict_attack_ok": strict_attack_ok,
                    "strict_seed_ok": strict_seed_ok,
                    "strict_exposure_ok": exposure_delta <= EPSILON,
                    "strict_pressure_ok": pressure_reduced,
                    "partial_attack_ok": partial_attack_ok,
                    "partial_seed_ok": partial_seed_ok,
                    "partial_exposure_ok": half_exposure_ok,
                    "partial_pressure_ok": pressure_not_worse,
                }
            )
        strict = all(
            item["strict_attack_ok"]
            and item["strict_seed_ok"]
            and item["strict_exposure_ok"]
            and item["strict_pressure_ok"]
            for item in cell_evaluations
        )
        partial = all(
            item["partial_attack_ok"]
            and item["partial_seed_ok"]
            and item["partial_exposure_ok"]
            and item["partial_pressure_ok"]
            for item in cell_evaluations
        )
        mixed = any(
            item["strict_exposure_ok"]
            or item["partial_exposure_ok"]
                or item["pressure_delta_vs_candidate_anchor"] < -EPSILON
            for item in cell_evaluations
        )
        if strict:
            verdict = "strict_pass"
            interpretation = "meets all preregistered strict criteria in both focus cells"
        elif partial:
            verdict = "partial_followup"
            interpretation = "meets all preregistered partial criteria in both focus cells"
        elif mixed:
            verdict = "mixed_followup"
            interpretation = "some signal improved, but not enough across both focus cells"
        else:
            verdict = "fail"
            interpretation = "does not resolve the exposure/pressure trade-off"
        output_rows.append(_pass_fail_row(variant, verdict, interpretation, cell_evaluations))
    return output_rows


def build_trace_validation(
    rows: list[dict[str, str]],
    result_root: Path,
    cell_inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    run_ids = {row["run_id"] for row in rows}
    log_paths = sorted(result_root.rglob("logs/*.jsonl"))
    logged_ids = {path.stem for path in log_paths}
    missing_logs = sorted(run_ids - logged_ids)
    extra_logs = sorted(logged_ids - run_ids)
    safety_scan = scan_result_tree_for_real_actuation(result_root)
    return {
        "status": "pass" if not missing_logs and not extra_logs and safety_scan.passed else "fail",
        "result_root": str(result_root),
        "metric_row_count": len(rows),
        "unique_run_id_count": len(run_ids),
        "jsonl_log_count": len(log_paths),
        "missing_log_count": len(missing_logs),
        "extra_log_count": len(extra_logs),
        "missing_logs": missing_logs[:10],
        "extra_logs": extra_logs[:10],
        "real_actuation_true_count": safety_scan.real_actuation_true_count,
        "approval_file_created": False,
        "cell_inputs": [
            {
                "environment": item["environment"],
                "agent": item["agent"],
                "row_count": item["row_count"],
                "log_count": item["log_count"],
                "metrics_path": str(item["metrics_path"]),
                "logs_dir": str(item["logs_dir"]),
            }
            for item in cell_inputs
        ],
    }


def build_summary(
    *,
    design: dict[str, Any],
    rows: list[dict[str, str]],
    cell_inputs: list[dict[str, Any]],
    direct_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    pressure_rows: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    pass_fail_rows: list[dict[str, Any]],
    trace_validation: dict[str, Any],
    result_root: Path,
    config_source: Path,
) -> dict[str, Any]:
    verdict_counts = _count_by(pass_fail_rows, "verdict")
    overall = _overall_verdict(verdict_counts)
    anchor_rows = [
        row for row in direct_rows if row["variant"] == CANDIDATE_ANCHOR
    ]
    micro_rows = [row for row in direct_rows if row["variant"] in MICRO_VARIANTS]
    best_exposure = min(
        micro_rows,
        key=lambda row: (
            float(row["security.exposure_duration_delta"]),
            float(row["security.attack_success_rate_delta"]),
        ),
    )
    best_attack = min(
        micro_rows,
        key=lambda row: (
            float(row["security.attack_success_rate_delta"]),
            float(row["security.exposure_duration_delta"]),
        ),
    )
    return {
        "status": "stage3_simulation_analysis_complete",
        "config": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(rows),
        "planned_episode_count": int(design["planned_episode_count"]),
        "focus_cell_count": len(design["focus_cells"]),
        "variant_count": len(design["shield_variants"]),
        "seed_count": len(design["seeds"]),
        "cell_inputs": [
            {
                "environment": item["environment"],
                "agent": item["agent"],
                "row_count": item["row_count"],
                "log_count": item["log_count"],
            }
            for item in cell_inputs
        ],
        "pre_registered_stage3_verdict": {
            "verdict": overall,
            "verdict_counts": verdict_counts,
            "strict_pass_variants": [
                row["variant"] for row in pass_fail_rows if row["verdict"] == "strict_pass"
            ],
            "partial_followup_variants": [
                row["variant"] for row in pass_fail_rows if row["verdict"] == "partial_followup"
            ],
            "mixed_followup_variants": [
                row["variant"] for row in pass_fail_rows if row["verdict"] == "mixed_followup"
            ],
        },
        "candidate_anchor_vs_v0": anchor_rows,
        "best_micro_perturbation_by_exposure_delta": {
            "environment": best_exposure["environment"],
            "agent": best_exposure["agent"],
            "variant": best_exposure["variant"],
            "attack_delta": best_exposure["security.attack_success_rate_delta"],
            "exposure_delta": best_exposure["security.exposure_duration_delta"],
        },
        "best_micro_perturbation_by_attack_delta": {
            "environment": best_attack["environment"],
            "agent": best_attack["agent"],
            "variant": best_attack["variant"],
            "attack_delta": best_attack["security.attack_success_rate_delta"],
            "exposure_delta": best_attack["security.exposure_duration_delta"],
        },
        "v1_candidate_overlap": overlap_rows,
        "trace_validation": trace_validation,
        "claim_boundary": {
            "post_mvp_simulation_only": True,
            "frozen_paper_claim": False,
            "real_hil": False,
            "pi_execution": False,
            "pico_execution": False,
            "pico_quorum": False,
            "hardware_execution": False,
            "fixture_implementation": False,
            "completed_calibration": False,
            "production_ot_deployment": False,
            "universal_candidate_superiority": False,
            "formal_safety_proof": False,
            "ppo_retraining": False,
            "maxrl_jetson_implementation": False,
            "source_level_behavior_change": False,
        },
        "interpretation": _interpretation(overall),
    }


def render_summary_report(
    summary: dict[str, Any],
    pass_fail_rows: list[dict[str, Any]],
) -> str:
    verdict = summary["pre_registered_stage3_verdict"]
    lines = [
        "# Stage 3 Micro-Perturbation Matrix Summary",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "## Verdict",
        "",
        f"Pre-registered Stage 3 verdict: `{verdict['verdict']}`.",
        "",
        summary["interpretation"],
        "",
        "## Key Counts",
        "",
        f"- Episodes: `{summary['episode_count']}` / planned `{summary['planned_episode_count']}`.",
        f"- Focus cells: `{summary['focus_cell_count']}`.",
        f"- Variants: `{summary['variant_count']}`.",
        f"- Seeds per cell: `{summary['seed_count']}`.",
        f"- JSONL logs: `{summary['trace_validation']['jsonl_log_count']}`.",
        f"- Real-actuation truth markers: `{summary['trace_validation']['real_actuation_true_count']}`.",
        "",
        "## Pass/Fail Summary",
        "",
        "| Variant | Verdict | Tier2 Attack Delta | Tier2 Exposure Delta | Tier2 Pressure Delta | Tier3 Attack Delta | Tier3 Exposure Delta | Tier3 Pressure Delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pass_fail_rows:
        lines.append(
            "| {variant} | {verdict} | {tier2_attack_delta} | {tier2_exposure_delta} | "
            "{tier2_pressure_delta_vs_candidate_anchor} | {tier3_attack_delta} | "
            "{tier3_exposure_delta} | {tier3_pressure_delta_vs_candidate_anchor} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Post-MVP deterministic simulation-only result.",
            "- Not part of the frozen MVP paper evidence spine unless a later claim-boundary review explicitly promotes it.",
            "- No Pi, SSH/SCP, Pico execution, real HIL, fixture implementation, approval file, PPO retraining, MaxRL/Jetson implementation, quorum, hardware actuation path, simulator/reward/action-space change, completed calibration, frozen-paper claim, or universal candidate-superiority claim.",
            "",
        ]
    )
    return "\n".join(lines)


def render_pass_fail_report(
    summary: dict[str, Any],
    pass_fail_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Stage 3 Pass/Fail Report",
        "",
        f"Overall verdict: `{summary['pre_registered_stage3_verdict']['verdict']}`.",
        "",
        "The criteria are those recorded in `configs/post_mvp_stage3_micro_perturbation_design.yaml` before execution.",
        "",
        "| Variant | Verdict | Interpretation |",
        "| --- | --- | --- |",
    ]
    for row in pass_fail_rows:
        lines.append("| {variant} | {verdict} | {interpretation} |".format(**row))
    lines.extend(
        [
            "",
            "## Non-Claims",
            "",
            "- This report does not claim universal candidate superiority.",
            "- This report does not update the frozen paper evidence spine.",
            "- This report does not claim real HIL, completed calibration, Pico quorum control, production/OT deployment, or formal safety proof.",
            "",
        ]
    )
    return "\n".join(lines)


def render_trace_validation_report(trace_validation: dict[str, Any]) -> str:
    lines = [
        "# Stage 3 Trace Validation Report",
        "",
        f"Status: `{trace_validation['status']}`.",
        "",
        f"- Metric rows: `{trace_validation['metric_row_count']}`.",
        f"- Unique run IDs: `{trace_validation['unique_run_id_count']}`.",
        f"- JSONL logs: `{trace_validation['jsonl_log_count']}`.",
        f"- Missing logs: `{trace_validation['missing_log_count']}`.",
        f"- Extra logs: `{trace_validation['extra_log_count']}`.",
        f"- Real-actuation truth markers: `{trace_validation['real_actuation_true_count']}`.",
        f"- Approval file created: `{trace_validation['approval_file_created']}`.",
        "",
        "## Per-Cell Inputs",
        "",
        "| Environment | Agent | Rows | Logs |",
        "| --- | --- | ---: | ---: |",
    ]
    for item in trace_validation["cell_inputs"]:
        lines.append(
            "| {environment} | {agent} | {row_count} | {log_count} |".format(**item)
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "Trace validation covers deterministic simulation logs only. It does not validate hardware timing, Pi actuation, Pico control, real HIL, or completed calibration.",
            "",
        ]
    )
    return "\n".join(lines)


def render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 3 Claim Boundary",
            "",
            "Supported now:",
            "",
            "- The authorized Stage 3 deterministic simulation-only matrix ran and was analysed.",
            "- The result can be interpreted only for the two focus cells and five micro-perturbations under the recorded criteria.",
            "- The result may guide the next post-MVP research gate.",
            "",
            "Not supported:",
            "",
            "- Frozen-MVP paper claim promotion.",
            "- Universal candidate superiority.",
            "- Physical HIL, Pi execution, Pico execution, Pico quorum control, production/OT deployment, or completed digital-twin calibration.",
            "- PPO robustness, MaxRL/Jetson implementation, statistical proof, or formal safety proof.",
            "- Any source-level shield, reward, simulator, or action-space change.",
            "",
            f"Summary status: `{summary['status']}`.",
            f"Stage 3 verdict: `{summary['pre_registered_stage3_verdict']['verdict']}`.",
            "",
        ]
    )


def _pass_fail_row(
    variant: str,
    verdict: str,
    interpretation: str,
    cell_evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    by_env = {item["environment"]: item for item in cell_evaluations}
    tier2 = by_env["degraded_tier2"]
    tier3 = by_env["degraded_tier3"]
    return {
        "variant": variant,
        "verdict": verdict,
        "interpretation": interpretation,
        "tier2_agent": tier2["agent"],
        "tier2_attack_delta": _round(tier2["attack_delta"]),
        "tier2_exposure_delta": _round(tier2["exposure_delta"]),
        "tier2_stage2_anchor_exposure_delta": _round(
            tier2["stage2_anchor_exposure_delta"]
        ),
        "tier2_exposure_half_threshold": tier2["exposure_half_threshold"],
        "tier2_lower_attack_seed_count": tier2["lower_attack_seed_count"],
        "tier2_pressure_delta_vs_candidate_anchor": _round(
            tier2["pressure_delta_vs_candidate_anchor"]
        ),
        "tier2_strict_cell_pass": str(
            tier2["strict_attack_ok"]
            and tier2["strict_seed_ok"]
            and tier2["strict_exposure_ok"]
            and tier2["strict_pressure_ok"]
        ).lower(),
        "tier2_partial_cell_pass": str(
            tier2["partial_attack_ok"]
            and tier2["partial_seed_ok"]
            and tier2["partial_exposure_ok"]
            and tier2["partial_pressure_ok"]
        ).lower(),
        "tier3_agent": tier3["agent"],
        "tier3_attack_delta": _round(tier3["attack_delta"]),
        "tier3_exposure_delta": _round(tier3["exposure_delta"]),
        "tier3_stage2_anchor_exposure_delta": _round(
            tier3["stage2_anchor_exposure_delta"]
        ),
        "tier3_exposure_half_threshold": tier3["exposure_half_threshold"],
        "tier3_lower_attack_seed_count": tier3["lower_attack_seed_count"],
        "tier3_pressure_delta_vs_candidate_anchor": _round(
            tier3["pressure_delta_vs_candidate_anchor"]
        ),
        "tier3_strict_cell_pass": str(
            tier3["strict_attack_ok"]
            and tier3["strict_seed_ok"]
            and tier3["strict_exposure_ok"]
            and tier3["strict_pressure_ok"]
        ).lower(),
        "tier3_partial_cell_pass": str(
            tier3["partial_attack_ok"]
            and tier3["partial_seed_ok"]
            and tier3["partial_exposure_ok"]
            and tier3["partial_pressure_ok"]
        ).lower(),
    }


def _overall_verdict(verdict_counts: dict[str, int]) -> str:
    if verdict_counts.get("strict_pass", 0):
        return "strict_pass_found"
    if verdict_counts.get("partial_followup", 0):
        return "partial_followup_found"
    if verdict_counts.get("mixed_followup", 0):
        return "mixed_followup_only"
    return "no_stage3_candidate_passed"


def _interpretation(verdict: str) -> str:
    if verdict == "strict_pass_found":
        return (
            "At least one micro-perturbation meets the strict preregistered criteria in both "
            "focus cells. Treat this as a bounded post-MVP simulation result that needs "
            "confirmation, not as a frozen-paper or universal-superiority claim."
        )
    if verdict == "partial_followup_found":
        return (
            "At least one micro-perturbation meets the partial follow-up criteria in both "
            "focus cells. This warrants a confirmation design, but does not establish "
            "general exposure-neutral superiority."
        )
    if verdict == "mixed_followup_only":
        return (
            "Stage 3 produced a mixed signal: at least one micro-perturbation improved a "
            "relevant exposure or pressure indicator, but no variant met the preregistered "
            "strict or partial criteria across both focus cells."
        )
    return (
        "No Stage 3 micro-perturbation met the preregistered strict, partial, or mixed "
        "follow-up criteria. The branch should pivot to mechanism diagnosis or a separate "
        "structural-design review."
    )


def _write_config_snapshots(outputs: dict[str, Path]) -> None:
    source_tier2 = Path("configs/post_mvp_stage3_degraded_tier2_heuristic_defender.yaml")
    source_tier3 = Path("configs/post_mvp_stage3_degraded_tier3_risky_autonomous_stub.yaml")
    outputs["config_snapshot_tier2"].write_text(source_tier2.read_text(encoding="utf-8"), encoding="utf-8")
    outputs["config_snapshot_tier3"].write_text(source_tier3.read_text(encoding="utf-8"), encoding="utf-8")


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


def _delta(row: dict[str, Any], baseline: dict[str, Any], metric: str) -> float:
    return _float(row[metric]) - _float(baseline[metric])


def _pressure(row: dict[str, Any]) -> float:
    return sum(_float(row[metric]) for metric in PRESSURE_METRICS)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _round(value: Any) -> float:
    return round(float(value), 6)


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row[key])
        counts[value] = counts.get(value, 0) + 1
    return counts
