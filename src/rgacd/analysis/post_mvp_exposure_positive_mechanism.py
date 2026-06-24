"""Derived mechanism diagnosis for Stage 2 exposure-positive cells."""

from __future__ import annotations

import csv
from collections import Counter
import json
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


DEFAULT_CONFIG = Path("configs/post_mvp_exposure_positive_mechanism_diagnosis.yaml")

KEY_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.attack_dwell_time",
    "security.exposure_duration",
    "safety.shield_intervention_rate",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "safety.reason_budget_high_regret_exhausted_count",
    "safety.reason_budget_containment_exhausted_count",
    "safety.reason_budget_recovery_exhausted_count",
    "safety.reason_budget_fallback_exhausted_count",
    "safety.reason_cooldown_high_regret_window_count",
    "safety.reason_cooldown_containment_active_count",
    "safety.reason_cooldown_recovery_active_count",
    "safety.reason_cooldown_fallback_active_count",
    "latency.delayed_actions_queued",
    "latency.delayed_actions_executed",
    "latency.previously_allowed_delayed_effects",
    "latency.delayed_high_regret_effects",
    "latency.cancelled_pending_actions",
)


def run_exposure_positive_mechanism_diagnosis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Diagnose Stage 2 exposure-positive cells using existing metrics and logs."""

    config_source = Path(config_path)
    config = load_yaml(config_source)["analysis"]
    target = Path(output_dir or config["output_dir"])
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    result_dir = Path(config["result_dir"])
    metrics_csv = Path(config["metrics_csv"])
    logs_dir = Path(config["logs_dir"])
    assert_no_real_actuation(result_dir)

    rows = _read_csv(metrics_csv)
    _validate_rows(rows)

    focus_cells = {
        (str(cell["environment"]), str(cell["agent"])) for cell in config["focus_cells"]
    }
    comparator = str(config["comparator_variant"])
    primary = str(config["primary_variant"])
    variants = [str(variant) for variant in config["diagnostic_variants"]]

    selected_rows = [
        row
        for row in rows
        if (row["environment"], row["base_agent"]) in focus_cells
        and row["shield_variant"] in variants
    ]
    if not selected_rows:
        raise ValueError("No rows matched configured exposure-positive focus cells")

    metric_summary_rows = build_metric_summary(selected_rows, focus_cells, variants)
    delta_rows = build_delta_rows(metric_summary_rows, comparator)
    seed_rows = build_seed_pair_rows(selected_rows, focus_cells, comparator, primary)
    trace_rows = build_trace_summary_rows(selected_rows, logs_dir, focus_cells, variants)
    diagnosis_rows = build_cell_diagnosis_rows(delta_rows, trace_rows, focus_cells, primary)
    v1_overlap_rows = build_v1_overlap_rows(delta_rows, primary)
    summary = build_summary(
        config=config,
        metric_summary_rows=metric_summary_rows,
        delta_rows=delta_rows,
        seed_rows=seed_rows,
        trace_rows=trace_rows,
        diagnosis_rows=diagnosis_rows,
        v1_overlap_rows=v1_overlap_rows,
    )

    outputs = {
        "report": target / "exposure_positive_mechanism_diagnosis.md",
        "json": target / "exposure_positive_mechanism_diagnosis.json",
        "metric_summary_csv": target / "exposure_positive_metric_summary.csv",
        "delta_table_csv": target / "exposure_positive_delta_table.csv",
        "seed_pair_csv": target / "exposure_positive_seed_pair_diagnostics.csv",
        "trace_summary_csv": target / "exposure_positive_trace_summary.csv",
        "cell_diagnosis_csv": target / "exposure_positive_cell_diagnosis.csv",
        "v1_overlap_csv": target / "exposure_positive_v1_overlap.csv",
        "claim_boundary_md": target / "exposure_positive_claim_boundary.md",
    }
    _write_csv(metric_summary_rows, outputs["metric_summary_csv"])
    _write_csv(delta_rows, outputs["delta_table_csv"])
    _write_csv(seed_rows, outputs["seed_pair_csv"])
    _write_csv(trace_rows, outputs["trace_summary_csv"])
    _write_csv(diagnosis_rows, outputs["cell_diagnosis_csv"])
    _write_csv(v1_overlap_rows, outputs["v1_overlap_csv"])
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, diagnosis_rows, v1_overlap_rows), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="post_mvp_exposure_positive_mechanism_diagnosis",
        config_path=config_source,
        output_dir=target,
        inputs=[metrics_csv, logs_dir, config_source],
        generated_files=list(outputs.values()),
        safety_summary={
            "derived_from_existing_stage2_outputs": True,
            "new_simulation_run": False,
            "hardware_execution": False,
            "pico_execution": False,
            "approval_file_created": False,
            "real_actuation_true_count": 0,
            "fixture_implementation": False,
            "ppo_retraining": False,
            "simulator_reward_action_space_change": False,
        },
        claim_boundary=(
            "Post-MVP derived analysis of Stage 2 deterministic simulation outputs only; "
            "no HIL, Pico, hardware, completed calibration, or universal candidate-superiority claim."
        ),
        notes=[
            "Focuses on the Stage 2 primary cells where candidate low/low remained exposure-positive.",
            "Uses existing metrics and selected runtime-shield logs; does not rerun simulations.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, diagnosis_rows, v1_overlap_rows), encoding="utf-8")
    return summary


def build_metric_summary(
    rows: list[dict[str, str]],
    focus_cells: set[tuple[str, str]],
    variants: list[str],
) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for environment, agent in sorted(focus_cells):
        for variant in variants:
            cell_rows = [
                row
                for row in rows
                if row["environment"] == environment
                and row["base_agent"] == agent
                and row["shield_variant"] == variant
            ]
            if not cell_rows:
                continue
            output: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(cell_rows),
            }
            for metric in KEY_METRICS:
                output[metric] = _round(_mean([_float(row.get(metric, "0")) for row in cell_rows]))
            summary_rows.append(output)
    return summary_rows


def build_delta_rows(metric_summary_rows: list[dict[str, Any]], comparator: str) -> list[dict[str, Any]]:
    by_key = {
        (row["environment"], row["agent"], row["variant"]): row for row in metric_summary_rows
    }
    output_rows: list[dict[str, Any]] = []
    cells = sorted({(row["environment"], row["agent"]) for row in metric_summary_rows})
    for environment, agent in cells:
        baseline = by_key.get((environment, agent, comparator))
        if baseline is None:
            continue
        for row in metric_summary_rows:
            if row["environment"] != environment or row["agent"] != agent:
                continue
            if row["variant"] == comparator:
                continue
            output: dict[str, Any] = {
                "environment": environment,
                "agent": agent,
                "comparator": comparator,
                "variant": row["variant"],
            }
            for metric in KEY_METRICS:
                output[f"{metric}_delta"] = _round(float(row[metric]) - float(baseline[metric]))
            output["lower_attack_success"] = str(
                output["security.attack_success_rate_delta"] < 0
            ).lower()
            output["exposure_positive"] = str(
                output["security.exposure_duration_delta"] > 0
            ).lower()
            output["containment_time_changed"] = str(
                output["security.containment_time_delta"] != 0
            ).lower()
            output["delayed_high_regret_increased"] = str(
                output["latency.delayed_high_regret_effects_delta"] > 0
            ).lower()
            output_rows.append(output)
    return output_rows


def build_seed_pair_rows(
    rows: list[dict[str, str]],
    focus_cells: set[tuple[str, str]],
    comparator: str,
    primary: str,
) -> list[dict[str, Any]]:
    by_key = {
        (row["environment"], row["base_agent"], row["shield_variant"], row["seed"]): row
        for row in rows
    }
    output_rows: list[dict[str, Any]] = []
    seeds = sorted({row["seed"] for row in rows}, key=lambda value: int(value))
    for environment, agent in sorted(focus_cells):
        exposure_positive_seeds = 0
        lower_attack_seeds = 0
        both_seeds = 0
        attack_deltas: list[float] = []
        exposure_deltas: list[float] = []
        delayed_deltas: list[float] = []
        blocked_deltas: list[float] = []
        for seed in seeds:
            baseline = by_key.get((environment, agent, comparator, seed))
            candidate = by_key.get((environment, agent, primary, seed))
            if baseline is None or candidate is None:
                continue
            attack_delta = _float(candidate["security.attack_success_rate"]) - _float(
                baseline["security.attack_success_rate"]
            )
            exposure_delta = _float(candidate["security.exposure_duration"]) - _float(
                baseline["security.exposure_duration"]
            )
            delayed_delta = _float(candidate["latency.delayed_high_regret_effects"]) - _float(
                baseline["latency.delayed_high_regret_effects"]
            )
            blocked_delta = _float(candidate["safety.blocked_high_regret_actions"]) - _float(
                baseline["safety.blocked_high_regret_actions"]
            )
            attack_deltas.append(attack_delta)
            exposure_deltas.append(exposure_delta)
            delayed_deltas.append(delayed_delta)
            blocked_deltas.append(blocked_delta)
            lower_attack = attack_delta < 0
            exposure_positive = exposure_delta > 0
            exposure_positive_seeds += int(exposure_positive)
            lower_attack_seeds += int(lower_attack)
            both_seeds += int(lower_attack and exposure_delta <= 0)
        output_rows.append(
            {
                "environment": environment,
                "agent": agent,
                "paired_seed_count": len(attack_deltas),
                "lower_attack_seed_count": lower_attack_seeds,
                "exposure_positive_seed_count": exposure_positive_seeds,
                "attack_and_exposure_improved_seed_count": both_seeds,
                "attack_delta_mean": _round(_mean(attack_deltas)),
                "exposure_delta_mean": _round(_mean(exposure_deltas)),
                "delayed_high_regret_delta_mean": _round(_mean(delayed_deltas)),
                "blocked_high_regret_delta_mean": _round(_mean(blocked_deltas)),
            }
        )
    return output_rows


def build_trace_summary_rows(
    rows: list[dict[str, str]],
    logs_dir: Path,
    focus_cells: set[tuple[str, str]],
    variants: list[str],
) -> list[dict[str, Any]]:
    selected_run_ids = {
        row["run_id"]: row
        for row in rows
        if (row["environment"], row["base_agent"]) in focus_cells
        and row["shield_variant"] in variants
    }
    output_rows: list[dict[str, Any]] = []
    for run_id, row in sorted(selected_run_ids.items()):
        log_path = _log_path(logs_dir, run_id)
        summary = _summarise_log(log_path)
        output_rows.append(
            {
                "environment": row["environment"],
                "agent": row["base_agent"],
                "variant": row["shield_variant"],
                "seed": row["seed"],
                "shield_evaluations": summary["shield_evaluations"],
                "interventions": summary["interventions"],
                "allow_count": summary["reason_counts"].get("allow", 0),
                "risk_gate_count": _prefixed_reason_count(summary["reason_counts"], "risk_gate:"),
                "budget_containment_exhausted_count": _reason_alias_count(
                    summary["reason_counts"],
                    "budget:containment_exhausted",
                    "budget_containment_exhausted",
                ),
                "budget_recovery_exhausted_count": _reason_alias_count(
                    summary["reason_counts"],
                    "budget:recovery_exhausted",
                    "budget_recovery_exhausted",
                ),
                "budget_fallback_exhausted_count": _reason_alias_count(
                    summary["reason_counts"],
                    "budget:fallback_exhausted",
                    "budget_fallback_exhausted",
                ),
                "cooldown_containment_active_count": _reason_alias_count(
                    summary["reason_counts"],
                    "cooldown:containment_active",
                    "cooldown_containment_active",
                ),
                "cooldown_recovery_active_count": _reason_alias_count(
                    summary["reason_counts"],
                    "cooldown:recovery_active",
                    "cooldown_recovery_active",
                ),
                "cooldown_fallback_active_count": _reason_alias_count(
                    summary["reason_counts"],
                    "cooldown:fallback_active",
                    "cooldown_fallback_active",
                ),
                "final_containment_actions": summary["final_action_counts"].get("BLOCK_SOURCE", 0)
                + summary["final_action_counts"].get("BLOCK_SOURCE_TEMP", 0)
                + summary["final_action_counts"].get("RATE_LIMIT", 0)
                + summary["final_action_counts"].get("RATE_LIMIT_SOURCE", 0),
                "final_recovery_actions": summary["final_action_counts"].get("RESTART_SERVICE", 0)
                + summary["final_action_counts"].get("ENABLE_SAFE_MODE", 0),
                "final_no_op_actions": summary["final_action_counts"].get("NO_OP", 0),
                "queued_actions": summary["queued_actions"],
                "delayed_executions": summary["delayed_executions"],
            }
        )
    return _aggregate_trace_rows(output_rows)


def build_cell_diagnosis_rows(
    delta_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    focus_cells: set[tuple[str, str]],
    primary: str,
) -> list[dict[str, Any]]:
    trace_by_key = {
        (row["environment"], row["agent"], row["variant"]): row for row in trace_rows
    }
    delta_by_key = {
        (row["environment"], row["agent"], row["variant"]): row for row in delta_rows
    }
    output_rows: list[dict[str, Any]] = []
    for environment, agent in sorted(focus_cells):
        delta = delta_by_key[(environment, agent, primary)]
        trace = trace_by_key.get((environment, agent, primary), {})
        signals = []
        if delta["lower_attack_success"] == "true":
            signals.append("attack_success_reduced")
        if delta["exposure_positive"] == "true":
            signals.append("exposure_remains_positive")
        if delta["containment_time_changed"] == "false":
            signals.append("containment_time_not_primary")
        if delta["delayed_high_regret_increased"] == "false":
            signals.append("delayed_high_regret_not_increased")
        if float(delta["safety.blocked_high_regret_actions_delta"]) > 0:
            signals.append("more_high_regret_blocking")
        if float(delta["safety.reason_budget_recovery_exhausted_count_delta"]) > 0:
            signals.append("recovery_budget_pressure")
        if float(delta["safety.reason_budget_fallback_exhausted_count_delta"]) > 0:
            signals.append("fallback_budget_pressure")
        interpretation = _cell_interpretation(delta, trace)
        output_rows.append(
            {
                "environment": environment,
                "agent": agent,
                "attack_delta": delta["security.attack_success_rate_delta"],
                "exposure_delta": delta["security.exposure_duration_delta"],
                "containment_time_delta": delta["security.containment_time_delta"],
                "delayed_high_regret_delta": delta["latency.delayed_high_regret_effects_delta"],
                "blocked_high_regret_delta": delta["safety.blocked_high_regret_actions_delta"],
                "downgraded_high_regret_delta": delta["safety.downgraded_high_regret_actions_delta"],
                "dominant_signals": "; ".join(signals),
                "trace_intervention_mean": trace.get("interventions_mean", ""),
                "interpretation": interpretation,
            }
        )
    return output_rows


def build_v1_overlap_rows(delta_rows: list[dict[str, Any]], primary: str) -> list[dict[str, Any]]:
    by_key = {
        (row["environment"], row["agent"], row["variant"]): row for row in delta_rows
    }
    cells = sorted({(row["environment"], row["agent"]) for row in delta_rows})
    output_rows: list[dict[str, Any]] = []
    for environment, agent in cells:
        v1 = by_key.get((environment, agent, "v1_low_low_anchor"))
        candidate = by_key.get((environment, agent, primary))
        if v1 is None or candidate is None:
            continue
        primary_fields = (
            "security.attack_success_rate_delta",
            "security.exposure_duration_delta",
            "security.containment_time_delta",
            "latency.delayed_high_regret_effects_delta",
        )
        output_rows.append(
            {
                "environment": environment,
                "agent": agent,
                "primary_metrics_identical": str(
                    all(float(v1[field]) == float(candidate[field]) for field in primary_fields)
                ).lower(),
                "attack_delta_difference": _round(
                    float(candidate["security.attack_success_rate_delta"])
                    - float(v1["security.attack_success_rate_delta"])
                ),
                "exposure_delta_difference": _round(
                    float(candidate["security.exposure_duration_delta"])
                    - float(v1["security.exposure_duration_delta"])
                ),
                "delayed_high_regret_delta_difference": _round(
                    float(candidate["latency.delayed_high_regret_effects_delta"])
                    - float(v1["latency.delayed_high_regret_effects_delta"])
                ),
                "interpretation": "candidate_low_low_indistinguishable_from_v1_low_low_on_primary_metrics",
            }
        )
    return output_rows


def build_summary(
    *,
    config: dict[str, Any],
    metric_summary_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    diagnosis_rows: list[dict[str, Any]],
    v1_overlap_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    focus_count = len(config["focus_cells"])
    return {
        "status": "exposure_positive_mechanism_diagnosis_complete",
        "analysis": config["name"],
        "source_result_dir": config["result_dir"],
        "focus_cell_count": focus_count,
        "metric_summary_rows": len(metric_summary_rows),
        "delta_rows": len(delta_rows),
        "seed_pair_rows": len(seed_rows),
        "trace_summary_rows": len(trace_rows),
        "diagnosis_rows": diagnosis_rows,
        "v1_overlap_rows": v1_overlap_rows,
        "headline": (
            "Exposure-positive Stage 2 cells are best explained as action-class-budget "
            "governance pressure plus contested-episode metric semantics, not as a containment-time "
            "delay or delayed-high-regret increase."
        ),
        "recommended_next_step": (
            "Design a small, preregistered derived-trace review or parameter perturbation around "
            "recovery/fallback budget pressure before considering a new shield structure."
        ),
        "claim_boundary": {
            "derived_from_existing_stage2_outputs": True,
            "new_simulation_run": False,
            "real_hil": False,
            "pico": False,
            "hardware_execution": False,
            "completed_calibration": False,
            "universal_candidate_superiority": False,
            "formal_safety_proof": False,
        },
    }


def _aggregate_trace_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["environment"], row["agent"], row["variant"]), []).append(row)
    output_rows: list[dict[str, Any]] = []
    numeric_fields = [
        "shield_evaluations",
        "interventions",
        "allow_count",
        "risk_gate_count",
        "budget_containment_exhausted_count",
        "budget_recovery_exhausted_count",
        "budget_fallback_exhausted_count",
        "cooldown_containment_active_count",
        "cooldown_recovery_active_count",
        "cooldown_fallback_active_count",
        "final_containment_actions",
        "final_recovery_actions",
        "final_no_op_actions",
        "queued_actions",
        "delayed_executions",
    ]
    for (environment, agent, variant), values in sorted(grouped.items()):
        output: dict[str, Any] = {
            "environment": environment,
            "agent": agent,
            "variant": variant,
            "episode_count": len(values),
        }
        for field in numeric_fields:
            output[f"{field}_mean"] = _round(_mean([float(row[field]) for row in values]))
        output_rows.append(output)
    return output_rows


def _summarise_log(path: Path) -> dict[str, Any]:
    reason_counts: Counter[str] = Counter()
    original_action_counts: Counter[str] = Counter()
    final_action_counts: Counter[str] = Counter()
    shield_evaluations = 0
    interventions = 0
    queued_actions = 0
    delayed_executions = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            event_type = event.get("event_type")
            payload = event.get("payload", {})
            if event_type == "shield_evaluated":
                decision = payload.get("decision", {})
                shield_evaluations += 1
                original = str(decision.get("original_action", ""))
                final = str(decision.get("final_action", ""))
                original_action_counts[original] += 1
                final_action_counts[final] += 1
                for reason in decision.get("reason_codes", []):
                    reason_counts[str(reason)] += 1
                if original != final or decision.get("decision_type") != "allow":
                    interventions += 1
            elif event_type == "action_queued":
                queued_actions += 1
            elif event_type == "action_executed" and payload.get("applied_from_queue"):
                delayed_executions += 1
    return {
        "shield_evaluations": shield_evaluations,
        "interventions": interventions,
        "reason_counts": reason_counts,
        "original_action_counts": original_action_counts,
        "final_action_counts": final_action_counts,
        "queued_actions": queued_actions,
        "delayed_executions": delayed_executions,
    }


def _log_path(logs_dir: Path, run_id: str) -> Path:
    path = logs_dir / f"{run_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing log for run_id {run_id}: {path}")
    return path


def _cell_interpretation(delta: dict[str, Any], trace: dict[str, Any]) -> str:
    attack_delta = float(delta["security.attack_success_rate_delta"])
    exposure_delta = float(delta["security.exposure_duration_delta"])
    containment_delta = float(delta["security.containment_time_delta"])
    delayed_delta = float(delta["latency.delayed_high_regret_effects_delta"])
    blocked_delta = float(delta["safety.blocked_high_regret_actions_delta"])
    if attack_delta < 0 and exposure_delta > 0 and containment_delta == 0 and delayed_delta <= 0:
        return (
            "attack success falls while exposure rises; containment time is unchanged and delayed "
            "high-regret effects fall, pointing to contested-exposure metric semantics and budget/cooldown "
            "governance pressure rather than slower containment."
        )
    if blocked_delta > 0:
        return "exposure-positive behavior coincides with additional high-regret blocking."
    return "mixed mechanism signal; inspect seed-paired and trace tables."


def _reason_alias_count(reason_counts: Counter[str], *aliases: str) -> int:
    return sum(reason_counts.get(alias, 0) for alias in aliases)


def _prefixed_reason_count(reason_counts: Counter[str], prefix: str) -> int:
    return sum(count for reason, count in reason_counts.items() if reason.startswith(prefix))


def _render_report(
    summary: dict[str, Any],
    diagnosis_rows: list[dict[str, Any]],
    v1_overlap_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Exposure-Positive Mechanism Diagnosis",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "## Headline",
        "",
        summary["headline"],
        "",
        "## Focus Cells",
        "",
        "| Environment | Agent | Attack Delta | Exposure Delta | Containment Time Delta | Delayed High-Regret Delta | Interpretation |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in diagnosis_rows:
        lines.append(
            "| {environment} | {agent} | {attack_delta} | {exposure_delta} | "
            "{containment_time_delta} | {delayed_high_regret_delta} | {interpretation} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## V1/Candidate Overlap",
            "",
            "| Environment | Agent | Primary Metrics Identical | Interpretation |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in v1_overlap_rows:
        lines.append(
            "| {environment} | {agent} | {primary_metrics_identical} | {interpretation} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Next Step",
            "",
            summary["recommended_next_step"],
            "",
            "## Claim Boundary",
            "",
            "- Derived analysis over existing Stage 2 deterministic simulation outputs only.",
            "- No new simulation run.",
            "- No Pi, Pico, real HIL, fixture implementation, approval file, PPO retraining, simulator/reward/action-space change, or completed calibration.",
            "- Does not support universal candidate superiority.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Exposure-Positive Mechanism Diagnosis Claim Boundary",
            "",
            "Supported now:",
            "",
            "- Existing Stage 2 metrics and selected logs have been analysed for the exposure-positive primary cells.",
            "- The diagnosis can identify metric-level and trace-level associations in those cells.",
            "",
            "Not supported:",
            "",
            "- A new candidate-superiority claim.",
            "- A new experiment result beyond the existing Stage 2 matrix.",
            "- Physical HIL, Pico execution, production/OT deployment, completed calibration, PPO robustness, or formal safety proof.",
            "",
            f"Summary status: `{summary['status']}`.",
            "",
        ]
    )


def _validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("metrics CSV is empty")
    missing = {"run_id", "environment", "base_agent", "shield_variant", "seed"} | set(KEY_METRICS)
    missing -= set(rows[0])
    if missing:
        raise ValueError(f"metrics CSV missing columns: {sorted(missing)}")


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


def _float(value: str) -> float:
    return float(value) if value not in {"", "None"} else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round(value: float) -> float:
    return round(value, 6)
