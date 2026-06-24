"""Seed-level recovery/fallback pressure review for Stage 2 exposure-positive cells."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


DEFAULT_CONFIG = Path("configs/post_mvp_recovery_fallback_pressure_trace_review.yaml")


def run_recovery_fallback_pressure_review(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Review recovery/fallback budget pressure by seed using existing Stage 2 outputs."""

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
    contrast_variants = [str(variant) for variant in config["contrast_variants"]]
    selected_variants = [comparator, *contrast_variants]

    selected_rows = [
        row
        for row in rows
        if (row["environment"], row["base_agent"]) in focus_cells
        and row["shield_variant"] in selected_variants
    ]
    if not selected_rows:
        raise ValueError("No rows matched recovery/fallback pressure review focus cells")

    run_trace_rows = build_run_trace_rows(selected_rows, logs_dir)
    seed_pressure_rows = build_seed_pressure_rows(
        run_trace_rows,
        focus_cells=focus_cells,
        comparator=comparator,
        primary=primary,
    )
    cell_summary_rows = build_cell_summary_rows(seed_pressure_rows)
    variant_contrast_rows = build_variant_contrast_rows(
        run_trace_rows,
        focus_cells=focus_cells,
        comparator=comparator,
        contrast_variants=contrast_variants,
    )
    summary = build_summary(
        config=config,
        run_trace_rows=run_trace_rows,
        seed_pressure_rows=seed_pressure_rows,
        cell_summary_rows=cell_summary_rows,
        variant_contrast_rows=variant_contrast_rows,
    )

    outputs = {
        "report": target / "recovery_fallback_pressure_trace_review.md",
        "json": target / "recovery_fallback_pressure_trace_review.json",
        "run_trace_csv": target / "recovery_fallback_run_trace_table.csv",
        "seed_pressure_csv": target / "recovery_fallback_seed_pressure_table.csv",
        "cell_summary_csv": target / "recovery_fallback_cell_summary.csv",
        "variant_contrast_csv": target / "recovery_fallback_variant_contrast.csv",
        "claim_boundary_md": target / "recovery_fallback_claim_boundary.md",
    }
    _write_csv(run_trace_rows, outputs["run_trace_csv"])
    _write_csv(seed_pressure_rows, outputs["seed_pressure_csv"])
    _write_csv(cell_summary_rows, outputs["cell_summary_csv"])
    _write_csv(variant_contrast_rows, outputs["variant_contrast_csv"])
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, cell_summary_rows, variant_contrast_rows), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="post_mvp_recovery_fallback_pressure_trace_review",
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
            "Post-MVP derived trace review of existing Stage 2 deterministic simulation outputs only; "
            "no HIL, Pico, hardware, completed calibration, or universal candidate-superiority claim."
        ),
        notes=[
            "Focuses on recovery/fallback pressure in exposure-positive Stage 2 cells.",
            "Uses existing metrics and runtime-shield logs; does not rerun simulations.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, cell_summary_rows, variant_contrast_rows), encoding="utf-8")
    return summary


def build_run_trace_rows(rows: list[dict[str, str]], logs_dir: Path) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        trace = _summarise_log(_log_path(logs_dir, row["run_id"]))
        output_rows.append(
            {
                "environment": row["environment"],
                "agent": row["base_agent"],
                "variant": row["shield_variant"],
                "seed": int(row["seed"]),
                "attack_success": _float(row["security.attack_success_rate"]),
                "exposure_duration": _float(row["security.exposure_duration"]),
                "containment_time": _float(row["security.containment_time"]),
                "delayed_high_regret_effects": _float(row["latency.delayed_high_regret_effects"]),
                "blocked_high_regret_actions": _float(row["safety.blocked_high_regret_actions"]),
                "downgraded_high_regret_actions": _float(row["safety.downgraded_high_regret_actions"]),
                "shield_evaluations": trace["shield_evaluations"],
                "interventions": trace["interventions"],
                "allow_count": trace["reason_counts"].get("allow", 0),
                "risk_gate_count": _prefixed_reason_count(trace["reason_counts"], "risk_gate:"),
                "budget_containment_exhausted_count": trace["reason_counts"].get(
                    "budget:containment_exhausted", 0
                ),
                "budget_recovery_exhausted_count": trace["reason_counts"].get(
                    "budget:recovery_exhausted", 0
                ),
                "budget_fallback_exhausted_count": trace["reason_counts"].get(
                    "budget:fallback_exhausted", 0
                ),
                "cooldown_recovery_active_count": trace["reason_counts"].get(
                    "cooldown:recovery_active", 0
                ),
                "cooldown_fallback_active_count": trace["reason_counts"].get(
                    "cooldown:fallback_active", 0
                ),
                "final_containment_actions": trace["final_action_counts"].get("BLOCK_SOURCE", 0)
                + trace["final_action_counts"].get("BLOCK_SOURCE_TEMP", 0)
                + trace["final_action_counts"].get("RATE_LIMIT", 0)
                + trace["final_action_counts"].get("RATE_LIMIT_SOURCE", 0),
                "final_recovery_actions": trace["final_action_counts"].get("RESTART_SERVICE", 0)
                + trace["final_action_counts"].get("ENABLE_SAFE_MODE", 0),
                "final_no_op_actions": trace["final_action_counts"].get("NO_OP", 0),
            }
        )
    return output_rows


def build_seed_pressure_rows(
    run_trace_rows: list[dict[str, Any]],
    *,
    focus_cells: set[tuple[str, str]],
    comparator: str,
    primary: str,
) -> list[dict[str, Any]]:
    by_key = {
        (row["environment"], row["agent"], row["variant"], row["seed"]): row
        for row in run_trace_rows
    }
    seeds = sorted({row["seed"] for row in run_trace_rows})
    output_rows: list[dict[str, Any]] = []
    for environment, agent in sorted(focus_cells):
        for seed in seeds:
            baseline = by_key.get((environment, agent, comparator, seed))
            candidate = by_key.get((environment, agent, primary, seed))
            if baseline is None or candidate is None:
                continue
            row = {
                "environment": environment,
                "agent": agent,
                "seed": seed,
                "attack_delta": _delta(candidate, baseline, "attack_success"),
                "exposure_delta": _delta(candidate, baseline, "exposure_duration"),
                "containment_time_delta": _delta(candidate, baseline, "containment_time"),
                "delayed_high_regret_delta": _delta(candidate, baseline, "delayed_high_regret_effects"),
                "blocked_high_regret_delta": _delta(candidate, baseline, "blocked_high_regret_actions"),
                "risk_gate_delta": _delta(candidate, baseline, "risk_gate_count"),
                "budget_recovery_delta": _delta(candidate, baseline, "budget_recovery_exhausted_count"),
                "budget_fallback_delta": _delta(candidate, baseline, "budget_fallback_exhausted_count"),
                "cooldown_recovery_delta": _delta(candidate, baseline, "cooldown_recovery_active_count"),
                "cooldown_fallback_delta": _delta(candidate, baseline, "cooldown_fallback_active_count"),
                "final_recovery_delta": _delta(candidate, baseline, "final_recovery_actions"),
                "final_no_op_delta": _delta(candidate, baseline, "final_no_op_actions"),
                "final_containment_delta": _delta(candidate, baseline, "final_containment_actions"),
            }
            pressure_delta = (
                row["budget_recovery_delta"]
                + row["budget_fallback_delta"]
                + row["cooldown_recovery_delta"]
                + row["cooldown_fallback_delta"]
                + row["final_recovery_delta"]
            )
            substitution_delta = row["final_recovery_delta"] + row["final_no_op_delta"]
            exposure_positive = row["exposure_delta"] > 0
            lower_attack = row["attack_delta"] < 0
            pressure_aligned = exposure_positive and (pressure_delta > 0 or substitution_delta > 0)
            row.update(
                {
                    "recovery_fallback_pressure_delta": _round(pressure_delta),
                    "recovery_noop_substitution_delta": _round(substitution_delta),
                    "lower_attack_success": str(lower_attack).lower(),
                    "exposure_positive": str(exposure_positive).lower(),
                    "pressure_aligned": str(pressure_aligned).lower(),
                    "seed_class": _seed_class(lower_attack, exposure_positive, pressure_aligned),
                }
            )
            output_rows.append(row)
    return output_rows


def build_cell_summary_rows(seed_pressure_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in seed_pressure_rows:
        grouped.setdefault((row["environment"], row["agent"]), []).append(row)
    output_rows: list[dict[str, Any]] = []
    for (environment, agent), rows in sorted(grouped.items()):
        output_rows.append(
            {
                "environment": environment,
                "agent": agent,
                "paired_seed_count": len(rows),
                "lower_attack_seed_count": _count_true(rows, "lower_attack_success"),
                "exposure_positive_seed_count": _count_true(rows, "exposure_positive"),
                "pressure_aligned_seed_count": _count_true(rows, "pressure_aligned"),
                "lower_attack_exposure_positive_pressure_aligned_seed_count": sum(
                    row["lower_attack_success"] == "true"
                    and row["exposure_positive"] == "true"
                    and row["pressure_aligned"] == "true"
                    for row in rows
                ),
                "mean_attack_delta": _round(_mean([row["attack_delta"] for row in rows])),
                "mean_exposure_delta": _round(_mean([row["exposure_delta"] for row in rows])),
                "mean_recovery_fallback_pressure_delta": _round(
                    _mean([row["recovery_fallback_pressure_delta"] for row in rows])
                ),
                "mean_recovery_noop_substitution_delta": _round(
                    _mean([row["recovery_noop_substitution_delta"] for row in rows])
                ),
                "interpretation": _cell_interpretation(rows),
            }
        )
    return output_rows


def build_variant_contrast_rows(
    run_trace_rows: list[dict[str, Any]],
    *,
    focus_cells: set[tuple[str, str]],
    comparator: str,
    contrast_variants: list[str],
) -> list[dict[str, Any]]:
    by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in run_trace_rows:
        by_group.setdefault((row["environment"], row["agent"], row["variant"]), []).append(row)
    output_rows: list[dict[str, Any]] = []
    for environment, agent in sorted(focus_cells):
        baseline_rows = by_group.get((environment, agent, comparator), [])
        if not baseline_rows:
            continue
        baseline = _mean_trace(baseline_rows)
        for variant in contrast_variants:
            variant_rows = by_group.get((environment, agent, variant), [])
            if not variant_rows:
                continue
            values = _mean_trace(variant_rows)
            output_rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "attack_delta": _round(values["attack_success"] - baseline["attack_success"]),
                    "exposure_delta": _round(values["exposure_duration"] - baseline["exposure_duration"]),
                    "risk_gate_delta": _round(values["risk_gate_count"] - baseline["risk_gate_count"]),
                    "budget_recovery_delta": _round(
                        values["budget_recovery_exhausted_count"]
                        - baseline["budget_recovery_exhausted_count"]
                    ),
                    "budget_fallback_delta": _round(
                        values["budget_fallback_exhausted_count"]
                        - baseline["budget_fallback_exhausted_count"]
                    ),
                    "cooldown_recovery_delta": _round(
                        values["cooldown_recovery_active_count"]
                        - baseline["cooldown_recovery_active_count"]
                    ),
                    "cooldown_fallback_delta": _round(
                        values["cooldown_fallback_active_count"]
                        - baseline["cooldown_fallback_active_count"]
                    ),
                    "final_recovery_delta": _round(
                        values["final_recovery_actions"] - baseline["final_recovery_actions"]
                    ),
                    "final_no_op_delta": _round(
                        values["final_no_op_actions"] - baseline["final_no_op_actions"]
                    ),
                    "final_containment_delta": _round(
                        values["final_containment_actions"] - baseline["final_containment_actions"]
                    ),
                }
            )
    return output_rows


def build_summary(
    *,
    config: dict[str, Any],
    run_trace_rows: list[dict[str, Any]],
    seed_pressure_rows: list[dict[str, Any]],
    cell_summary_rows: list[dict[str, Any]],
    variant_contrast_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    exposure_positive = sum(row["exposure_positive"] == "true" for row in seed_pressure_rows)
    aligned = sum(row["pressure_aligned"] == "true" for row in seed_pressure_rows)
    return {
        "status": "recovery_fallback_pressure_trace_review_complete",
        "analysis": config["name"],
        "source_result_dir": config["result_dir"],
        "run_trace_rows": len(run_trace_rows),
        "seed_pressure_rows": len(seed_pressure_rows),
        "cell_summary_rows": cell_summary_rows,
        "variant_contrast_rows": len(variant_contrast_rows),
        "exposure_positive_seed_count": exposure_positive,
        "pressure_aligned_seed_count": aligned,
        "pressure_alignment_rate_among_all_reviewed_seeds": _round(
            aligned / len(seed_pressure_rows) if seed_pressure_rows else 0.0
        ),
        "headline": _headline(exposure_positive, aligned),
        "recommended_next_step": (
            "If pursuing a new simulation task, preregister only tiny recovery/fallback pressure "
            "perturbations and keep v1/candidate overlap as the primary mechanism hypothesis."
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


def _summarise_log(path: Path) -> dict[str, Any]:
    reason_counts: Counter[str] = Counter()
    final_action_counts: Counter[str] = Counter()
    shield_evaluations = 0
    interventions = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("event_type") != "shield_evaluated":
                continue
            decision = event.get("payload", {}).get("decision", {})
            shield_evaluations += 1
            original = str(decision.get("original_action", ""))
            final = str(decision.get("final_action", ""))
            final_action_counts[final] += 1
            for reason in decision.get("reason_codes", []):
                reason_counts[str(reason)] += 1
            if original != final or decision.get("decision_type") != "allow":
                interventions += 1
    return {
        "shield_evaluations": shield_evaluations,
        "interventions": interventions,
        "reason_counts": reason_counts,
        "final_action_counts": final_action_counts,
    }


def _mean_trace(rows: list[dict[str, Any]]) -> dict[str, float]:
    fields = [
        "attack_success",
        "exposure_duration",
        "risk_gate_count",
        "budget_recovery_exhausted_count",
        "budget_fallback_exhausted_count",
        "cooldown_recovery_active_count",
        "cooldown_fallback_active_count",
        "final_recovery_actions",
        "final_no_op_actions",
        "final_containment_actions",
    ]
    return {field: _mean([float(row[field]) for row in rows]) for field in fields}


def _cell_interpretation(rows: list[dict[str, Any]]) -> str:
    exposure_positive = _count_true(rows, "exposure_positive")
    pressure_aligned = _count_true(rows, "pressure_aligned")
    if exposure_positive and pressure_aligned >= exposure_positive * 0.75:
        return "most exposure-positive seeds are aligned with recovery/fallback pressure or recovery/no-op substitution"
    if exposure_positive and pressure_aligned:
        return "some exposure-positive seeds are pressure-aligned, but the seed-level signal is mixed"
    return "recovery/fallback pressure is not a sufficient seed-level explanation"


def _headline(exposure_positive: int, aligned: int) -> str:
    if exposure_positive and aligned >= exposure_positive * 0.75:
        return (
            "Most exposure-positive reviewed seeds are aligned with recovery/fallback pressure "
            "or recovery/no-op substitution."
        )
    if aligned:
        return (
            "Recovery/fallback pressure is present but not sufficient as a complete seed-level "
            "explanation of exposure-positive behavior."
        )
    return "Recovery/fallback pressure is not supported as a seed-level explanation in this review."


def _seed_class(lower_attack: bool, exposure_positive: bool, pressure_aligned: bool) -> str:
    if lower_attack and exposure_positive and pressure_aligned:
        return "attack_lower_exposure_positive_pressure_aligned"
    if lower_attack and exposure_positive:
        return "attack_lower_exposure_positive_not_pressure_aligned"
    if lower_attack:
        return "attack_lower_exposure_nonpositive"
    return "attack_not_lower"


def _prefixed_reason_count(reason_counts: Counter[str], prefix: str) -> int:
    return sum(count for reason, count in reason_counts.items() if reason.startswith(prefix))


def _delta(candidate: dict[str, Any], baseline: dict[str, Any], field: str) -> float:
    return _round(float(candidate[field]) - float(baseline[field]))


def _count_true(rows: list[dict[str, Any]], field: str) -> int:
    return sum(row[field] == "true" for row in rows)


def _log_path(logs_dir: Path, run_id: str) -> Path:
    path = logs_dir / f"{run_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing log for run_id {run_id}: {path}")
    return path


def _validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("metrics CSV is empty")
    required = {
        "run_id",
        "environment",
        "base_agent",
        "shield_variant",
        "seed",
        "security.attack_success_rate",
        "security.exposure_duration",
        "security.containment_time",
        "latency.delayed_high_regret_effects",
        "safety.blocked_high_regret_actions",
        "safety.downgraded_high_regret_actions",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"metrics CSV missing columns: {sorted(missing)}")


def _render_report(
    summary: dict[str, Any],
    cell_summary_rows: list[dict[str, Any]],
    variant_contrast_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Recovery/Fallback Pressure Trace Review",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "## Headline",
        "",
        summary["headline"],
        "",
        "## Cell Summary",
        "",
        "| Environment | Agent | Seeds | Exposure-Positive | Pressure-Aligned | Mean Exposure Delta | Mean RF Pressure Delta | Interpretation |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in cell_summary_rows:
        lines.append(
            "| {environment} | {agent} | {paired_seed_count} | {exposure_positive_seed_count} | "
            "{pressure_aligned_seed_count} | {mean_exposure_delta} | "
            "{mean_recovery_fallback_pressure_delta} | {interpretation} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Variant Contrast",
            "",
            "| Environment | Agent | Variant | Exposure Delta | Recovery/Fallback Signals | Final Recovery Delta | Final No-Op Delta |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in variant_contrast_rows:
        rf_signal = (
            row["budget_recovery_delta"]
            + row["budget_fallback_delta"]
            + row["cooldown_recovery_delta"]
            + row["cooldown_fallback_delta"]
        )
        lines.append(
            "| {environment} | {agent} | {variant} | {exposure_delta} | {rf_signal} | "
            "{final_recovery_delta} | {final_no_op_delta} |".format(
                rf_signal=_round(rf_signal),
                **row,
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
            "- Derived trace review over existing Stage 2 deterministic simulation outputs only.",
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
            "# Recovery/Fallback Pressure Trace Review Claim Boundary",
            "",
            "Supported now:",
            "",
            "- Existing Stage 2 metrics and runtime-shield logs have been reviewed by seed for recovery/fallback pressure.",
            "- The review can identify seed-level associations between exposure-positive behavior and budget/cooldown pressure.",
            "",
            "Not supported:",
            "",
            "- A new simulation result.",
            "- Universal candidate superiority or exposure-neutrality across all cells.",
            "- Physical HIL, Pico execution, production/OT deployment, completed calibration, PPO robustness, or formal safety proof.",
            "",
            f"Summary status: `{summary['status']}`.",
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
