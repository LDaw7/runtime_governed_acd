"""Stage 4 Phase 4 confirmation analysis for the coverage-continuity guard.

Reads the explicitly authorized 100-seed deterministic confirmation matrix and
evaluates the preregistered stability gates from
``docs/POST_MVP_STAGE4_PHASE4_CONFIRMATION_PLAN.md``. The seed set is treated as
deterministic scenario coverage, not random sampling; dispersion intervals are
descriptive only.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import median
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import analyse_episode
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_CONFIG = Path("configs/post_mvp_stage4_phase4_confirmation_plan.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_phase4_confirmation_matrix"
)
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_DIR / "analysis"

COMPARATOR = "v0_low_low_comparator"
V1_ANCHOR = "v1_low_low_anchor"
CANDIDATE_ANCHOR = "candidate_low_low_tier_a_anchor"
GUARD = "stage4_coverage_continuity_guard"
VARIANT_ORDER = (COMPARATOR, V1_ANCHOR, CANDIDATE_ANCHOR, GUARD)
CELLS = (
    ("degraded_tier2", "heuristic_defender"),
    ("degraded_tier3", "risky_autonomous_stub"),
)
HELD_OUT_MIN_SEED = 31
BOOTSTRAP_REPLICATES = 1000
ATTACK_ACTIVE_MATERIAL_CHANGE_TOLERANCE = 0.5


def run_stage4_phase4_confirmation_analysis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyze the authorized Phase 4 confirmation matrix."""

    config_source = Path(config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or DEFAULT_OUTPUT_DIR)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    plan = load_yaml(config_source)["stage4_phase4_confirmation_plan"]
    criteria = plan["pass_criteria"]
    thresholds = {
        "tier2_exposure_min": _float(criteria["tier2_min_exposure_reduction_steps"]),
        "tier3_exposure_min": _float(criteria["tier3_min_exposure_reduction_steps"]),
        "seed_consistency_min": int(
            criteria["exposure_seed_consistency_min_lower_or_equal_count_per_cell"]
        ),
        "seed_consistency_denominator": int(
            criteria["exposure_seed_consistency_denominator_per_cell"]
        ),
        "attack_retention_tolerance": _float(
            criteria["attack_success_retention_tolerance_vs_candidate_delta"]
        ),
        "delayed_high_regret_tolerance": _float(
            criteria["delayed_high_regret_max_regression_steps"]
        ),
        "attack_active_material_change_tolerance": ATTACK_ACTIVE_MATERIAL_CHANGE_TOLERANCE,
    }

    rows, inputs = _load_metrics(result_root)
    episodes, reconciliation = _analyse_episodes(rows, inputs)
    if reconciliation["mismatch_count"] != 0:
        raise ValueError(
            "Exposed-step reconciliation failed against exposure_duration: "
            f"{reconciliation['mismatches'][:5]}"
        )

    per_variant = _build_per_variant_table(episodes)
    paired = _build_paired_seed_table(episodes)
    effect_sizes = _build_effect_size_table(paired)
    uncertainty = _build_uncertainty_table(paired)
    held_out = _build_held_out_subset_table(paired)
    mechanism = _build_mechanism_table(per_variant)
    pass_fail = _build_pass_fail_report(
        per_variant=per_variant,
        paired=paired,
        mechanism=mechanism,
        thresholds=thresholds,
        reconciliation=reconciliation,
    )
    verdict = _derive_verdict(pass_fail, reconciliation)
    summary = _build_summary(
        config_source=config_source,
        result_root=result_root,
        episodes=episodes,
        reconciliation=reconciliation,
        thresholds=thresholds,
        pass_fail=pass_fail,
        verdict=verdict,
    )

    outputs = {
        "per_variant_csv": target / "phase4_per_variant_metrics.csv",
        "effect_size_csv": target / "phase4_effect_size_table.csv",
        "uncertainty_csv": target / "phase4_uncertainty_table.csv",
        "paired_seed_csv": target / "phase4_paired_seed_delta_table.csv",
        "held_out_csv": target / "phase4_held_out_subset_table.csv",
        "mechanism_csv": target / "phase4_mechanism_conservation_table.csv",
        "pass_fail_csv": target / "phase4_pass_fail_report.csv",
        "summary_md": target / "phase4_confirmation_summary.md",
        "summary_json": target / "phase4_confirmation_summary.json",
        "claim_boundary_md": target / "phase4_claim_boundary.md",
    }
    _write_csv(per_variant, outputs["per_variant_csv"])
    _write_csv(effect_sizes, outputs["effect_size_csv"])
    _write_csv(uncertainty, outputs["uncertainty_csv"])
    _write_csv(paired, outputs["paired_seed_csv"])
    _write_csv(held_out, outputs["held_out_csv"])
    _write_csv(mechanism, outputs["mechanism_csv"])
    _write_csv(pass_fail, outputs["pass_fail_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, pass_fail), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage4_phase4_confirmation_analysis",
        command=["python", "scripts/analyse_post_mvp_stage4_phase4_confirmation.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[config_source, *[item["metrics_path"] for item in inputs]],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "episode_count": summary["episode_count"],
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "metric_changed": False,
            "runner_configs_created_after_explicit_authorization": True,
            "deterministic_seed_instances_not_random_samples": True,
        },
        claim_boundary=(
            "Post-MVP deterministic simulation confirmation of an opt-in guard over "
            "two focus cells. Supports stability-within-tested-cells only; no "
            "statistical-proof, cross-cell-generality, frozen-paper, hardware, "
            "HIL, calibration, production/OT, or universal-superiority claim."
        ),
        notes=[
            "Seeds 1-30 overlap Phase 3; seeds 31-100 are reported separately.",
            "Bootstrap output is a descriptive dispersion interval only.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _load_metrics(result_root: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows: list[dict[str, str]] = []
    inputs: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        cell_dir = result_root / f"{environment}_{agent}"
        metrics_path = cell_dir / "metrics.csv"
        logs_dir = cell_dir / "logs"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing Phase 4 metrics: {metrics_path}")
        if not logs_dir.exists():
            raise FileNotFoundError(f"Missing Phase 4 logs: {logs_dir}")
        cell_rows = _read_csv(metrics_path)
        required = {
            "run_id",
            "environment",
            "base_agent",
            "shield_variant",
            "seed",
            "security.attack_success_rate",
            "security.exposure_duration",
            "latency.delayed_high_regret_effects",
        }
        missing = required - set(cell_rows[0]) if cell_rows else required
        if missing:
            raise ValueError(f"Phase 4 metrics missing columns: {sorted(missing)}")
        rows.extend(cell_rows)
        inputs.append(
            {
                "environment": environment,
                "agent": agent,
                "metrics_path": metrics_path,
                "logs_dir": logs_dir,
                "row_count": len(cell_rows),
            }
        )
    return rows, inputs


def _analyse_episodes(
    metrics_rows: list[dict[str, str]], inputs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logs_by_cell = {
        (item["environment"], item["agent"]): item["logs_dir"] for item in inputs
    }
    episodes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for row in metrics_rows:
        environment = row["environment"]
        agent = row["base_agent"]
        variant = row["shield_variant"]
        seed = int(row["seed"])
        logs_dir = logs_by_cell[(environment, agent)]
        log_path = Path(logs_dir) / f"{row['run_id']}.jsonl"
        events = parse_jsonl(log_path)
        feature = analyse_episode(events)
        expected = int(round(_float(row["security.exposure_duration"])))
        if feature["exposed_steps"] != expected:
            mismatches.append(
                {
                    "run_id": row["run_id"],
                    "parsed_exposed_steps": feature["exposed_steps"],
                    "metric_exposure_duration": expected,
                }
            )
        episodes.append(
            {
                "run_id": row["run_id"],
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "seed": seed,
                "subset": "held_out_31_100" if seed >= HELD_OUT_MIN_SEED else "phase3_overlap_1_30",
                "attack_success_rate": _float(row["security.attack_success_rate"]),
                "exposure_duration": _float(row["security.exposure_duration"]),
                "delayed_high_regret": _float(row["latency.delayed_high_regret_effects"]),
                "guard_activations": _count_guard_activations(events),
                **feature,
            }
        )
    return episodes, {
        "episode_count": len(episodes),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _build_per_variant_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        for variant in VARIANT_ORDER:
            for subset_name, selected in _variant_subsets(episodes, environment, agent, variant):
                if not selected:
                    continue
                rows.append(
                    {
                        "environment": environment,
                        "agent": agent,
                        "variant": variant,
                        "subset": subset_name,
                        "episode_count": len(selected),
                        "attack_success_rate_mean": _round(
                            _mean([ep["attack_success_rate"] for ep in selected])
                        ),
                        "exposure_duration_mean": _round(
                            _mean([ep["exposure_duration"] for ep in selected])
                        ),
                        "delayed_high_regret_mean": _round(
                            _mean([ep["delayed_high_regret"] for ep in selected])
                        ),
                        "attack_active_steps_mean": _round(
                            _mean([ep["attack_active_steps"] for ep in selected])
                        ),
                        "exposed_steps_mean": _round(
                            _mean([ep["exposed_steps"] for ep in selected])
                        ),
                        "covered_block_steps_mean": _round(
                            _mean([ep["covered_block_steps"] for ep in selected])
                        ),
                        "covered_rate_limit_steps_mean": _round(
                            _mean([ep["covered_rate_limit_steps"] for ep in selected])
                        ),
                        "covered_safe_mode_steps_mean": _round(
                            _mean([ep["covered_safe_mode_steps"] for ep in selected])
                        ),
                        "multi_covered_steps_mean": _round(
                            _mean([ep["multi_covered_steps"] for ep in selected])
                        ),
                        "guard_activation_count": sum(ep["guard_activations"] for ep in selected),
                    }
                )
    return rows


def _build_paired_seed_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (ep["environment"], ep["agent"], ep["variant"], ep["seed"]): ep for ep in episodes
    }
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        for seed in range(1, 101):
            candidate = by_key[(environment, agent, CANDIDATE_ANCHOR, seed)]
            guard = by_key[(environment, agent, GUARD, seed)]
            exposure_delta = candidate["exposure_duration"] - guard["exposure_duration"]
            attack_delta = guard["attack_success_rate"] - candidate["attack_success_rate"]
            delayed_delta = guard["delayed_high_regret"] - candidate["delayed_high_regret"]
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "seed": seed,
                    "subset": "held_out_31_100" if seed >= HELD_OUT_MIN_SEED else "phase3_overlap_1_30",
                    "candidate_exposure_duration": candidate["exposure_duration"],
                    "guard_exposure_duration": guard["exposure_duration"],
                    "exposure_reduction_candidate_minus_guard": _round(exposure_delta),
                    "exposure_outcome": _outcome(exposure_delta, lower_is_better_reduction=True),
                    "candidate_attack_success_rate": candidate["attack_success_rate"],
                    "guard_attack_success_rate": guard["attack_success_rate"],
                    "attack_success_delta_guard_minus_candidate": _round(attack_delta),
                    "attack_success_outcome": _outcome(-attack_delta, lower_is_better_reduction=True),
                    "candidate_delayed_high_regret": candidate["delayed_high_regret"],
                    "guard_delayed_high_regret": guard["delayed_high_regret"],
                    "delayed_high_regret_delta_guard_minus_candidate": _round(delayed_delta),
                    "candidate_rate_limit_coverage": candidate["covered_rate_limit_steps"],
                    "guard_rate_limit_coverage": guard["covered_rate_limit_steps"],
                    "rate_limit_coverage_delta_guard_minus_candidate": _round(
                        guard["covered_rate_limit_steps"]
                        - candidate["covered_rate_limit_steps"]
                    ),
                    "candidate_attack_active_steps": candidate["attack_active_steps"],
                    "guard_attack_active_steps": guard["attack_active_steps"],
                    "attack_active_delta_guard_minus_candidate": _round(
                        guard["attack_active_steps"] - candidate["attack_active_steps"]
                    ),
                    "guard_activation_count": guard["guard_activations"],
                }
            )
    return rows


def _build_effect_size_table(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        for subset_name, selected in _paired_subsets(paired, environment, agent):
            exposure = [r["exposure_reduction_candidate_minus_guard"] for r in selected]
            attack = [r["attack_success_delta_guard_minus_candidate"] for r in selected]
            delayed = [r["delayed_high_regret_delta_guard_minus_candidate"] for r in selected]
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "subset": subset_name,
                    "paired_seed_count": len(selected),
                    "mean_exposure_reduction_candidate_minus_guard": _round(_mean(exposure)),
                    "median_exposure_reduction_candidate_minus_guard": _round(_median(exposure)),
                    "std_exposure_reduction_candidate_minus_guard": _round(_std(exposure)),
                    "mean_attack_success_delta_guard_minus_candidate": _round(_mean(attack)),
                    "median_attack_success_delta_guard_minus_candidate": _round(_median(attack)),
                    "std_attack_success_delta_guard_minus_candidate": _round(_std(attack)),
                    "mean_delayed_hgr_delta_guard_minus_candidate": _round(_mean(delayed)),
                    "median_delayed_hgr_delta_guard_minus_candidate": _round(_median(delayed)),
                    "std_delayed_hgr_delta_guard_minus_candidate": _round(_std(delayed)),
                }
            )
    return rows


def _build_uncertainty_table(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_specs = (
        (
            "exposure_reduction_candidate_minus_guard",
            "positive_means_guard_reduces_exposure",
        ),
        (
            "attack_success_delta_guard_minus_candidate",
            "negative_or_zero_means_guard_retains_or_improves_attack_success",
        ),
        (
            "delayed_high_regret_delta_guard_minus_candidate",
            "negative_or_zero_means_guard_retains_or_improves_lifecycle_pressure",
        ),
    )
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        for subset_name, selected in _paired_subsets(paired, environment, agent):
            for metric, interpretation in metric_specs:
                values = [_float(r[metric]) for r in selected]
                low, high = _descriptive_bootstrap_mean_interval(values)
                rows.append(
                    {
                        "environment": environment,
                        "agent": agent,
                        "subset": subset_name,
                        "metric": metric,
                        "paired_seed_count": len(values),
                        "mean": _round(_mean(values)),
                        "median": _round(_median(values)),
                        "std": _round(_std(values)),
                        "min": _round(min(values) if values else 0.0),
                        "max": _round(max(values) if values else 0.0),
                        "descriptive_bootstrap_mean_interval_low": _round(low),
                        "descriptive_bootstrap_mean_interval_high": _round(high),
                        "interval_kind": "descriptive_dispersion_interval_not_inferential_ci",
                        "interpretation": interpretation,
                        "p_value_claim": False,
                        "statistical_significance_claim": False,
                        "population_inference_claim": False,
                    }
                )
    return rows


def _build_held_out_subset_table(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        selected = [
            r
            for r in paired
            if r["environment"] == environment
            and r["agent"] == agent
            and r["subset"] == "held_out_31_100"
        ]
        exposure = [r["exposure_reduction_candidate_minus_guard"] for r in selected]
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "subset": "held_out_31_100",
                "paired_seed_count": len(selected),
                "mean_exposure_reduction_candidate_minus_guard": _round(_mean(exposure)),
                "median_exposure_reduction_candidate_minus_guard": _round(_median(exposure)),
                "guard_lower_exposure_seed_count": sum(1 for r in selected if r["exposure_outcome"] == "guard_lower"),
                "guard_equal_exposure_seed_count": sum(1 for r in selected if r["exposure_outcome"] == "equal"),
                "guard_worse_exposure_seed_count": sum(1 for r in selected if r["exposure_outcome"] == "guard_worse"),
                "mean_attack_success_delta_guard_minus_candidate": _round(
                    _mean([r["attack_success_delta_guard_minus_candidate"] for r in selected])
                ),
                "mean_delayed_hgr_delta_guard_minus_candidate": _round(
                    _mean([r["delayed_high_regret_delta_guard_minus_candidate"] for r in selected])
                ),
                "mean_rate_limit_coverage_delta_guard_minus_candidate": _round(
                    _mean([r["rate_limit_coverage_delta_guard_minus_candidate"] for r in selected])
                ),
            }
        )
    return rows


def _build_mechanism_table(per_variant: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (r["environment"], r["agent"], r["variant"], r["subset"]): r
        for r in per_variant
    }
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        for subset in ("all_1_100", "held_out_31_100"):
            cand = by_key[(environment, agent, CANDIDATE_ANCHOR, subset)]
            guard = by_key[(environment, agent, GUARD, subset)]
            exposure_reduction = cand["exposure_duration_mean"] - guard["exposure_duration_mean"]
            rate_delta = (
                guard["covered_rate_limit_steps_mean"]
                - cand["covered_rate_limit_steps_mean"]
            )
            attack_active_delta = (
                guard["attack_active_steps_mean"] - cand["attack_active_steps_mean"]
            )
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "subset": subset,
                    "candidate_exposure_mean": cand["exposure_duration_mean"],
                    "guard_exposure_mean": guard["exposure_duration_mean"],
                    "exposure_reduction_candidate_minus_guard": _round(exposure_reduction),
                    "candidate_rate_limit_coverage_mean": cand["covered_rate_limit_steps_mean"],
                    "guard_rate_limit_coverage_mean": guard["covered_rate_limit_steps_mean"],
                    "rate_limit_coverage_delta_guard_minus_candidate": _round(rate_delta),
                    "candidate_attack_active_mean": cand["attack_active_steps_mean"],
                    "guard_attack_active_mean": guard["attack_active_steps_mean"],
                    "attack_active_delta_guard_minus_candidate": _round(attack_active_delta),
                    "guard_activation_count": guard["guard_activation_count"],
                    "mechanism_ok": (
                        exposure_reduction > 0
                        and rate_delta > 0
                        and abs(attack_active_delta)
                        <= ATTACK_ACTIVE_MATERIAL_CHANGE_TOLERANCE
                    ),
                }
            )
    return rows


def _build_pass_fail_report(
    *,
    per_variant: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    mechanism: list[dict[str, Any]],
    thresholds: dict[str, Any],
    reconciliation: dict[str, Any],
) -> list[dict[str, Any]]:
    by_key = {
        (r["environment"], r["agent"], r["variant"], r["subset"]): r
        for r in per_variant
    }
    mechanism_by_key = {
        (r["environment"], r["agent"], r["subset"]): r for r in mechanism
    }
    rows: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        v0 = by_key[(environment, agent, COMPARATOR, "all_1_100")]
        cand = by_key[(environment, agent, CANDIDATE_ANCHOR, "all_1_100")]
        guard = by_key[(environment, agent, GUARD, "all_1_100")]
        selected = [
            r for r in paired if r["environment"] == environment and r["agent"] == agent
        ]
        exposure_min = (
            thresholds["tier2_exposure_min"]
            if environment == "degraded_tier2"
            else thresholds["tier3_exposure_min"]
        )
        exposure_reduction = (
            cand["exposure_duration_mean"] - guard["exposure_duration_mean"]
        )
        lower = sum(1 for r in selected if r["exposure_outcome"] == "guard_lower")
        equal = sum(1 for r in selected if r["exposure_outcome"] == "equal")
        worse = sum(1 for r in selected if r["exposure_outcome"] == "guard_worse")
        lower_or_equal = lower + equal
        attack_delta_vs_candidate = (
            guard["attack_success_rate_mean"] - cand["attack_success_rate_mean"]
        )
        delayed_delta_vs_candidate = (
            guard["delayed_high_regret_mean"] - cand["delayed_high_regret_mean"]
        )
        mechanism_row = mechanism_by_key[(environment, agent, "all_1_100")]
        candidate_delta_vs_v0 = (
            cand["attack_success_rate_mean"] - v0["attack_success_rate_mean"]
        )
        guard_delta_vs_v0 = (
            guard["attack_success_rate_mean"] - v0["attack_success_rate_mean"]
        )
        exposure_ok = exposure_reduction >= exposure_min
        seed_consistency_ok = lower_or_equal >= thresholds["seed_consistency_min"]
        attack_retention_ok = (
            attack_delta_vs_candidate <= thresholds["attack_retention_tolerance"]
        )
        delayed_ok = (
            delayed_delta_vs_candidate <= thresholds["delayed_high_regret_tolerance"]
        )
        mechanism_ok = bool(mechanism_row["mechanism_ok"])
        strict = (
            reconciliation["mismatch_count"] == 0
            and exposure_ok
            and seed_consistency_ok
            and attack_retention_ok
            and delayed_ok
            and mechanism_ok
        )
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "episode_count": len(selected) * 2,
                "candidate_attack_delta_vs_v0": _round(candidate_delta_vs_v0),
                "guard_attack_delta_vs_v0": _round(guard_delta_vs_v0),
                "attack_delta_guard_minus_candidate": _round(attack_delta_vs_candidate),
                "candidate_exposure_mean": cand["exposure_duration_mean"],
                "guard_exposure_mean": guard["exposure_duration_mean"],
                "exposure_reduction_candidate_minus_guard": _round(exposure_reduction),
                "exposure_min_required": exposure_min,
                "exposure_ok": exposure_ok,
                "guard_lower_exposure_seed_count": lower,
                "guard_equal_exposure_seed_count": equal,
                "guard_worse_exposure_seed_count": worse,
                "guard_lower_or_equal_exposure_seed_count": lower_or_equal,
                "seed_consistency_required": thresholds["seed_consistency_min"],
                "seed_consistency_ok": seed_consistency_ok,
                "delayed_hgr_delta_guard_minus_candidate": _round(delayed_delta_vs_candidate),
                "delayed_hgr_ok": delayed_ok,
                "mechanism_ok": mechanism_ok,
                "reconciliation_ok": reconciliation["mismatch_count"] == 0,
                "cell_strict_confirmation": strict,
            }
        )
    return rows


def _derive_verdict(pass_fail: list[dict[str, Any]], reconciliation: dict[str, Any]) -> str:
    if reconciliation["mismatch_count"] != 0:
        return "fail_stop_reconciliation"
    if all(bool(row["cell_strict_confirmation"]) for row in pass_fail):
        return "strict_confirmation_within_tested_cells"
    if any(bool(row["exposure_ok"]) and bool(row["seed_consistency_ok"]) for row in pass_fail):
        return "partial_confirmation_followup"
    return "fail_stop"


def _build_summary(
    *,
    config_source: Path,
    result_root: Path,
    episodes: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    thresholds: dict[str, Any],
    pass_fail: list[dict[str, Any]],
    verdict: str,
) -> dict[str, Any]:
    return {
        "status": "stage4_phase4_confirmation_analysis_complete",
        "config": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(episodes),
        "reconciliation": {
            "total": reconciliation["episode_count"],
            "mismatch_count": reconciliation["mismatch_count"],
            "all_reconcile": reconciliation["mismatch_count"] == 0,
        },
        "thresholds": thresholds,
        "verdict": verdict,
        "cell_evaluations": pass_fail,
        "interpretation_boundary": {
            "post_mvp": True,
            "deterministic_simulation_only": True,
            "stability_within_tested_cells_only": True,
            "statistical_proof_claim": False,
            "cross_cell_generality_claim": False,
            "frozen_paper_claim": False,
            "real_hil": False,
            "completed_calibration": False,
            "pico_quorum": False,
            "production_ot_deployment": False,
            "universal_superiority_claim": False,
        },
    }


def _variant_subsets(
    episodes: list[dict[str, Any]], environment: str, agent: str, variant: str
) -> list[tuple[str, list[dict[str, Any]]]]:
    selected = [
        ep
        for ep in episodes
        if ep["environment"] == environment
        and ep["agent"] == agent
        and ep["variant"] == variant
    ]
    return [
        ("all_1_100", selected),
        ("phase3_overlap_1_30", [ep for ep in selected if ep["seed"] < HELD_OUT_MIN_SEED]),
        ("held_out_31_100", [ep for ep in selected if ep["seed"] >= HELD_OUT_MIN_SEED]),
    ]


def _paired_subsets(
    rows: list[dict[str, Any]], environment: str, agent: str
) -> list[tuple[str, list[dict[str, Any]]]]:
    selected = [
        row
        for row in rows
        if row["environment"] == environment and row["agent"] == agent
    ]
    return [
        ("all_1_100", selected),
        ("phase3_overlap_1_30", [row for row in selected if row["seed"] < HELD_OUT_MIN_SEED]),
        ("held_out_31_100", [row for row in selected if row["seed"] >= HELD_OUT_MIN_SEED]),
    ]


def _count_guard_activations(events: list[dict[str, Any]]) -> int:
    count = 0
    for ev in events:
        if ev.get("event_type") != "shield_evaluated":
            continue
        reasons = ev.get("payload", {}).get("decision", {}).get("reason_codes", [])
        if any(str(reason) == "coverage_continuity:refresh_rate_limit" for reason in reasons):
            count += 1
    return count


def _render_summary(summary: dict[str, Any], pass_fail: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 4 Phase 4 Confirmation Summary",
        "",
        f"Status: `{summary['status']}`.",
        f"Verdict: `{summary['verdict']}`.",
        "",
        "This is a post-MVP deterministic-simulation confirmation matrix over the two",
        "Stage 4 focus cells. Seeds are deterministic scenario instances, not random",
        "population samples; dispersion intervals are descriptive only.",
        "",
        "## Reconciliation",
        "",
        f"- Episodes analysed: `{summary['episode_count']}`.",
        f"- Exposed-step mismatches vs `security.exposure_duration`: `{summary['reconciliation']['mismatch_count']}`.",
        "",
        "## Gate Results",
        "",
        "| Cell | Exposure reduction | Seed lower/equal/worse | Attack delta | Delayed-HGR delta | Mechanism | Strict |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for row in pass_fail:
        lines.append(
            "| {environment}/{agent} | {exposure_reduction_candidate_minus_guard} | "
            "{guard_lower_exposure_seed_count}/{guard_equal_exposure_seed_count}/{guard_worse_exposure_seed_count} | "
            "{attack_delta_guard_minus_candidate} | {delayed_hgr_delta_guard_minus_candidate} | "
            "{mechanism_ok} | {cell_strict_confirmation} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Supports at most stability within the two tested cells.",
            "- Does not claim exposure-neutrality, universal superiority, statistical proof, cross-cell generality, HIL evidence, completed calibration, production/OT deployment, or a frozen-paper update.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4 Phase 4 Confirmation Claim Boundary",
            "",
            f"Verdict: `{summary['verdict']}`.",
            "",
            "Supported: a post-MVP deterministic-simulation stability check of the",
            "opt-in coverage-continuity guard over two preregistered focus cells,",
            "with exposed steps reconciled to the existing exposure metric.",
            "",
            "Not supported: exposure-neutrality, universal guard superiority,",
            "statistical significance, population inference, cross-cell generality,",
            "PPO robustness, frozen-paper update, real HIL, completed calibration,",
            "Pico quorum control, Jetson/MaxRL implementation, production/OT deployment,",
            "or formal safety proof.",
            "",
        ]
    )


def _outcome(value: float, *, lower_is_better_reduction: bool) -> str:
    if abs(value) < 1e-9:
        return "equal"
    if lower_is_better_reduction:
        return "guard_lower" if value > 0 else "guard_worse"
    return "guard_lower" if value < 0 else "guard_worse"


def _descriptive_bootstrap_mean_interval(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(0)
    means: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(_mean(sample))
    means.sort()
    low_index = int(0.025 * (len(means) - 1))
    high_index = int(0.975 * (len(means) - 1))
    return means[low_index], means[high_index]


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


def _median(values: list[float]) -> float:
    return float(median(values)) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def _round(value: Any) -> float:
    return round(float(value), 6)
