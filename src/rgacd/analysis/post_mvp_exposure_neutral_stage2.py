"""Post-MVP exposure-neutral Stage 2 confirmation analysis."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


DEFAULT_CONFIG = Path("configs/post_mvp_exposure_neutral_stage2_confirmation_matrix.yaml")
DEFAULT_RESULT_DIR = Path("results/post_mvp_exposure_neutral_shield/stage2_confirmation_matrix")

COMPARATOR = "v0_low_low_comparator"
TARGET_VARIANTS = (
    "v1_low_low_anchor",
    "candidate_low_low_tier_a_anchor",
    "candidate_low_default_neighbor",
    "candidate_default_low_neighbor",
    "candidate_low_low_containment_relief",
    "candidate_low_low_recovery_relief",
    "candidate_low_low_cooldown_mid",
)
PRIMARY_VARIANT = "candidate_low_low_tier_a_anchor"
KEY_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "latency.delayed_high_regret_effects",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
)


def run_stage2_confirmation_analysis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Summarise the executed Stage 2 deterministic confirmation matrix."""

    config_source = Path(config_path)
    result_root = Path(result_dir)
    target = Path(output_dir or result_root)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    config = load_yaml(config_source)
    experiment = config["experiment"]
    metrics_path = result_root / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Stage 2 metrics missing: {metrics_path}")

    assert_no_real_actuation(result_root)
    rows = _read_csv(metrics_path)
    _validate_rows(rows)

    grouped = _group_means(rows)
    direct_rows = build_direct_comparisons(grouped)
    variant_rows = build_variant_summary(direct_rows)
    seed_rows = build_seed_paired_summary(rows)

    tier_a_rows = [
        row
        for row in direct_rows
        if row["variant"] == PRIMARY_VARIANT
        and (row["environment"], row["agent"]) in _tier_a_pairs(experiment)
    ]
    primary_rows = [row for row in direct_rows if row["variant"] == PRIMARY_VARIANT]
    v1_match_rows = _v1_candidate_match_rows(direct_rows)

    summary = build_summary(
        experiment=experiment,
        rows=rows,
        direct_rows=direct_rows,
        variant_rows=variant_rows,
        seed_rows=seed_rows,
        tier_a_rows=tier_a_rows,
        primary_rows=primary_rows,
        v1_match_rows=v1_match_rows,
        result_root=result_root,
        config_source=config_source,
    )

    outputs = {
        "report": target / "stage2_confirmation_matrix_summary.md",
        "json": target / "stage2_confirmation_matrix_summary.json",
        "direct_comparisons_csv": target / "stage2_direct_comparison_table.csv",
        "variant_summary_csv": target / "stage2_variant_summary_table.csv",
        "seed_paired_summary_csv": target / "stage2_seed_paired_summary_table.csv",
        "claim_boundary_md": target / "stage2_claim_boundary.md",
        "combined_readout_md": target / "stage1_stage2_combined_readout.md",
    }
    _write_csv(direct_rows, outputs["direct_comparisons_csv"])
    _write_csv(variant_rows, outputs["variant_summary_csv"])
    _write_csv(seed_rows, outputs["seed_paired_summary_csv"])
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["combined_readout_md"].write_text(_render_combined_readout(summary), encoding="utf-8")
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, variant_rows, seed_rows), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="post_mvp_exposure_neutral_stage2_confirmation_analysis",
        config_path=config_source,
        output_dir=target,
        inputs=[metrics_path, config_source],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "stage2_matrix_executed": True,
            "episode_count": summary["episode_count"],
            "hardware_execution": False,
            "pico_execution": False,
            "pico_shadow_witness": False,
            "approval_file_created": False,
            "real_actuation_true_count": 0,
            "fixture_implementation": False,
            "ppo_retraining": False,
            "simulator_reward_action_space_change": False,
        },
        claim_boundary=(
            "Post-MVP deterministic confirmation result only; no HIL, Pico, hardware, "
            "completed calibration, or universal candidate-superiority claim."
        ),
        notes=[
            "Analyses the Stage 2 confirmation matrix using preregistered criteria.",
            "Compares the Stage 1 low/low candidate family against the v0 low/low comparator.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(summary, variant_rows, seed_rows), encoding="utf-8")
    outputs["combined_readout_md"].write_text(_render_combined_readout(summary), encoding="utf-8")
    return summary


def build_direct_comparisons(grouped: dict[tuple[str, str, str], dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cells = sorted({(env, agent) for env, agent, _variant in grouped})
    for environment, agent in cells:
        comparator_key = (environment, agent, COMPARATOR)
        if comparator_key not in grouped:
            continue
        comparator = grouped[comparator_key]
        for variant in TARGET_VARIANTS:
            key = (environment, agent, variant)
            if key not in grouped:
                continue
            values = grouped[key]
            attack_delta = values["security.attack_success_rate"] - comparator["security.attack_success_rate"]
            exposure_delta = values["security.exposure_duration"] - comparator["security.exposure_duration"]
            delayed_delta = (
                values["latency.delayed_high_regret_effects"]
                - comparator["latency.delayed_high_regret_effects"]
            )
            blocked_delta = (
                values["safety.blocked_high_regret_actions"]
                - comparator["safety.blocked_high_regret_actions"]
            )
            downgraded_delta = (
                values["safety.downgraded_high_regret_actions"]
                - comparator["safety.downgraded_high_regret_actions"]
            )
            lower_attack = attack_delta < 0
            exposure_improved_or_equal = exposure_delta <= 0
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "comparator": COMPARATOR,
                    "variant": variant,
                    "attack_mean": _round(values["security.attack_success_rate"]),
                    "comparator_attack_mean": _round(comparator["security.attack_success_rate"]),
                    "attack_delta": _round(attack_delta),
                    "exposure_mean": _round(values["security.exposure_duration"]),
                    "comparator_exposure_mean": _round(comparator["security.exposure_duration"]),
                    "exposure_delta": _round(exposure_delta),
                    "delayed_high_regret_delta": _round(delayed_delta),
                    "blocked_high_regret_delta": _round(blocked_delta),
                    "downgraded_high_regret_delta": _round(downgraded_delta),
                    "lower_attack_success": str(lower_attack).lower(),
                    "exposure_improved_or_equal": str(exposure_improved_or_equal).lower(),
                    "attack_and_exposure_improved": str(lower_attack and exposure_improved_or_equal).lower(),
                    "stage2_tier": _tier_label(lower_attack, exposure_improved_or_equal),
                }
            )
    return rows


def build_variant_summary(direct_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in direct_rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for variant, rows in sorted(by_variant.items()):
        count = len(rows)
        lower_attack = sum(row["lower_attack_success"] == "true" for row in rows)
        exposure_ok = sum(row["exposure_improved_or_equal"] == "true" for row in rows)
        both = sum(row["attack_and_exposure_improved"] == "true" for row in rows)
        attack_delta = sum(float(row["attack_delta"]) for row in rows) / count
        exposure_delta = sum(float(row["exposure_delta"]) for row in rows) / count
        summary_rows.append(
            {
                "variant": variant,
                "cell_count": count,
                "lower_attack_success_cells": lower_attack,
                "exposure_improved_or_equal_cells": exposure_ok,
                "attack_and_exposure_improved_cells": both,
                "mean_attack_delta": _round(attack_delta),
                "mean_exposure_delta": _round(exposure_delta),
                "interpretation": _variant_interpretation(lower_attack, exposure_ok, both, count),
            }
        )
    return summary_rows


def build_seed_paired_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_key = {
        (
            row["environment"],
            row["base_agent"],
            row["shield_variant"],
            row["seed"],
        ): row
        for row in rows
    }
    cells = sorted({(row["environment"], row["base_agent"], row["seed"]) for row in rows})
    per_variant_cell: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for environment, agent, seed in cells:
        comparator = by_key.get((environment, agent, COMPARATOR, seed))
        if comparator is None:
            continue
        for variant in TARGET_VARIANTS:
            candidate = by_key.get((environment, agent, variant, seed))
            if candidate is None:
                continue
            attack_delta = (
                float(candidate["security.attack_success_rate"])
                - float(comparator["security.attack_success_rate"])
            )
            exposure_delta = (
                float(candidate["security.exposure_duration"])
                - float(comparator["security.exposure_duration"])
            )
            per_variant_cell.setdefault((environment, agent, variant), []).append((attack_delta, exposure_delta))

    summary_rows: list[dict[str, Any]] = []
    for (environment, agent, variant), deltas in sorted(per_variant_cell.items()):
        attack_deltas = [delta[0] for delta in deltas]
        exposure_deltas = [delta[1] for delta in deltas]
        both = sum(attack < 0 and exposure <= 0 for attack, exposure in deltas)
        summary_rows.append(
            {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "paired_seed_count": len(deltas),
                "attack_delta_mean": _round(_mean(attack_deltas)),
                "attack_delta_stdev": _round(_sample_stdev(attack_deltas)),
                "exposure_delta_mean": _round(_mean(exposure_deltas)),
                "exposure_delta_stdev": _round(_sample_stdev(exposure_deltas)),
                "lower_attack_seed_count": sum(value < 0 for value in attack_deltas),
                "exposure_improved_or_equal_seed_count": sum(value <= 0 for value in exposure_deltas),
                "attack_and_exposure_improved_seed_count": both,
            }
        )
    return summary_rows


def build_summary(
    *,
    experiment: dict[str, Any],
    rows: list[dict[str, str]],
    direct_rows: list[dict[str, Any]],
    variant_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    tier_a_rows: list[dict[str, Any]],
    primary_rows: list[dict[str, Any]],
    v1_match_rows: list[dict[str, Any]],
    result_root: Path,
    config_source: Path,
) -> dict[str, Any]:
    primary_both = sum(row["attack_and_exposure_improved"] == "true" for row in primary_rows)
    primary_attack = sum(row["lower_attack_success"] == "true" for row in primary_rows)
    primary_exposure = sum(row["exposure_improved_or_equal"] == "true" for row in primary_rows)
    tier_a_replicated = sum(row["attack_and_exposure_improved"] == "true" for row in tier_a_rows)
    primary_variant = next(
        row for row in variant_rows if row["variant"] == PRIMARY_VARIANT
    )
    confirmation = _confirmation_verdict(
        tier_a_replicated=tier_a_replicated,
        tier_a_count=len(tier_a_rows),
        primary_attack=primary_attack,
        primary_exposure=primary_exposure,
        primary_count=len(primary_rows),
        mean_exposure_delta=float(primary_variant["mean_exposure_delta"]),
    )
    return {
        "status": "stage2_simulation_analysis_complete",
        "config": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(rows),
        "planned_episode_count": (
            len(experiment["shield_variants"])
            * len(experiment["agents"])
            * len(experiment["environments"])
            * len(experiment["seeds"])
            * experiment["episodes_per_seed"]
        ),
        "variant_count": len(experiment["shield_variants"]),
        "agent_count": len(experiment["agents"]),
        "environment_count": len(experiment["environments"]),
        "seed_count": len(experiment["seeds"]),
        "stage0_tier_a_replication": {
            "tested_tier_a_cells": len(tier_a_rows),
            "replicated_attack_and_exposure_improvement_cells": tier_a_replicated,
            "verdict": "replicated_in_targeted_cells"
            if tier_a_replicated == len(tier_a_rows) and tier_a_rows
            else "not_fully_replicated",
        },
        "primary_candidate_low_low_vs_v0_low_low": {
            "tested_cells": len(primary_rows),
            "lower_attack_success_cells": primary_attack,
            "exposure_improved_or_equal_cells": primary_exposure,
            "attack_and_exposure_improved_cells": primary_both,
            "mean_attack_delta": primary_variant["mean_attack_delta"],
            "mean_exposure_delta": primary_variant["mean_exposure_delta"],
        },
        "pre_registered_confirmation": confirmation,
        "v1_candidate_low_low_overlap": {
            "matched_cells": len(v1_match_rows),
            "all_primary_metrics_identical": all(row["primary_metrics_identical"] for row in v1_match_rows),
            "interpretation": "candidate low/low matches v1 low/low on attack, exposure, and delayed-high-regret metrics in tested cells",
        },
        "variant_summary": variant_rows,
        "seed_paired_summary": seed_rows,
        "claim_boundary": {
            "new_result": "post_mvp_simulation_only",
            "paper_status": "not_part_of_frozen_mvp_paper",
            "real_hil": False,
            "pico": False,
            "hardware_execution": False,
            "completed_calibration": False,
            "universal_candidate_superiority": False,
            "formal_safety_proof": False,
        },
        "interpretation": _interpretation(confirmation["verdict"]),
    }


def _confirmation_verdict(
    *,
    tier_a_replicated: int,
    tier_a_count: int,
    primary_attack: int,
    primary_exposure: int,
    primary_count: int,
    mean_exposure_delta: float,
) -> dict[str, Any]:
    strong = (
        tier_a_count > 0
        and tier_a_replicated == tier_a_count
        and primary_attack == primary_count
        and primary_exposure >= 3
        and mean_exposure_delta <= 0
    )
    mixed = (
        tier_a_count > 0
        and tier_a_replicated == tier_a_count
        and primary_attack == primary_count
        and not strong
    )
    if strong:
        verdict = "strong_confirmation"
    elif mixed:
        verdict = "bounded_mixed_followup"
    else:
        verdict = "not_confirmed"
    return {
        "verdict": verdict,
        "criteria": {
            "tier_a_replicated_all": tier_a_replicated == tier_a_count and tier_a_count > 0,
            "primary_attack_lower_all": primary_attack == primary_count and primary_count > 0,
            "primary_exposure_ok_at_least_3_of_4": primary_exposure >= 3,
            "primary_mean_exposure_delta_nonpositive": mean_exposure_delta <= 0,
        },
    }


def _interpretation(verdict: str) -> str:
    if verdict == "strong_confirmation":
        return (
            "Stage 2 strongly confirms the targeted exposure-neutral signal under the preregistered "
            "criteria, but the claim remains post-MVP deterministic simulation only."
        )
    if verdict == "bounded_mixed_followup":
        return (
            "Stage 2 confirms the Tier A/local attack-success signal but keeps exposure benefit "
            "cell-specific or mean exposure-positive. This is useful mechanism evidence, not a "
            "general exposure-neutral superiority result."
        )
    return (
        "Stage 2 does not confirm the Stage 1 targeted signal under the preregistered criteria. "
        "The branch should pivot to mechanism diagnosis before any broader claims."
    )


def _group_means(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, float]]:
    grouped_values: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for row in rows:
        key = (row["environment"], row["base_agent"], row["shield_variant"])
        grouped_values.setdefault(key, {metric: [] for metric in KEY_METRICS})
        for metric in KEY_METRICS:
            if row.get(metric, "") != "":
                grouped_values[key][metric].append(float(row[metric]))
    return {
        key: {metric: sum(values) / len(values) for metric, values in metrics.items()}
        for key, metrics in grouped_values.items()
    }


def _v1_candidate_match_rows(direct_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cell_variant = {
        (row["environment"], row["agent"], row["variant"]): row for row in direct_rows
    }
    matches: list[dict[str, Any]] = []
    cells = sorted({(row["environment"], row["agent"]) for row in direct_rows})
    for environment, agent in cells:
        v1 = by_cell_variant.get((environment, agent, "v1_low_low_anchor"))
        candidate = by_cell_variant.get((environment, agent, PRIMARY_VARIANT))
        if v1 is None or candidate is None:
            continue
        primary_same = all(
            float(v1[field]) == float(candidate[field])
            for field in ("attack_delta", "exposure_delta", "delayed_high_regret_delta")
        )
        matches.append(
            {
                "environment": environment,
                "agent": agent,
                "primary_metrics_identical": primary_same,
            }
        )
    return matches


def _tier_a_pairs(experiment: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (str(region["environment"]), str(region["agent"]))
        for region in experiment.get("stage2_basis", {}).get("tier_a_regions", [])
    }


def _variant_interpretation(lower_attack: int, exposure_ok: int, both: int, count: int) -> str:
    if both == count:
        return "attack and exposure improved in all tested cells"
    if lower_attack == count and both:
        return "attack improved throughout, exposure benefit is cell-specific"
    if lower_attack and exposure_ok:
        return "mixed targeted signal"
    return "not exposure-neutral in this matrix"


def _tier_label(lower_attack: bool, exposure_ok: bool) -> str:
    if lower_attack and exposure_ok:
        return "A"
    if lower_attack:
        return "B"
    if exposure_ok:
        return "C"
    return "D"


def _validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Stage 2 metrics are empty")
    missing = {"environment", "base_agent", "shield_variant", "seed"} | set(KEY_METRICS)
    missing -= set(rows[0])
    if missing:
        raise ValueError(f"Stage 2 metrics missing columns: {sorted(missing)}")


def _render_report(
    summary: dict[str, Any],
    variant_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
) -> str:
    tier = summary["stage0_tier_a_replication"]
    primary = summary["primary_candidate_low_low_vs_v0_low_low"]
    confirmation = summary["pre_registered_confirmation"]
    lines = [
        "# Stage 2 Confirmation Matrix Summary",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "## Verdict",
        "",
        summary["interpretation"],
        "",
        f"Pre-registered verdict: `{confirmation['verdict']}`.",
        "",
        "## Key Counts",
        "",
        f"- Episodes: `{summary['episode_count']}` / planned `{summary['planned_episode_count']}`.",
        f"- Stage 0 Tier A replication: `{tier['replicated_attack_and_exposure_improvement_cells']}` / `{tier['tested_tier_a_cells']}` cells.",
        f"- Primary candidate low/low lower attack success: `{primary['lower_attack_success_cells']}` / `{primary['tested_cells']}` cells.",
        f"- Primary candidate low/low exposure improved/equal: `{primary['exposure_improved_or_equal_cells']}` / `{primary['tested_cells']}` cells.",
        f"- Primary candidate low/low both attack and exposure improved: `{primary['attack_and_exposure_improved_cells']}` / `{primary['tested_cells']}` cells.",
        f"- Primary candidate mean attack delta: `{primary['mean_attack_delta']}`.",
        f"- Primary candidate mean exposure delta: `{primary['mean_exposure_delta']}`.",
        "",
        "## Variant Summary",
        "",
        "| Variant | Lower Attack | Exposure OK | Both | Mean Attack Delta | Mean Exposure Delta | Interpretation |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in variant_rows:
        lines.append(
            "| {variant} | {lower_attack_success_cells}/{cell_count} | "
            "{exposure_improved_or_equal_cells}/{cell_count} | "
            "{attack_and_exposure_improved_cells}/{cell_count} | "
            "{mean_attack_delta} | {mean_exposure_delta} | {interpretation} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Candidate Seed-Paired Summary",
            "",
            "| Environment | Agent | Seeds | Attack Delta Mean | Exposure Delta Mean | Both Seeds |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in seed_rows:
        if row["variant"] != PRIMARY_VARIANT:
            continue
        lines.append(
            "| {environment} | {agent} | {paired_seed_count} | {attack_delta_mean} | "
            "{exposure_delta_mean} | {attack_and_exposure_improved_seed_count} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- Post-MVP deterministic simulation only.",
            "- Not part of the frozen MVP paper evidence spine unless a future claim-boundary review promotes it.",
            "- No Pi, Pico, real HIL, fixture implementation, approval file, PPO retraining, simulator/reward/action-space change, or completed calibration.",
            "- Does not support universal candidate superiority.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 2 Claim Boundary",
            "",
            "Supported now:",
            "",
            "- A post-MVP deterministic Stage 2 confirmation matrix has been run and analysed.",
            "- The result can be interpreted only under the preregistered confirmation criteria.",
            "- The evidence is simulation-only and outside the frozen MVP paper package.",
            "",
            "Not supported:",
            "",
            "- Universal candidate superiority.",
            "- Physical HIL, Pico execution, production/OT deployment, or completed digital-twin calibration.",
            "- Statistical proof, PPO robustness, formal safety proof, or hardware-readiness claims.",
            "",
            f"Summary status: `{summary['status']}`.",
            f"Pre-registered verdict: `{summary['pre_registered_confirmation']['verdict']}`.",
            "",
        ]
    )


def _render_combined_readout(summary: dict[str, Any]) -> str:
    primary = summary["primary_candidate_low_low_vs_v0_low_low"]
    tier = summary["stage0_tier_a_replication"]
    confirmation = summary["pre_registered_confirmation"]
    return "\n".join(
        [
            "# Stage 1 / Stage 2 Post-MVP Exposure-Neutral Readout",
            "",
            "## Status",
            "",
            "This is a post-MVP deterministic simulation readout. It is not part of the frozen paper evidence spine.",
            "",
            "## Stage 1",
            "",
            "- Stage 1 ran 440 deterministic episodes.",
            "- The two Stage 0 Tier A diagnostic cells replicated.",
            "- The broader four-cell candidate low/low comparison was mixed: attack success improved in all four cells, while exposure improved or tied in two of four cells.",
            "- Candidate low/low overlapped v1 low/low on primary metrics, keeping v1/action-class-budget behavior as the likely driver.",
            "",
            "## Stage 2",
            "",
            f"- Stage 2 ran `{summary['episode_count']}` deterministic episodes.",
            f"- Pre-registered verdict: `{confirmation['verdict']}`.",
            f"- Stage 0 Tier A replication: `{tier['replicated_attack_and_exposure_improvement_cells']}` / `{tier['tested_tier_a_cells']}` cells.",
            f"- Primary candidate low/low lower attack success: `{primary['lower_attack_success_cells']}` / `{primary['tested_cells']}` cells.",
            f"- Primary candidate low/low exposure improved/equal: `{primary['exposure_improved_or_equal_cells']}` / `{primary['tested_cells']}` cells.",
            f"- Primary candidate mean attack delta: `{primary['mean_attack_delta']}`.",
            f"- Primary candidate mean exposure delta: `{primary['mean_exposure_delta']}`.",
            "",
            "## Interpretation",
            "",
            summary["interpretation"],
            "",
            "## Boundary",
            "",
            "No Pi, Pico, real HIL, fixture implementation, approval file, PPO retraining, simulator/reward/action-space change, completed calibration, or universal candidate-superiority claim is supported by this readout.",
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


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _round(value: float) -> float:
    return round(value, 6)
