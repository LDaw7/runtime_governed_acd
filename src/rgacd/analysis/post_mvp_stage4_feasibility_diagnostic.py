"""Stage 4a feasibility diagnostic over existing Stage 3 logs.

This derived analysis answers the hostile-review question for the Stage 4
coverage-continuity design: are exposed gaps at least partly caused by
redirectable non-rate/block proposals while containment budget is still
available, or are they entirely latency/lockout-bound?

It reads existing Stage 3 logs and metrics only. It runs no episodes and changes
no shield, simulator, reward, or action-space behaviour.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.envs.actions import ActionName
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_CONFIG = Path("configs/post_mvp_stage4_feasibility_diagnostic.yaml")
DEFAULT_STAGE3_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage3_micro_perturbation_matrix"
)
DEFAULT_OUTPUT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_feasibility_diagnostic"
)

CANDIDATE_ANCHOR = "candidate_low_low_tier_a_anchor"
RATE_BLOCK_ACTIONS = {
    ActionName.RATE_LIMIT_SOURCE.value,
    ActionName.BLOCK_SOURCE_TEMP.value,
}
REDIRECTABLE_ACTIONS = {
    ActionName.NO_OP.value,
    ActionName.INCREASE_MONITORING.value,
    ActionName.RESTART_SERVICE.value,
    ActionName.SAFE_MODE.value,
}
EPSILON = 1e-9


def run_stage4_feasibility_diagnostic(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    stage3_result_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the read-only Stage 4a feasibility diagnostic."""

    config_source = Path(config_path)
    config = load_yaml(config_source)["stage4_feasibility_diagnostic"]
    result_root = Path(stage3_result_dir or config["stage3_result_dir"])
    target = Path(output_dir or config["output_dir"])
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    focus_cells = [
        (str(cell["environment"]), str(cell["agent"])) for cell in config["focus_cells"]
    ]
    focus_variants = [str(item) for item in config["focus_variants"]]
    thresholds = config["feasibility_thresholds"]

    rows, inputs = _load_metrics(result_root, focus_cells, focus_variants)
    episodes, reconciliation = _analyse_episodes(rows, inputs)
    if reconciliation["mismatch_count"] != 0:
        raise ValueError(
            "Stage 4a feasibility diagnostic exposed-step reconciliation failed: "
            f"{reconciliation['mismatches'][:5]}"
        )

    by_cell = _aggregate_by_cell(episodes, thresholds)
    action_mix = _aggregate_action_mix(episodes)
    seed_table = _build_seed_table(episodes)
    traceability = _build_traceability()
    summary = _build_summary(
        config_source=config_source,
        result_root=result_root,
        episodes=episodes,
        reconciliation=reconciliation,
        by_cell=by_cell,
        thresholds=thresholds,
        verdict_variant=str(config.get("verdict_variant", CANDIDATE_ANCHOR)),
    )

    outputs = {
        "by_cell_csv": target / "stage4a_feasibility_by_cell.csv",
        "action_mix_csv": target / "stage4a_redirectable_action_mix.csv",
        "seed_table_csv": target / "stage4a_seed_opportunity_table.csv",
        "traceability_csv": target / "stage4a_traceability.csv",
        "summary_md": target / "stage4a_feasibility_summary.md",
        "summary_json": target / "stage4a_feasibility_summary.json",
        "claim_boundary_md": target / "stage4a_claim_boundary.md",
    }
    _write_csv(by_cell, outputs["by_cell_csv"])
    _write_csv(action_mix, outputs["action_mix_csv"])
    _write_csv(seed_table, outputs["seed_table_csv"])
    _write_csv(traceability, outputs["traceability_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, by_cell, action_mix), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage4a_feasibility_diagnostic",
        command=["python", "scripts/analyse_post_mvp_stage4_feasibility_diagnostic.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[config_source, *[item["metrics_path"] for item in inputs]],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "episode_count": summary["episode_count"],
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "implementation_added": False,
            "runner_config": False,
            "hardware_execution": False,
            "pi_execution": False,
            "pico_execution": False,
            "simulator_reward_action_space_change": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP derived feasibility diagnostic over existing Stage 3 "
            "deterministic simulation logs only. It is a design precondition, "
            "not Stage 4 implementation or execution evidence."
        ),
        notes=[
            "Reads the existing 480 Stage 3 logs; feasibility verdict is keyed to the candidate anchor.",
            "Exposed-step counts reconcile to the frozen exposure_duration metric.",
            "Feasibility requires redirectable non-rate/block proposals while containment budget remains available in both focus cells.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def analyse_episode_feasibility(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyse one episode for redirectable coverage-continuity opportunities."""

    states = [ev for ev in events if ev.get("event_type") == "state_observed"]
    proposals = [ev for ev in events if ev.get("event_type") == "action_proposed"]
    shields = [ev for ev in events if ev.get("event_type") == "shield_evaluated"]
    executed = [ev for ev in events if ev.get("event_type") == "action_executed"]
    lengths = {len(states), len(proposals), len(shields), len(executed)}
    if len(lengths) != 1:
        raise ValueError(
            "state/proposal/shield/executed length mismatch "
            f"({len(states)}, {len(proposals)}, {len(shields)}, {len(executed)})"
        )

    result: dict[str, Any] = {
        "total_steps": len(states),
        "attack_active_steps": 0,
        "exposed_steps": 0,
        "coverage_lapse_transition_steps": 0,
        "persistent_exposed_steps": 0,
        "already_rate_block_proposed_steps": 0,
        "already_rate_block_executed_steps": 0,
        "affordable_exposed_steps": 0,
        "lockout_bound_exposed_steps": 0,
        "redirectable_affordable_exposed_steps": 0,
        "pre_lapse_redirectable_affordable_steps": 0,
        "redirectable_action_counts": {action: 0 for action in sorted(REDIRECTABLE_ACTIONS)},
        "late_rate_block_execution_steps": 0,
    }

    exposed_flags = [_is_exposed(_state(ev)) for ev in states]
    attack_flags = [bool(_state(ev).get("attack_active", False)) for ev in states]

    for index, state_event in enumerate(states):
        state = _state(state_event)
        if not attack_flags[index]:
            continue
        result["attack_active_steps"] += 1
        if not exposed_flags[index]:
            continue

        result["exposed_steps"] += 1
        previous_exposed = bool(index > 0 and exposed_flags[index - 1])
        if previous_exposed:
            result["persistent_exposed_steps"] += 1
        elif index > 0 and attack_flags[index - 1] and not exposed_flags[index - 1]:
            result["coverage_lapse_transition_steps"] += 1

        proposal_action = str(proposals[index].get("payload", {}).get("action", ""))
        decision = shields[index].get("payload", {}).get("decision", {})
        final_action = str(decision.get("final_action", ""))
        executed_action = str(executed[index].get("payload", {}).get("action", ""))
        affordable = _containment_affordable(decision)

        if proposal_action in RATE_BLOCK_ACTIONS or final_action in RATE_BLOCK_ACTIONS:
            result["already_rate_block_proposed_steps"] += 1
        if executed_action in RATE_BLOCK_ACTIONS:
            result["already_rate_block_executed_steps"] += 1
            if bool(executed[index].get("payload", {}).get("applied_from_queue", False)):
                result["late_rate_block_execution_steps"] += 1
        if affordable:
            result["affordable_exposed_steps"] += 1
        else:
            result["lockout_bound_exposed_steps"] += 1
        if affordable and proposal_action in REDIRECTABLE_ACTIONS:
            result["redirectable_affordable_exposed_steps"] += 1
            result["redirectable_action_counts"][proposal_action] += 1

        if index > 0 and attack_flags[index - 1] and not exposed_flags[index - 1]:
            previous_decision = shields[index - 1].get("payload", {}).get("decision", {})
            previous_proposal = str(proposals[index - 1].get("payload", {}).get("action", ""))
            if (
                _containment_affordable(previous_decision)
                and previous_proposal in REDIRECTABLE_ACTIONS
            ):
                result["pre_lapse_redirectable_affordable_steps"] += 1
    return result


def _load_metrics(
    result_root: Path,
    focus_cells: list[tuple[str, str]],
    focus_variants: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows: list[dict[str, str]] = []
    inputs: list[dict[str, Any]] = []
    for environment, agent in focus_cells:
        cell_dir = result_root / f"{environment}_{agent}"
        metrics_path = cell_dir / "metrics.csv"
        logs_dir = cell_dir / "logs"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing Stage 3 metrics: {metrics_path}")
        if not logs_dir.exists():
            raise FileNotFoundError(f"Missing Stage 3 logs dir: {logs_dir}")
        cell_rows = [
            row
            for row in _read_csv(metrics_path)
            if row.get("shield_variant") in focus_variants
        ]
        required = {
            "run_id",
            "environment",
            "base_agent",
            "shield_variant",
            "seed",
            "security.exposure_duration",
        }
        missing = required - set(cell_rows[0]) if cell_rows else required
        if missing:
            raise ValueError(f"Stage 3 metrics missing columns: {sorted(missing)}")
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
    rows: list[dict[str, str]],
    inputs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logs_by_cell = {
        (item["environment"], item["agent"]): item["logs_dir"] for item in inputs
    }
    episodes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for row in rows:
        environment = row["environment"]
        agent = row["base_agent"]
        run_id = row["run_id"]
        log_path = Path(logs_by_cell[(environment, agent)]) / f"{run_id}.jsonl"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing Stage 3 log: {log_path}")
        features = analyse_episode_feasibility(parse_jsonl(log_path))
        expected = int(round(_float(row["security.exposure_duration"])))
        if features["exposed_steps"] != expected:
            mismatches.append(
                {
                    "run_id": run_id,
                    "parsed_exposed_steps": features["exposed_steps"],
                    "metric_exposure_duration": expected,
                }
            )
        episodes.append(
            {
                "run_id": run_id,
                "environment": environment,
                "agent": agent,
                "variant": row["shield_variant"],
                "seed": row["seed"],
                "metric_exposure_duration": expected,
                **features,
            }
        )
    return episodes, {
        "episode_count": len(episodes),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _aggregate_by_cell(
    episodes: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    min_steps = int(thresholds["minimum_redirectable_affordable_steps_per_cell"])
    min_fraction = float(
        thresholds["minimum_redirectable_affordable_fraction_of_exposed_per_cell"]
    )
    for environment, agent, variant in sorted(
        {(ep["environment"], ep["agent"], ep["variant"]) for ep in episodes}
    ):
        selected = [
            ep
            for ep in episodes
            if ep["environment"] == environment
            and ep["agent"] == agent
            and ep["variant"] == variant
        ]
        exposed = sum(ep["exposed_steps"] for ep in selected)
        redirectable = sum(ep["redirectable_affordable_exposed_steps"] for ep in selected)
        row = {
            "environment": environment,
            "agent": agent,
            "variant": variant,
            "episode_count": len(selected),
            "exposed_steps": exposed,
            "metric_exposure_duration_sum": sum(ep["metric_exposure_duration"] for ep in selected),
            "exposed_reconciles": str(
                exposed == sum(ep["metric_exposure_duration"] for ep in selected)
            ).lower(),
            "coverage_lapse_transition_steps": sum(
                ep["coverage_lapse_transition_steps"] for ep in selected
            ),
            "persistent_exposed_steps": sum(ep["persistent_exposed_steps"] for ep in selected),
            "already_rate_block_proposed_steps": sum(
                ep["already_rate_block_proposed_steps"] for ep in selected
            ),
            "already_rate_block_executed_steps": sum(
                ep["already_rate_block_executed_steps"] for ep in selected
            ),
            "late_rate_block_execution_steps": sum(
                ep["late_rate_block_execution_steps"] for ep in selected
            ),
            "affordable_exposed_steps": sum(ep["affordable_exposed_steps"] for ep in selected),
            "lockout_bound_exposed_steps": sum(
                ep["lockout_bound_exposed_steps"] for ep in selected
            ),
            "redirectable_affordable_exposed_steps": redirectable,
            "pre_lapse_redirectable_affordable_steps": sum(
                ep["pre_lapse_redirectable_affordable_steps"] for ep in selected
            ),
            "redirectable_affordable_fraction_of_exposed": _round(
                _safe_div(redirectable, exposed)
            ),
        }
        row["passes_feasibility_thresholds"] = str(
            redirectable >= min_steps
            and row["redirectable_affordable_fraction_of_exposed"] + EPSILON >= min_fraction
        ).lower()
        rows.append(row)
    return rows


def _aggregate_action_mix(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment, agent, variant in sorted(
        {(ep["environment"], ep["agent"], ep["variant"]) for ep in episodes}
    ):
        selected = [
            ep
            for ep in episodes
            if ep["environment"] == environment
            and ep["agent"] == agent
            and ep["variant"] == variant
        ]
        totals = {action: 0 for action in sorted(REDIRECTABLE_ACTIONS)}
        for ep in selected:
            for action, count in ep["redirectable_action_counts"].items():
                totals[action] += int(count)
        for action, count in totals.items():
            rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "redirectable_action": action,
                    "redirectable_affordable_exposed_steps": count,
                }
            )
    return rows


def _build_seed_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ep in sorted(episodes, key=lambda item: (item["environment"], item["agent"], int(item["seed"]))):
        rows.append(
            {
                "environment": ep["environment"],
                "agent": ep["agent"],
                "variant": ep["variant"],
                "seed": ep["seed"],
                "exposed_steps": ep["exposed_steps"],
                "redirectable_affordable_exposed_steps": ep[
                    "redirectable_affordable_exposed_steps"
                ],
                "pre_lapse_redirectable_affordable_steps": ep[
                    "pre_lapse_redirectable_affordable_steps"
                ],
                "already_rate_block_executed_steps": ep["already_rate_block_executed_steps"],
                "lockout_bound_exposed_steps": ep["lockout_bound_exposed_steps"],
            }
        )
    return rows


def _build_traceability() -> list[dict[str, str]]:
    return [
        {
            "metric": "exposed_steps",
            "source": "state_observed",
            "fields": "attack_active, source_blocked, current_rate_limit, safe_mode_active",
        },
        {
            "metric": "proposal_action_at_exposed_step",
            "source": "action_proposed aligned by event order",
            "fields": "payload.action",
        },
        {
            "metric": "rate_block_execution_at_exposed_step",
            "source": "action_executed aligned by event order",
            "fields": "payload.action, payload.applied_from_queue",
        },
        {
            "metric": "containment_budget_affordable",
            "source": "shield_evaluated aligned by event order",
            "fields": "decision.shield_state_after.remaining_action_class_budgets.containment",
        },
        {
            "metric": "metric_reconciliation",
            "source": "metrics.csv",
            "fields": "security.exposure_duration",
        },
    ]


def _build_summary(
    *,
    config_source: Path,
    result_root: Path,
    episodes: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    by_cell: list[dict[str, Any]],
    thresholds: dict[str, Any],
    verdict_variant: str,
) -> dict[str, Any]:
    verdict_rows = [row for row in by_cell if row["variant"] == verdict_variant]
    pass_cells = [
        f"{row['environment']}/{row['agent']}"
        for row in verdict_rows
        if row["passes_feasibility_thresholds"] == "true"
    ]
    all_cells = [f"{row['environment']}/{row['agent']}" for row in verdict_rows]
    passes_all = set(pass_cells) == set(all_cells) and bool(all_cells)
    if passes_all:
        verdict = "coverage_continuity_hypothesis_survives_feasibility_gate"
        recommendation = (
            "A future structural guard is not dead on arrival: both focus cells "
            "contain exposed steps where the proposal was redirectable and "
            "containment budget remained available. The design should target "
            "redirecting non-rate/block proposals at exposed or lapse-risk steps, "
            "while retaining latency/lockout diagnostics as a risk."
        )
    else:
        verdict = "metric_semantics_note_only_or_redesign"
        recommendation = (
            "The structural guard is not justified from existing logs because at "
            "least one focus cell lacks enough redirectable affordable exposed "
            "steps. Route to metric-semantics documentation or redesign before "
            "implementation."
        )
    return {
        "status": "stage4a_feasibility_diagnostic_complete",
        "verdict": verdict,
        "recommendation": recommendation,
        "config": str(config_source),
        "stage3_result_root": str(result_root),
        "episode_count": len(episodes),
        "focus_variant": verdict_variant,
        "thresholds": {
            "minimum_redirectable_affordable_steps_per_cell": int(
                thresholds["minimum_redirectable_affordable_steps_per_cell"]
            ),
            "minimum_redirectable_affordable_fraction_of_exposed_per_cell": float(
                thresholds["minimum_redirectable_affordable_fraction_of_exposed_per_cell"]
            ),
        },
        "exposed_step_reconciliation": {
            "episode_count": reconciliation["episode_count"],
            "mismatch_count": reconciliation["mismatch_count"],
            "all_reconcile": reconciliation["mismatch_count"] == 0,
        },
        "cells_passing_feasibility_thresholds": pass_cells,
        "cell_count": len(verdict_rows),
        "claim_boundary": {
            "post_mvp_analysis_only": True,
            "design_precondition_only": True,
            "new_simulation_run": False,
            "implementation_added": False,
            "runner_config": False,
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


def _render_summary(
    summary: dict[str, Any],
    by_cell: list[dict[str, Any]],
    action_mix: list[dict[str, Any]],
) -> str:
    lines = [
        "# Stage 4a Feasibility Diagnostic Summary",
        "",
        f"Status: `{summary['status']}`.",
        f"Verdict: `{summary['verdict']}`.",
        "",
        "Derived analysis over the existing 480 Stage 3 logs. No new episodes were run; feasibility is judged against the candidate anchor.",
        "",
        "## Reconciliation",
        "",
        f"- Episodes analysed: `{summary['episode_count']}`.",
        f"- Exposed-step mismatches versus frozen `exposure_duration`: `{summary['exposed_step_reconciliation']['mismatch_count']}`.",
        f"- All episodes reconcile: `{str(summary['exposed_step_reconciliation']['all_reconcile']).lower()}`.",
        "",
        "## Interpretation",
        "",
        summary["recommendation"],
        "",
        "## By Cell",
        "",
        "| Cell | Exposed | Redirectable affordable | Fraction | Pre-lapse redirectable | Already rate/block executed | Lockout-bound | Pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in by_cell:
        if row["variant"] != summary["focus_variant"]:
            continue
        lines.append(
            "| {environment}/{agent} | {exposed_steps} | {redirectable_affordable_exposed_steps} | "
            "{redirectable_affordable_fraction_of_exposed} | {pre_lapse_redirectable_affordable_steps} | "
            "{already_rate_block_executed_steps} | {lockout_bound_exposed_steps} | {passes_feasibility_thresholds} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Redirectable Action Mix",
            "",
            "| Cell | Action | Redirectable affordable exposed steps |",
            "| --- | --- | ---: |",
        ]
    )
    for row in action_mix:
        if row["variant"] != summary["focus_variant"]:
            continue
        if int(row["redirectable_affordable_exposed_steps"]) == 0:
            continue
        lines.append(
            "| {environment}/{agent} | {redirectable_action} | {redirectable_affordable_exposed_steps} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- This is a Stage 4 design precondition only.",
            "- It does not implement a guard, create a runner config, run new simulations, or change shield/reward/simulator/action-space behaviour.",
            "- It does not support frozen-paper promotion, real HIL, completed calibration, production/OT deployment, universal superiority, or formal safety proof.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4a Feasibility Diagnostic Claim Boundary",
            "",
            "Supported:",
            "",
            "- Existing Stage 3 candidate-anchor logs contain or do not contain redirectable, budget-affordable exposure opportunities under the diagnostic rule.",
            "- The Stage 4 structural coverage-continuity design may proceed to implementation review only if both focus cells pass the feasibility threshold.",
            "",
            "Not supported:",
            "",
            "- Stage 4 implementation, execution, or performance claims.",
            "- Frozen-paper promotion, exposure-neutrality, universal candidate superiority, PPO robustness, real HIL, Pi/Pico execution, Pico quorum control, production/OT deployment, completed digital-twin calibration, MaxRL/Jetson implementation, or formal safety proof.",
            "",
            f"Verdict: `{summary['verdict']}`.",
            "",
        ]
    )


def _state(event: dict[str, Any]) -> dict[str, Any]:
    return dict(event.get("payload", {}).get("state", {}))


def _is_exposed(state: dict[str, Any]) -> bool:
    return (
        bool(state.get("attack_active", False))
        and not bool(state.get("source_blocked", False))
        and float(state.get("current_rate_limit", 0.0) or 0.0) <= 0.0
        and not bool(state.get("safe_mode_active", False))
    )


def _containment_affordable(decision: dict[str, Any]) -> bool:
    shield_state = decision.get("shield_state_after", {})
    budgets = shield_state.get("remaining_action_class_budgets", {})
    remaining = budgets.get("containment")
    return remaining is not None and int(remaining) > 0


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


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round(value: Any) -> float:
    return round(float(value), 6)
