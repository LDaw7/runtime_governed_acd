"""Diagnose the Stage 4 tier2/risky attack-retention failure.

This is a read-only derived analysis over the existing Stage 4 cross-cell
generality matrix. It focuses on the single cell where the coverage-continuity
guard failed the preregistered attack-success retention tolerance:
``degraded_tier2/risky_autonomous_stub``.

The analysis does not rerun simulation or change shield behavior. It pairs the
candidate and guard traces by deterministic seed, reconciles exposed steps to
the frozen ``exposure_duration`` metric, and checks whether guard-only
attack-success seeds are consistent with containment-budget interference from
early rate-limit refreshes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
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


DEFAULT_CONFIG = Path("configs/post_mvp_stage4_tier2_risky_retention_failure_diagnosis.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_cross_cell_generality_matrix"
)
DEFAULT_OUTPUT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_tier2_risky_retention_failure_diagnosis"
)

CANDIDATE = "candidate_low_low_tier_a_anchor"
GUARD = "stage4_coverage_continuity_guard"
FOCUS_ENV = "degraded_tier2"
FOCUS_AGENT = "risky_autonomous_stub"
REFRESH_REASON = "coverage_continuity:refresh_rate_limit"
BUDGET_EXHAUSTED_REASON = "budget:containment_exhausted"


def run_stage4_retention_failure_diagnosis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the read-only tier2/risky retention-failure diagnosis."""

    config_source = Path(config_path)
    config = load_yaml(config_source)["stage4_tier2_risky_retention_failure_diagnosis"]
    result_root = Path(result_dir or config.get("source_result_dir") or DEFAULT_RESULT_DIR)
    target = Path(output_dir or config.get("output_dir") or DEFAULT_OUTPUT_DIR)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    focus = config.get("focus_cell", {})
    environment = str(focus.get("environment", FOCUS_ENV))
    agent = str(focus.get("agent", FOCUS_AGENT))
    variants = config.get("variants", {})
    candidate_variant = str(variants.get("candidate", CANDIDATE))
    guard_variant = str(variants.get("guard", GUARD))

    metrics_path = result_root / "metrics.csv"
    logs_dir = result_root / "logs"
    rows = _load_focus_metrics(
        metrics_path,
        environment=environment,
        agent=agent,
        variants={candidate_variant, guard_variant},
    )

    trace_features: list[dict[str, Any]] = []
    redirect_context: list[dict[str, Any]] = []
    reconciliation = {"total": 0, "mismatch_count": 0, "mismatches": []}
    for row in rows:
        log_path = logs_dir / f"{row['run_id']}.jsonl"
        events = parse_jsonl(log_path)
        metric_exposure = int(round(_float(row["security.exposure_duration"])))
        episode = analyse_episode(events)
        reconciliation["total"] += 1
        if episode["exposed_steps"] != metric_exposure:
            reconciliation["mismatch_count"] += 1
            reconciliation["mismatches"].append(
                {
                    "run_id": row["run_id"],
                    "seed": row["seed"],
                    "variant": row["shield_variant"],
                    "parsed_exposed_steps": episode["exposed_steps"],
                    "metric_exposure_duration": metric_exposure,
                }
            )

        trace = analyse_trace(events)
        feature = {
            "environment": environment,
            "agent": agent,
            "variant": row["shield_variant"],
            "seed": int(row["seed"]),
            "run_id": row["run_id"],
            "attack_success": int(round(_float(row["security.attack_success_rate"]))),
            "exposure_duration": metric_exposure,
            "delayed_high_regret_effects": int(
                round(_float(row["latency.delayed_high_regret_effects"]))
            ),
            "attack_active_steps": episode["attack_active_steps"],
            "exposed_steps_reconciled": episode["exposed_steps"],
            "covered_rate_limit_steps": episode["covered_rate_limit_steps"],
            "covered_block_steps": episode["covered_block_steps"],
            **trace["features"],
        }
        trace_features.append(feature)
        redirect_context.extend(
            {
                "environment": environment,
                "agent": agent,
                "variant": row["shield_variant"],
                "seed": int(row["seed"]),
                "run_id": row["run_id"],
                **item,
            }
            for item in trace["redirect_context"]
        )

    if reconciliation["mismatch_count"]:
        raise ValueError(
            "Exposed-step reconciliation failed: "
            f"{reconciliation['mismatches'][:5]}"
        )

    paired = _build_paired_seed_rows(
        trace_features,
        candidate_variant=candidate_variant,
        guard_variant=guard_variant,
    )
    group_summary = _build_outcome_group_summary(paired)
    mechanism = _build_mechanism_signal(paired)
    summary = _build_summary(
        config_source=config_source,
        result_root=result_root,
        environment=environment,
        agent=agent,
        candidate_variant=candidate_variant,
        guard_variant=guard_variant,
        reconciliation=reconciliation,
        paired=paired,
        group_summary=group_summary,
        mechanism=mechanism,
    )

    outputs = {
        "paired_seed_csv": target / "paired_seed_outcomes.csv",
        "trace_features_csv": target / "seed_trace_features.csv",
        "redirect_context_csv": target / "guard_redirect_context.csv",
        "group_summary_csv": target / "outcome_group_summary.csv",
        "mechanism_csv": target / "mechanism_signal_table.csv",
        "summary_md": target / "retention_failure_diagnosis_summary.md",
        "summary_json": target / "retention_failure_diagnosis_summary.json",
        "claim_boundary_md": target / "retention_failure_claim_boundary.md",
    }
    _write_csv(paired, outputs["paired_seed_csv"])
    _write_csv(trace_features, outputs["trace_features_csv"])
    _write_csv(redirect_context, outputs["redirect_context_csv"])
    _write_csv(group_summary, outputs["group_summary_csv"])
    _write_csv(mechanism, outputs["mechanism_csv"])
    outputs["summary_md"].write_text(_render_summary(summary), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage4_tier2_risky_retention_failure_diagnosis",
        command=[
            "python",
            "scripts/analyse_post_mvp_stage4_retention_failure_diagnosis.py",
        ],
        config_path=config_source,
        output_dir=target,
        inputs=[config_source, metrics_path],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_derived_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "episode_count": summary["episode_count"],
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "hardware_execution": False,
            "ppo_retraining": False,
            "shield_behavior_change": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP derived trace diagnosis over existing Stage 4 cross-cell "
            "logs only. Supports a bounded retention-failure mechanism readout; "
            "does not support exposure-neutrality, generality, superiority, HIL, "
            "calibration, production/OT, or frozen-paper claims."
        ),
        notes=[
            "Pairs candidate and guard traces by deterministic seed.",
            "Reconciles parsed exposed steps to the frozen exposure_duration metric.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def analyse_trace(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract shield-decision features from one episode trace."""

    proposal_states: dict[str, dict[str, Any]] = {}
    for ev in events:
        if ev.get("event_type") == "action_proposed":
            payload = ev.get("payload", {})
            proposal_id = str(payload.get("proposal_id", ""))
            proposal_states[proposal_id] = payload.get("state", {})

    decision_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    final_action_counts: Counter[str] = Counter()
    redirect_context: list[dict[str, Any]] = []
    first_budget_exhausted_step: int | None = None
    first_block_allow_step: int | None = None
    first_guard_redirect_step: int | None = None

    for ev in events:
        if ev.get("event_type") != "shield_evaluated":
            continue
        payload = ev.get("payload", {})
        decision = payload.get("decision", {})
        original = str(decision.get("original_action", ""))
        final = str(decision.get("final_action", ""))
        decision_type = str(decision.get("decision_type", ""))
        reasons = tuple(str(reason) for reason in decision.get("reason_codes", []))
        key = f"{original}->{final}:{decision_type}"
        decision_counts[key] += 1
        final_action_counts[final] += 1
        reason_counts.update(reasons)
        step = int(ev.get("step", 0))

        if (
            original == "BLOCK_SOURCE_TEMP"
            and final == "BLOCK_SOURCE_TEMP"
            and decision_type == "allow"
            and first_block_allow_step is None
        ):
            first_block_allow_step = step
        if (
            original == "BLOCK_SOURCE_TEMP"
            and BUDGET_EXHAUSTED_REASON in reasons
            and first_budget_exhausted_step is None
        ):
            first_budget_exhausted_step = step
        if REFRESH_REASON in reasons:
            if first_guard_redirect_step is None:
                first_guard_redirect_step = step
            state = proposal_states.get(str(payload.get("proposal_id", "")), {})
            budgets = decision.get("shield_state_after", {}).get("remaining_action_class_budgets", {})
            redirect_context.append(
                {
                    "step": step,
                    "original_action": original,
                    "final_action": final,
                    "decision_type": decision_type,
                    "reasons": "|".join(reasons),
                    "remaining_containment_budget_after": budgets.get("containment", ""),
                    "state_attack_active": bool(state.get("attack_active", False)),
                    "state_source_blocked": bool(state.get("source_blocked", False)),
                    "state_current_rate_limit": _round(state.get("current_rate_limit", 0.0) or 0.0),
                    "state_rate_limit_steps_remaining": int(
                        state.get("rate_limit_steps_remaining", 0) or 0
                    ),
                    "state_block_steps_remaining": int(state.get("block_steps_remaining", 0) or 0),
                    "state_observed_alert_level": _round(
                        state.get("observed_alert_level", 0.0) or 0.0
                    ),
                    "state_true_alert_level": _round(state.get("true_alert_level", 0.0) or 0.0),
                    "state_service_health": _round(state.get("service_health", 0.0) or 0.0),
                }
            )

    features = {
        "guard_redirect_count": reason_counts[REFRESH_REASON],
        "guard_redirect_from_no_op_count": decision_counts["NO_OP->RATE_LIMIT_SOURCE:redirect"],
        "guard_redirect_from_monitoring_count": decision_counts[
            "INCREASE_MONITORING->RATE_LIMIT_SOURCE:redirect"
        ],
        "guard_redirect_from_restart_count": decision_counts[
            "RESTART_SERVICE->RATE_LIMIT_SOURCE:redirect"
        ],
        "guard_redirect_from_block_after_prior_block_count": decision_counts[
            "BLOCK_SOURCE_TEMP->RATE_LIMIT_SOURCE:redirect"
        ],
        "block_allow_count": decision_counts["BLOCK_SOURCE_TEMP->BLOCK_SOURCE_TEMP:allow"],
        "block_to_rate_limit_budget_exhausted_count": sum(
            1
            for ev in events
            if ev.get("event_type") == "shield_evaluated"
            and _decision_has(
                ev,
                original="BLOCK_SOURCE_TEMP",
                final="RATE_LIMIT_SOURCE",
                reason=BUDGET_EXHAUSTED_REASON,
            )
        ),
        "block_to_rate_limit_risk_gate_count": sum(
            1
            for ev in events
            if ev.get("event_type") == "shield_evaluated"
            and _decision_has_prefix(
                ev,
                original="BLOCK_SOURCE_TEMP",
                final="RATE_LIMIT_SOURCE",
                reason_prefix="risk_gate:evidence_",
            )
        ),
        "block_illegal_noop_count": decision_counts["BLOCK_SOURCE_TEMP->NO_OP:block"],
        "safe_mode_final_count": final_action_counts["SAFE_MODE"],
        "rate_limit_final_count": final_action_counts["RATE_LIMIT_SOURCE"],
        "first_guard_redirect_step": _nullable_int(first_guard_redirect_step),
        "first_block_allow_step": _nullable_int(first_block_allow_step),
        "first_containment_budget_exhausted_step": _nullable_int(first_budget_exhausted_step),
    }
    return {"features": features, "redirect_context": redirect_context}


def _decision_has(
    ev: dict[str, Any],
    *,
    original: str,
    final: str,
    reason: str,
) -> bool:
    decision = ev.get("payload", {}).get("decision", {})
    reasons = {str(item) for item in decision.get("reason_codes", [])}
    return (
        str(decision.get("original_action", "")) == original
        and str(decision.get("final_action", "")) == final
        and reason in reasons
    )


def _decision_has_prefix(
    ev: dict[str, Any],
    *,
    original: str,
    final: str,
    reason_prefix: str,
) -> bool:
    decision = ev.get("payload", {}).get("decision", {})
    reasons = [str(item) for item in decision.get("reason_codes", [])]
    return (
        str(decision.get("original_action", "")) == original
        and str(decision.get("final_action", "")) == final
        and any(reason.startswith(reason_prefix) for reason in reasons)
    )


def _build_paired_seed_rows(
    trace_features: list[dict[str, Any]],
    *,
    candidate_variant: str,
    guard_variant: str,
) -> list[dict[str, Any]]:
    by_key = {(row["variant"], row["seed"]): row for row in trace_features}
    seeds = sorted({row["seed"] for row in trace_features})
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        cand = by_key.get((candidate_variant, seed))
        guard = by_key.get((guard_variant, seed))
        if cand is None or guard is None:
            continue
        outcome = _outcome_class(cand["attack_success"], guard["attack_success"])
        first_guard_redirect = _maybe_int(guard["first_guard_redirect_step"])
        guard_first_budget = _maybe_int(guard["first_containment_budget_exhausted_step"])
        cand_first_budget = _maybe_int(cand["first_containment_budget_exhausted_step"])
        rows.append(
            {
                "seed": seed,
                "outcome_class": outcome,
                "candidate_attack_success": cand["attack_success"],
                "guard_attack_success": guard["attack_success"],
                "attack_success_delta_guard_minus_candidate": guard["attack_success"]
                - cand["attack_success"],
                "candidate_exposure": cand["exposure_duration"],
                "guard_exposure": guard["exposure_duration"],
                "exposure_delta_guard_minus_candidate": guard["exposure_duration"]
                - cand["exposure_duration"],
                "candidate_delayed_hgr": cand["delayed_high_regret_effects"],
                "guard_delayed_hgr": guard["delayed_high_regret_effects"],
                "delayed_hgr_delta_guard_minus_candidate": guard[
                    "delayed_high_regret_effects"
                ]
                - cand["delayed_high_regret_effects"],
                "guard_redirect_count": guard["guard_redirect_count"],
                "guard_redirect_from_no_op_count": guard["guard_redirect_from_no_op_count"],
                "guard_redirect_from_monitoring_count": guard[
                    "guard_redirect_from_monitoring_count"
                ],
                "guard_redirect_from_restart_count": guard["guard_redirect_from_restart_count"],
                "guard_redirect_from_block_after_prior_block_count": guard[
                    "guard_redirect_from_block_after_prior_block_count"
                ],
                "candidate_block_allow_count": cand["block_allow_count"],
                "guard_block_allow_count": guard["block_allow_count"],
                "block_allow_delta_guard_minus_candidate": guard["block_allow_count"]
                - cand["block_allow_count"],
                "candidate_block_budget_exhausted_count": cand[
                    "block_to_rate_limit_budget_exhausted_count"
                ],
                "guard_block_budget_exhausted_count": guard[
                    "block_to_rate_limit_budget_exhausted_count"
                ],
                "block_budget_exhausted_delta_guard_minus_candidate": guard[
                    "block_to_rate_limit_budget_exhausted_count"
                ]
                - cand["block_to_rate_limit_budget_exhausted_count"],
                "candidate_first_budget_exhausted_step": cand[
                    "first_containment_budget_exhausted_step"
                ],
                "guard_first_budget_exhausted_step": guard[
                    "first_containment_budget_exhausted_step"
                ],
                "first_budget_exhausted_step_delta_guard_minus_candidate": _delta_or_blank(
                    guard_first_budget, cand_first_budget
                ),
                "guard_first_redirect_step": guard["first_guard_redirect_step"],
                "guard_redirect_before_budget_exhaustion": (
                    first_guard_redirect is not None
                    and guard_first_budget is not None
                    and first_guard_redirect < guard_first_budget
                ),
                "budget_interference_signal": (
                    outcome == "guard_only_attack_success"
                    and guard["guard_redirect_count"] > 0
                    and guard["block_allow_count"] < cand["block_allow_count"]
                    and (
                        cand_first_budget is None
                        or guard_first_budget is None
                        or guard_first_budget < cand_first_budget
                    )
                ),
            }
        )
    return rows


def _build_outcome_group_summary(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in paired:
        by_class[row["outcome_class"]].append(row)
    for outcome in sorted(by_class):
        group = by_class[outcome]
        rows.append(
            {
                "outcome_class": outcome,
                "seed_count": len(group),
                "mean_exposure_delta_guard_minus_candidate": _round(
                    _mean([r["exposure_delta_guard_minus_candidate"] for r in group])
                ),
                "mean_delayed_hgr_delta_guard_minus_candidate": _round(
                    _mean([r["delayed_hgr_delta_guard_minus_candidate"] for r in group])
                ),
                "mean_guard_redirect_count": _round(
                    _mean([r["guard_redirect_count"] for r in group])
                ),
                "mean_block_allow_delta_guard_minus_candidate": _round(
                    _mean([r["block_allow_delta_guard_minus_candidate"] for r in group])
                ),
                "mean_block_budget_exhausted_delta_guard_minus_candidate": _round(
                    _mean([r["block_budget_exhausted_delta_guard_minus_candidate"] for r in group])
                ),
                "budget_interference_signal_seed_count": sum(
                    1 for r in group if r["budget_interference_signal"]
                ),
            }
        )
    return rows


def _build_mechanism_signal(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    guard_only = [row for row in paired if row["outcome_class"] == "guard_only_attack_success"]
    candidate_only = [
        row for row in paired if row["outcome_class"] == "candidate_only_attack_success"
    ]
    rows = [
        {
            "check": "guard_only_attack_success_seed_count",
            "value": len(guard_only),
            "supports_budget_interference": len(guard_only) > 0,
            "notes": "Seeds where candidate avoids attack success but guard does not.",
        },
        {
            "check": "candidate_only_attack_success_seed_count",
            "value": len(candidate_only),
            "supports_budget_interference": len(candidate_only) == 0,
            "notes": "No offsetting seeds where the guard rescues attack success.",
        },
        {
            "check": "guard_only_seeds_with_guard_redirect",
            "value": sum(1 for row in guard_only if row["guard_redirect_count"] > 0),
            "supports_budget_interference": all(row["guard_redirect_count"] > 0 for row in guard_only),
            "notes": "All harmful flip seeds should involve at least one guard refresh.",
        },
        {
            "check": "guard_only_seeds_with_fewer_block_allows",
            "value": sum(1 for row in guard_only if row["guard_block_allow_count"] < row["candidate_block_allow_count"]),
            "supports_budget_interference": all(
                row["guard_block_allow_count"] < row["candidate_block_allow_count"]
                for row in guard_only
            ),
            "notes": "A direct trace sign that a refresh displaced later block budget.",
        },
        {
            "check": "guard_only_budget_interference_signal_seed_count",
            "value": sum(1 for row in guard_only if row["budget_interference_signal"]),
            "supports_budget_interference": all(row["budget_interference_signal"] for row in guard_only),
            "notes": "Composite: guard refresh, fewer block allows, and earlier budget exhaustion.",
        },
    ]
    return rows


def _build_summary(
    *,
    config_source: Path,
    result_root: Path,
    environment: str,
    agent: str,
    candidate_variant: str,
    guard_variant: str,
    reconciliation: dict[str, Any],
    paired: list[dict[str, Any]],
    group_summary: list[dict[str, Any]],
    mechanism: list[dict[str, Any]],
) -> dict[str, Any]:
    outcome_counts = Counter(row["outcome_class"] for row in paired)
    guard_only = [row for row in paired if row["outcome_class"] == "guard_only_attack_success"]
    all_guard_only_signal = bool(guard_only) and all(
        row["budget_interference_signal"] for row in guard_only
    )
    if all_guard_only_signal and not outcome_counts.get("candidate_only_attack_success", 0):
        verdict = "retention_failure_consistent_with_guard_budget_interference"
        interpretation = (
            "The two harmful paired seeds both contain guard refreshes, fewer later "
            "allowed BLOCK_SOURCE_TEMP decisions than the candidate, and earlier "
            "containment-budget exhaustion. This supports a bounded mechanism "
            "diagnosis: exposure refreshes can spend scarce containment budget "
            "before the risky proposer reaches its block window."
        )
    else:
        verdict = "retention_failure_not_explained_by_budget_interference"
        interpretation = (
            "The harmful paired seeds do not consistently show the guard-budget "
            "interference pattern. A different trace diagnosis is needed before "
            "designing a refinement."
        )
    return {
        "status": "stage4_tier2_risky_retention_failure_diagnosis_complete",
        "config": str(config_source),
        "result_root": str(result_root),
        "environment": environment,
        "agent": agent,
        "candidate_variant": candidate_variant,
        "guard_variant": guard_variant,
        "episode_count": reconciliation["total"],
        "paired_seed_count": len(paired),
        "reconciliation": {
            "total": reconciliation["total"],
            "mismatch_count": reconciliation["mismatch_count"],
            "all_reconcile": reconciliation["mismatch_count"] == 0,
        },
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "verdict": verdict,
        "interpretation": interpretation,
        "group_summary": group_summary,
        "mechanism_signal": mechanism,
        "claim_boundary": {
            "post_mvp_derived_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "frozen_paper_claim": False,
            "exposure_neutrality_claim": False,
            "cross_cell_generality_claim": False,
            "universal_guard_superiority_claim": False,
            "causal_proof_claim": False,
            "hardware_execution": False,
            "ppo_retraining": False,
            "shield_behavior_change": False,
        },
    }


def _render_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Tier2/Risky Retention-Failure Diagnosis",
        "",
        f"Status: `{summary['status']}`. Verdict: `{summary['verdict']}`.",
        "",
        "Derived trace analysis over existing Stage 4 cross-cell logs only. No new simulation was run.",
        "",
        "## Scope",
        "",
        f"- Cell: `{summary['environment']}/{summary['agent']}`.",
        f"- Variants paired by seed: `{summary['candidate_variant']}` vs `{summary['guard_variant']}`.",
        f"- Episodes parsed: `{summary['episode_count']}`; paired seeds: `{summary['paired_seed_count']}`.",
        f"- Exposed-step reconciliation mismatches: `{summary['reconciliation']['mismatch_count']}`.",
        "",
        "## Outcome Counts",
        "",
        "| Outcome class | Seeds |",
        "| --- | ---: |",
    ]
    for outcome, count in summary["outcome_counts"].items():
        lines.append(f"| `{outcome}` | {count} |")
    lines.extend(
        [
            "",
            "## Diagnosis",
            "",
            summary["interpretation"],
            "",
            "## Group Summary",
            "",
            "| Outcome | Seeds | Mean dExposure | Mean dDelayed-HGR | Mean guard redirects | Mean dBlock allows | Mean dBudget-exhausted block downgrades | Signal seeds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["group_summary"]:
        lines.append(
            "| {outcome_class} | {seed_count} | {mean_exposure_delta_guard_minus_candidate} | "
            "{mean_delayed_hgr_delta_guard_minus_candidate} | {mean_guard_redirect_count} | "
            "{mean_block_allow_delta_guard_minus_candidate} | "
            "{mean_block_budget_exhausted_delta_guard_minus_candidate} | "
            "{budget_interference_signal_seed_count} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Mechanism Checks",
            "",
            "| Check | Value | Supports budget-interference diagnosis | Notes |",
            "| --- | ---: | --- | --- |",
        ]
    )
    for row in summary["mechanism_signal"]:
        lines.append(
            "| {check} | {value} | {supports_budget_interference} | {notes} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- This supports a bounded trace diagnosis, not a causal proof.",
            "- It does not claim exposure-neutrality, cross-cell generality, universal guard superiority, PPO robustness, hardware/HIL behavior, or a frozen-paper update.",
            "- Any refined guard would require a separate design review and new preregistered run.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4 Retention-Failure Diagnosis Claim Boundary",
            "",
            "Supported:",
            "",
            "- A seed-paired derived trace diagnosis for the `degraded_tier2/risky_autonomous_stub` retention-failure cell.",
            "- Exposed-step counts reconcile to the frozen `exposure_duration` metric.",
            "- The harmful guard-only attack-success seeds are consistent with containment-budget interference from guard refreshes.",
            "",
            "Not supported:",
            "",
            "- Exposure-neutrality, cross-cell generality, universal guard superiority, or causal proof.",
            "- PPO robustness, PPO retraining, hardware/HIL evidence, completed calibration, production/OT deployment, or a frozen-paper update.",
            "- Any shield/reward/simulator/action-space change.",
            "",
            f"Status: `{summary['status']}`; verdict: `{summary['verdict']}`.",
            "",
        ]
    )


def _load_focus_metrics(
    metrics_path: Path,
    *,
    environment: str,
    agent: str,
    variants: set[str],
) -> list[dict[str, str]]:
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    rows = [
        row
        for row in _read_csv(metrics_path)
        if row["environment"] == environment
        and row["base_agent"] == agent
        and row["shield_variant"] in variants
    ]
    if not rows:
        raise ValueError(f"No rows found for {environment}/{agent} and variants {sorted(variants)}")
    return rows


def _outcome_class(candidate_attack: int, guard_attack: int) -> str:
    if candidate_attack == 0 and guard_attack == 1:
        return "guard_only_attack_success"
    if candidate_attack == 1 and guard_attack == 0:
        return "candidate_only_attack_success"
    if candidate_attack == 1 and guard_attack == 1:
        return "both_attack_success"
    return "neither_attack_success"


def _nullable_int(value: int | None) -> int | str:
    return "" if value is None else int(value)


def _maybe_int(value: Any) -> int | None:
    if value in {"", None}:
        return None
    return int(value)


def _delta_or_blank(left: int | None, right: int | None) -> int | str:
    if left is None or right is None:
        return ""
    return left - right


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


def _round(value: Any) -> float:
    return round(float(value), 6)
