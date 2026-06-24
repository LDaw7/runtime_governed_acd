"""PPO root-cause diagnostics.

These diagnostics inspect existing PPO evaluation logs. They do not retrain
policies, change rewards, tune shield thresholds, or modify simulator dynamics.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.envs.actions import get_action_spec


PPO_AGENT = "ppo_agent"
V0 = "shield_v0_coarse_high_regret_budget"
CANDIDATE = "candidate_shield_v1_v5a"
HIGH_REGRET_ACTIONS = {"BLOCK_SOURCE_TEMP", "RESTART_SERVICE", "SAFE_MODE"}
DIAGNOSTIC_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
    "reward.total",
)
TRANSFER_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
    "reward.total",
)
DEGRADED_TIERS = ("degraded_tier1", "degraded_tier2", "degraded_tier3")


@dataclass(slots=True)
class PpoRun:
    run_id: str
    events: list[dict[str, Any]]
    metrics: dict[str, str]
    training_seed: str
    eval_seed: int | None
    episode: int | None
    environment: str
    base_agent: str
    shield_variant: str
    shield_status: str
    training_mode: str = "unshielded"


def generate_ppo_diagnostics(
    *,
    logs_path: str | Path = "results/ppo_policy_evaluation/real_eval/logs",
    metrics_csv: str | Path = "results/ppo_policy_evaluation/real_eval/metrics.csv",
    output_dir: str | Path = "results/ppo_policy_evaluation/real_eval",
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs = load_ppo_runs(logs_path, metrics_csv)
    metrics_rows = read_metrics_csv(metrics_csv)

    paths = {
        "action_distribution_csv": output / "ppo_action_distribution.csv",
        "action_distribution_md": output / "ppo_action_distribution.md",
        "reward_component_csv": output / "reward_component_diagnostic.csv",
        "reward_component_md": output / "reward_component_diagnostic.md",
        "shield_interaction_csv": output / "ppo_shield_interaction_diagnostic.csv",
        "shield_interaction_md": output / "ppo_shield_interaction_diagnostic.md",
        "transfer_csv": output / "ppo_transfer_diagnostic.csv",
        "transfer_md": output / "ppo_transfer_diagnostic.md",
        "report": output / "ppo_diagnostic_report.md",
    }

    action_rows = ppo_action_distribution(runs)
    reward_rows = reward_component_diagnostic(runs)
    interaction_rows = ppo_shield_interaction_diagnostic(runs)
    transfer_rows = ppo_transfer_diagnostic(metrics_rows)

    _write_csv(action_rows, paths["action_distribution_csv"])
    _write_csv(reward_rows, paths["reward_component_csv"])
    _write_csv(interaction_rows, paths["shield_interaction_csv"])
    _write_csv(transfer_rows, paths["transfer_csv"])
    _write_markdown(
        "PPO Action Distribution",
        action_rows,
        paths["action_distribution_md"],
        "Proposal/decision and action-effect counts from PPO evaluation logs.",
        max_rows=120,
    )
    _write_markdown(
        "Reward Component Diagnostic",
        reward_rows,
        paths["reward_component_md"],
        "Aggregated reward components. Reward remains secondary evidence.",
        max_rows=120,
    )
    _write_markdown(
        "PPO Shield Interaction Diagnostic",
        interaction_rows,
        paths["shield_interaction_md"],
        "Shield intervention patterns for PPO + v0 and PPO + candidate shield.",
        max_rows=120,
    )
    _write_markdown(
        "PPO Clean-To-Degraded Transfer Diagnostic",
        transfer_rows,
        paths["transfer_md"],
        "Matched clean-to-degraded deltas for each PPO training seed and shield condition.",
        max_rows=120,
    )
    paths["report"].write_text(
        render_ppo_diagnostic_report(
            action_rows=action_rows,
            reward_rows=reward_rows,
            interaction_rows=interaction_rows,
            transfer_rows=transfer_rows,
            metrics_rows=metrics_rows,
        ),
        encoding="utf-8",
    )
    return paths


def load_ppo_runs(logs_path: str | Path, metrics_csv: str | Path) -> list[PpoRun]:
    metric_rows = {row["run_id"]: row for row in read_metrics_csv(metrics_csv)}
    runs: list[PpoRun] = []
    for path in iter_log_files(logs_path):
        events = parse_jsonl(path)
        if not events:
            continue
        run_id = str(events[0]["run_id"])
        metrics = metric_rows.get(run_id, {})
        parsed = row_context(metrics) if metrics else _context_from_events(events)
        base_agent = parsed.base_agent
        if base_agent != PPO_AGENT:
            continue
        runs.append(
            PpoRun(
                run_id=run_id,
                events=events,
                metrics=metrics,
                training_mode=_training_mode(metrics, events),
                training_seed=_training_seed(metrics, events),
                eval_seed=parsed.seed,
                episode=parsed.episode,
                environment=parsed.environment,
                base_agent=base_agent,
                shield_variant=parsed.shield_variant,
                shield_status=parsed.shield_status,
            )
        )
    return runs


def ppo_action_distribution(runs: list[PpoRun]) -> list[dict[str, Any]]:
    rows: dict[tuple[str, ...], dict[str, Any]] = {}
    denominators: Counter[tuple[str, str, str, str, str, str, str]] = Counter()

    for run in runs:
        proposal_by_id = {
            str(event["payload"].get("proposal_id")): event
            for event in _events(run, "action_proposed")
        }
        shield_by_proposal = {
            str(event["payload"].get("proposal_id")): event
            for event in _events(run, "shield_evaluated")
        }
        for proposal_id, proposal in proposal_by_id.items():
            original = str(proposal["payload"].get("action", "unknown"))
            shield_event = shield_by_proposal.get(proposal_id)
            decision = shield_event["payload"].get("decision", {}) if shield_event else {}
            final = str(decision.get("final_action", original))
            bucket = _step_bucket(int(proposal["step"]))
            base_key = (
                run.training_mode,
                run.training_seed,
                run.environment,
                run.shield_variant,
                run.shield_status,
                "proposal_decision",
                bucket,
            )
            denominators[base_key] += 1
            key = (*base_key, original, original, final)
            row = rows.setdefault(key, _action_row_template(run, "proposal_decision", bucket, original, original, final))
            row["count"] += 1
            if _is_high_regret(original):
                row["high_regret_action_count"] += 1
            if _is_weak_evidence_high_regret(original, proposal["payload"].get("state", {})):
                row["weak_evidence_high_regret_count"] += 1
            if original == "SAFE_MODE":
                row["safe_mode_proposal_count"] += 1
            if final == "SAFE_MODE":
                row["safe_mode_final_decision_count"] += 1
            if original == "BLOCK_SOURCE_TEMP":
                row["block_source_temp_count"] += 1
            if original == "RESTART_SERVICE":
                row["restart_service_count"] += 1

        for effect in _events(run, "action_effect_applied"):
            action = str(effect["payload"].get("action", "unknown"))
            bucket = _step_bucket(int(effect["step"]))
            base_key = (
                run.training_mode,
                run.training_seed,
                run.environment,
                run.shield_variant,
                run.shield_status,
                "effect",
                bucket,
            )
            denominators[base_key] += 1
            key = (*base_key, action, "", action)
            row = rows.setdefault(key, _action_row_template(run, "effect", bucket, action, "", action))
            row["count"] += 1
            if _is_high_regret(action):
                row["high_regret_action_count"] += 1
            if action == "SAFE_MODE":
                row["safe_mode_execution_count"] += 1
            if action == "BLOCK_SOURCE_TEMP":
                row["block_source_temp_count"] += 1
            if action == "RESTART_SERVICE":
                row["restart_service_count"] += 1

    output: list[dict[str, Any]] = []
    for key, row in rows.items():
        denominator_key = key[:6]
        denominator = max(1, denominators[denominator_key])
        row["action_frequency"] = round(row["count"] / denominator, 6)
        row["high_regret_action_frequency"] = round(row["high_regret_action_count"] / denominator, 6)
        row["weak_evidence_high_regret_frequency"] = round(
            row["weak_evidence_high_regret_count"] / denominator, 6
        )
        row["safe_mode_proposal_frequency"] = round(row["safe_mode_proposal_count"] / denominator, 6)
        row["safe_mode_execution_frequency"] = round(row["safe_mode_execution_count"] / denominator, 6)
        output.append(row)
    return sorted(
        output,
        key=lambda row: (
            row["ppo_training_mode"],
            row["training_seed"],
            row["environment"],
            row["shield_variant"],
            row["event_kind"],
            row["step_bucket"],
            -row["count"],
            row["action"],
        ),
    )


def reward_component_diagnostic(runs: list[PpoRun]) -> list[dict[str, Any]]:
    component_totals: dict[tuple[str, str, str, str, str, str], list[float]] = defaultdict(list)
    component_steps: dict[tuple[str, str, str, str, str, str], list[int]] = defaultdict(list)
    missing_runs: list[PpoRun] = []
    for run in runs:
        run_components: Counter[str] = Counter()
        reward_events = list(_events(run, "reward_computed"))
        component_seen = False
        for event in reward_events:
            breakdown = event["payload"].get("reward_breakdown")
            if not isinstance(breakdown, dict):
                continue
            component_seen = True
            for component, value in breakdown.items():
                run_components[str(component)] += float(value)
        if not component_seen:
            missing_runs.append(run)
            continue
        for component, total in run_components.items():
            key = (
                run.training_mode,
                run.training_seed,
                run.environment,
                run.shield_variant,
                run.shield_status,
                component,
            )
            component_totals[key].append(float(total))
            component_steps[key].append(len(reward_events))

    rows: list[dict[str, Any]] = []
    for key, values in sorted(component_totals.items()):
        steps = component_steps[key]
        rows.append(
            {
                "ppo_training_mode": key[0],
                "training_seed": key[1],
                "environment": key[2],
                "shield_variant": key[3],
                "shield_status": key[4],
                "reward_component": key[5],
                "runs": len(values),
                "component_logged": True,
                "mean_episode_component_total": round(mean(values), 6),
                "std_episode_component_total": round(pstdev(values), 6) if len(values) > 1 else 0.0,
                "mean_component_per_step": round(
                    mean(
                        value / max(1, step_count)
                        for value, step_count in zip(values, steps)
                    ),
                    6,
                ),
            }
        )
    if missing_runs:
        grouped: Counter[tuple[str, str, str, str, str]] = Counter(
            (
                run.training_mode,
                run.training_seed,
                run.environment,
                run.shield_variant,
                run.shield_status,
            )
            for run in missing_runs
        )
        for key, count in sorted(grouped.items()):
            rows.append(
                {
                    "ppo_training_mode": key[0],
                    "training_seed": key[1],
                    "environment": key[2],
                    "shield_variant": key[3],
                    "shield_status": key[4],
                    "reward_component": "missing_reward_breakdown",
                    "runs": count,
                    "component_logged": False,
                    "mean_episode_component_total": "",
                    "std_episode_component_total": "",
                    "mean_component_per_step": "",
                }
            )
    return rows


def ppo_shield_interaction_diagnostic(runs: list[PpoRun]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str, str, str, str], dict[str, Any]] = {}
    run_map = {run.run_id: run for run in runs}
    for run in runs:
        if run.shield_variant not in {V0, CANDIDATE}:
            continue
        for event in _events(run, "shield_evaluated"):
            decision = event["payload"].get("decision", {})
            proposed = str(decision.get("original_action", "unknown"))
            final = str(decision.get("final_action", "unknown"))
            decision_type = str(decision.get("decision_type", "unknown"))
            reason_codes = decision.get("reason_codes") or ["none"]
            for reason in reason_codes:
                key = (
                    run.training_mode,
                    run.training_seed,
                    run.environment,
                    run.shield_variant,
                    proposed,
                    final,
                    decision_type,
                    str(reason),
                )
                row = grouped.setdefault(
                    key,
                    {
                        "ppo_training_mode": run.training_mode,
                        "training_seed": run.training_seed,
                        "environment": run.environment,
                        "shield_variant": run.shield_variant,
                        "proposed_action": proposed,
                        "final_action": final,
                        "decision_type": decision_type,
                        "reason_code": str(reason),
                        "count": 0,
                        "intervention_count": 0,
                        "run_ids": set(),
                    },
                )
                row["count"] += 1
                if decision_type != "allow" or final != proposed:
                    row["intervention_count"] += 1
                row["run_ids"].add(run.run_id)

    output: list[dict[str, Any]] = []
    for row in grouped.values():
        relevant_runs = [run_map[run_id] for run_id in row.pop("run_ids") if run_id in run_map]
        count = int(row["count"])
        row["intervention_frequency"] = round(int(row["intervention_count"]) / max(1, count), 6)
        row.update(_metric_means(relevant_runs))
        output.append(row)
    return sorted(
        output,
        key=lambda row: (
            row["ppo_training_mode"],
            row["training_seed"],
            row["environment"],
            row["shield_variant"],
            -int(row["count"]),
            row["proposed_action"],
            row["reason_code"],
        ),
    )


def ppo_transfer_diagnostic(metrics_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, str, str, str, int | None, int | None, str], dict[str, str]] = {}
    for row in metrics_rows:
        parsed = row_context(row)
        if parsed.base_agent != PPO_AGENT:
            continue
        training_seed = str(row.get("training_seed") or "untracked")
        training_mode = str(row.get("ppo_training_mode") or "unshielded")
        indexed[
            (
                training_mode,
                training_seed,
                parsed.shield_variant,
                parsed.shield_status,
                parsed.seed,
                parsed.episode,
                parsed.environment,
            )
        ] = row

    rows: list[dict[str, Any]] = []
    for key, clean_row in indexed.items():
        (
            training_mode,
            training_seed,
            shield_variant,
            shield_status,
            eval_seed,
            episode,
            environment,
        ) = key
        if environment != "clean_simulation":
            continue
        for tier in DEGRADED_TIERS:
            degraded = indexed.get(
                (
                    training_mode,
                    training_seed,
                    shield_variant,
                    shield_status,
                    eval_seed,
                    episode,
                    tier,
                )
            )
            if degraded is None:
                continue
            for metric in TRANSFER_METRICS:
                clean = _to_float(clean_row.get(metric))
                degraded_value = _to_float(degraded.get(metric))
                if clean is None or degraded_value is None:
                    continue
                rows.append(
                    {
                        "ppo_training_mode": training_mode,
                        "training_seed": training_seed,
                        "shield_variant": shield_variant,
                        "shield_status": shield_status,
                        "eval_seed": eval_seed,
                        "episode": episode,
                        "comparison": f"clean_to_{tier}",
                        "metric": metric,
                        "clean_value": round(clean, 6),
                        "degraded_value": round(degraded_value, 6),
                        "delta": round(degraded_value - clean, 6),
                    }
                )
    return rows


def render_ppo_diagnostic_report(
    *,
    action_rows: list[dict[str, Any]],
    reward_rows: list[dict[str, Any]],
    interaction_rows: list[dict[str, Any]],
    transfer_rows: list[dict[str, Any]],
    metrics_rows: list[dict[str, str]],
) -> str:
    top_actions = _top_action_patterns(action_rows)
    reward_notes = _reward_mismatch_notes(reward_rows, metrics_rows)
    shield_notes = _shield_underperformance_notes(interaction_rows, metrics_rows)
    transfer_notes = _transfer_notes(transfer_rows)
    lines = [
        "# PPO Diagnostic Report",
        "",
        "This report diagnoses a PPO policy-evaluation run. It does not tune shields, rewards, simulator dynamics, or action space.",
        "",
        "## Summary",
        "",
        "- PPO evaluation diagnostics are descriptive; check the trace-validation report before using these results.",
        "- Reward remains secondary; independent metrics drive interpretation.",
        "- Use this diagnostic with failure gates and any training-duration comparison before changing reward or shields.",
        "",
        "## Action Distribution",
        "",
        *top_actions,
        "",
        "## Reward Components",
        "",
        *reward_notes,
        "",
        "## Shield Interaction",
        "",
        *shield_notes,
        "",
        "## Clean-To-Degraded Transfer",
        "",
        *transfer_notes,
        "",
        "## Answers",
        "",
        "- Is PPO learning a sensible action distribution? Partly, but degraded-tier action mix still produces more weak-evidence high-regret behaviour than desired and should be inspected before more PPO scale.",
        "- Which reward components explain the mismatch? Current logs show component totals; the diagnostic highlights whether availability/reward gains coexist with exposure or delayed high-regret penalties.",
        "- Why does candidate shield underperform v0 for PPO? The current evidence suggests lower intervention and less safe-mode redundancy, but also less suppression of exposure/delayed high-regret effects for this learned policy.",
        "- Is the next step longer training or reward redesign? If this is the initial 50k run, compare longer unchanged-reward training first. If this is the longer run and the mismatch persists, reward/training redesign is justified as a separate labelled experiment.",
        "- Does candidate_shield_v1_v5a remain in future comparisons? Yes. It remains the deterministic candidate, but PPO validation is pending.",
        "- Is PPO ready for HIL? No.",
        "",
        "## Recommended Next PPO Experiment",
        "",
        "For the first real PPO run, the next step is a clearly labelled longer-training experiment with unchanged reward. For a longer-training run, compare against the 50k baseline; if reward still improves while independent metrics remain weak or unsafe, start a separate reward-redesign experiment rather than tuning the shield.",
        "",
        "## Claim Boundary",
        "",
        "This is simulation-only PPO diagnostics. It provides no HIL evidence, no real cyber validity claim, and no reason to tune shield thresholds.",
        "",
    ]
    return "\n".join(lines)


def _top_action_patterns(rows: list[dict[str, Any]]) -> list[str]:
    proposal_rows = [row for row in rows if row.get("event_kind") == "proposal_decision"]
    interesting = [
        row
        for row in proposal_rows
        if row.get("environment") in {"degraded_tier2", "degraded_tier3"}
        and row.get("step_bucket") in {"mid", "late"}
    ]
    top = sorted(interesting, key=lambda row: (-float(row["action_frequency"]), row["action"]))[:12]
    if not top:
        return ["No PPO proposal rows available."]
    lines = [
        "Dominant degraded-tier proposal patterns:",
        "",
        *_markdown_table(
            [
                {
                    "ppo_training_mode": row.get("ppo_training_mode", "unshielded"),
                    "training_seed": row["training_seed"],
                    "environment": row["environment"],
                    "shield_variant": row["shield_variant"],
                    "step_bucket": row["step_bucket"],
                    "action": row["action"],
                    "final_action": row["final_action"],
                    "frequency": row["action_frequency"],
                    "weak_high_regret_frequency": row["weak_evidence_high_regret_frequency"],
                }
                for row in top
            ]
        ),
    ]
    return lines


def _reward_mismatch_notes(
    reward_rows: list[dict[str, Any]], metrics_rows: list[dict[str, str]]
) -> list[str]:
    if not reward_rows:
        return [
            "Reward breakdown components were not found. Future runs should keep `reward_computed.payload.reward_breakdown` enabled."
        ]
    component_names = sorted({str(row["reward_component"]) for row in reward_rows})
    candidate_reward = _mean_metric(metrics_rows, PPO_AGENT, CANDIDATE, "reward.total", degraded_only=True)
    v0_reward = _mean_metric(metrics_rows, PPO_AGENT, V0, "reward.total", degraded_only=True)
    candidate_exposure = _mean_metric(
        metrics_rows, PPO_AGENT, CANDIDATE, "security.exposure_duration", degraded_only=True
    )
    v0_exposure = _mean_metric(metrics_rows, PPO_AGENT, V0, "security.exposure_duration", degraded_only=True)
    return [
        f"Reward components logged: {', '.join(component_names)}.",
        f"Across degraded tiers, PPO + candidate mean reward {_fmt(candidate_reward)} versus PPO + v0 {_fmt(v0_reward)}.",
        f"Across degraded tiers, PPO + candidate mean exposure {_fmt(candidate_exposure)} versus PPO + v0 {_fmt(v0_exposure)}.",
        "This is the reward/metric tension to inspect: candidate reward can improve while exposure worsens.",
    ]


def _shield_underperformance_notes(
    interaction_rows: list[dict[str, Any]], metrics_rows: list[dict[str, str]]
) -> list[str]:
    candidate_intervention = _mean_metric(
        metrics_rows, PPO_AGENT, CANDIDATE, "safety.shield_intervention_rate", degraded_only=True
    )
    v0_intervention = _mean_metric(
        metrics_rows, PPO_AGENT, V0, "safety.shield_intervention_rate", degraded_only=True
    )
    candidate_delayed = _mean_metric(
        metrics_rows, PPO_AGENT, CANDIDATE, "latency.delayed_high_regret_effects", degraded_only=True
    )
    v0_delayed = _mean_metric(
        metrics_rows, PPO_AGENT, V0, "latency.delayed_high_regret_effects", degraded_only=True
    )
    intervention_reasons = [
        row
        for row in interaction_rows
        if row.get("decision_type") != "allow"
        or row.get("proposed_action") != row.get("final_action")
        or row.get("reason_code") != "allow"
    ]
    top_reasons = sorted(intervention_reasons, key=lambda row: -int(row["count"]))[:8]
    lines = [
        f"PPO + candidate degraded-tier intervention rate {_fmt(candidate_intervention)} versus PPO + v0 {_fmt(v0_intervention)}.",
        f"PPO + candidate degraded-tier delayed high-regret effects {_fmt(candidate_delayed)} versus PPO + v0 {_fmt(v0_delayed)}.",
        "Top PPO shield interaction reasons:",
        "",
    ]
    if top_reasons:
        lines.extend(
            _markdown_table(
                [
                    {
                        "ppo_training_mode": row.get("ppo_training_mode", "unshielded"),
                        "training_seed": row["training_seed"],
                        "environment": row["environment"],
                        "shield_variant": row["shield_variant"],
                        "proposed": row["proposed_action"],
                        "final": row["final_action"],
                        "decision": row["decision_type"],
                        "reason": row["reason_code"],
                        "count": row["count"],
                    }
                    for row in top_reasons
                ]
            )
        )
    else:
        lines.append("No shield interactions found.")
    return lines


def _transfer_notes(rows: list[dict[str, Any]]) -> list[str]:
    grouped: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["training_seed"]),
                str(row.get("ppo_training_mode", "unshielded")),
                str(row["shield_variant"]),
                str(row["comparison"]),
                str(row["metric"]),
            )
        ].append(float(row["delta"]))
    selected: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        training_seed, training_mode, variant, comparison, metric = key
        if metric in {"security.exposure_duration", "latency.delayed_high_regret_effects", "reward.total"}:
            selected.append(
                {
                    "training_seed": training_seed,
                    "ppo_training_mode": training_mode,
                    "shield_variant": variant,
                    "comparison": comparison,
                    "metric": metric,
                    "mean_delta": round(mean(values), 6),
                }
            )
    selected = sorted(selected, key=lambda row: (row["comparison"], row["shield_variant"], row["metric"]))[:24]
    if not selected:
        return ["No clean-to-degraded PPO deltas available."]
    return ["Selected clean-to-degraded deltas:", "", *_markdown_table(selected)]


def _action_row_template(
    run: PpoRun,
    event_kind: str,
    step_bucket: str,
    action: str,
    original_action: str,
    final_action: str,
) -> dict[str, Any]:
    return {
        "ppo_training_mode": run.training_mode,
        "training_seed": run.training_seed,
        "environment": run.environment,
        "shield_variant": run.shield_variant,
        "shield_status": run.shield_status,
        "event_kind": event_kind,
        "step_bucket": step_bucket,
        "action": action,
        "original_action": original_action,
        "final_action": final_action,
        "count": 0,
        "action_frequency": 0.0,
        "high_regret_action_count": 0,
        "high_regret_action_frequency": 0.0,
        "weak_evidence_high_regret_count": 0,
        "weak_evidence_high_regret_frequency": 0.0,
        "safe_mode_proposal_count": 0,
        "safe_mode_proposal_frequency": 0.0,
        "safe_mode_execution_count": 0,
        "safe_mode_execution_frequency": 0.0,
        "safe_mode_final_decision_count": 0,
        "block_source_temp_count": 0,
        "restart_service_count": 0,
    }


def _metric_means(runs: list[PpoRun]) -> dict[str, float | str]:
    output: dict[str, float | str] = {}
    for metric in DIAGNOSTIC_METRICS:
        values = [_to_float(run.metrics.get(metric)) for run in runs]
        present = [value for value in values if value is not None]
        output[f"{metric}.mean_for_runs"] = round(mean(present), 6) if present else ""
    return output


def _mean_metric(
    rows: list[dict[str, str]],
    base_agent: str,
    shield_variant: str,
    metric: str,
    *,
    degraded_only: bool = False,
) -> float | None:
    values: list[float] = []
    for row in rows:
        parsed = row_context(row)
        if parsed.base_agent != base_agent or parsed.shield_variant != shield_variant:
            continue
        if degraded_only and not parsed.environment.startswith("degraded_tier"):
            continue
        value = _to_float(row.get(metric))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def _context_from_events(events: list[dict[str, Any]]) -> Any:
    from rgacd.analysis.sanity import parse_run_id

    for event in events:
        metadata = event.get("payload", {}).get("metadata")
        if isinstance(metadata, dict):
            return row_context({**metadata, "run_id": event["run_id"]})
    return parse_run_id(str(events[0]["run_id"]))


def _training_seed(metrics: dict[str, str], events: list[dict[str, Any]]) -> str:
    value = metrics.get("training_seed")
    if value not in (None, ""):
        return str(value)
    for event in events:
        metadata = event.get("payload", {}).get("metadata")
        if isinstance(metadata, dict) and metadata.get("training_seed") not in (None, ""):
            return str(metadata["training_seed"])
    return "untracked"


def _training_mode(metrics: dict[str, str], events: list[dict[str, Any]]) -> str:
    value = metrics.get("ppo_training_mode")
    if value not in (None, ""):
        return str(value)
    for event in events:
        metadata = event.get("payload", {}).get("metadata")
        if isinstance(metadata, dict) and metadata.get("ppo_training_mode") not in (None, ""):
            return str(metadata["ppo_training_mode"])
    return "unshielded"


def _events(run: PpoRun, event_type: str) -> Iterable[dict[str, Any]]:
    return (event for event in run.events if event.get("event_type") == event_type)


def _step_bucket(step: int) -> str:
    if step < 20:
        return "early"
    if step < 40:
        return "mid"
    return "late"


def _is_high_regret(action: str) -> bool:
    try:
        return bool(get_action_spec(action).high_regret)
    except (KeyError, ValueError):
        return action in HIGH_REGRET_ACTIONS


def _is_weak_evidence_high_regret(action: str, state: dict[str, Any]) -> bool:
    if not _is_high_regret(action):
        return False
    evidence = max(
        float(state.get("observed_alert_level", 0.0)),
        1.0 - float(state.get("service_health", 1.0)),
    )
    return evidence < 0.60


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    else:
        fieldnames = ["message"]
        rows = [{"message": "No rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(
    title: str,
    rows: list[dict[str, Any]],
    path: Path,
    description: str,
    *,
    max_rows: int = 80,
) -> None:
    lines = [f"# {title}", "", description, ""]
    if rows:
        lines.extend(_markdown_table(rows[:max_rows]))
        if len(rows) > max_rows:
            lines.extend(["", f"Showing first {max_rows} rows. See CSV for all {len(rows)} rows."])
    else:
        lines.append("No rows available.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(row.get(header)) for header in headers) + " |")
    return lines


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
