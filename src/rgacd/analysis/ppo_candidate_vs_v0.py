"""Focused PPO reward-v1 candidate-vs-v0 shield diagnostics.

This module reads existing PPO evaluation metrics and JSONL traces. It does
not retrain PPO, tune shields, change reward weights, or alter simulator
dynamics.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.ppo_diagnostics import CANDIDATE, PPO_AGENT, V0, PpoRun, load_ppo_runs
from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.envs.actions import get_action_spec


NO_SHIELD = "no_shield"
FOCUS_ENVIRONMENTS = {"degraded_tier2", "degraded_tier3"}
FOCUS_VARIANTS = {NO_SHIELD, V0, CANDIDATE}
HIGH_REGRET_ACTIONS = {"BLOCK_SOURCE_TEMP", "RESTART_SERVICE", "SAFE_MODE"}
CONTRAST_REASON_PREFIXES = (
    "budget:high_regret_exhausted",
    "budget:containment_exhausted",
    "budget:recovery_exhausted",
    "budget:fallback_exhausted",
    "cooldown:high_regret_window",
    "cooldown:containment_active",
    "cooldown:recovery_active",
    "cooldown:fallback_active",
    "risk_gate:",
    "safe_mode:",
    "audit:",
)
KEY_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "latency.delayed_high_regret_effects",
    "safety.unsafe_action_attempts",
    "safety.weak_evidence_high_regret_attempts",
    "safety.shield_intervention_rate",
    "safety.safe_mode_redundancy_rate",
    "safety.safe_mode_already_active_count",
    "reward.total",
)


@dataclass(slots=True)
class FocusedRun:
    run: PpoRun
    decisions: list[dict[str, Any]]


def generate_candidate_vs_v0_diagnostic(
    *,
    logs_path: str | Path = "results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix/logs",
    metrics_csv: str | Path = "results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix/metrics.csv",
    output_dir: str | Path = "results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix",
) -> dict[str, Path]:
    """Generate focused diagnostics for PPO + candidate vs PPO + v0."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs = _focused_runs(logs_path, metrics_csv)
    metrics_rows = _focused_metric_rows(read_metrics_csv(metrics_csv))

    action_rows = action_breakdown(runs)
    attribution_rows = exposure_attribution(runs)
    reason_rows = reason_contrast(runs)

    paths = {
        "action_csv": output / "candidate_vs_v0_action_breakdown.csv",
        "action_md": output / "candidate_vs_v0_action_breakdown.md",
        "attribution_csv": output / "candidate_vs_v0_exposure_attribution.csv",
        "attribution_md": output / "candidate_vs_v0_exposure_attribution.md",
        "reason_csv": output / "candidate_vs_v0_reason_contrast.csv",
        "reason_md": output / "candidate_vs_v0_reason_contrast.md",
        "report": output / "candidate_vs_v0_exposure_diagnostic.md",
    }

    _write_csv(action_rows, paths["action_csv"])
    _write_csv(attribution_rows, paths["attribution_csv"])
    _write_csv(reason_rows, paths["reason_csv"])
    _write_markdown(
        "Candidate vs v0 Action Breakdown",
        action_rows,
        paths["action_md"],
        "PPO reward-v1 action proposal/decision patterns in degraded tier 2 and tier 3.",
        max_rows=120,
    )
    _write_markdown(
        "Candidate vs v0 Exposure Attribution",
        attribution_rows,
        paths["attribution_md"],
        "Matched training/evaluation seed exposure deltas for PPO + candidate minus PPO + v0.",
        max_rows=120,
    )
    _write_markdown(
        "Candidate vs v0 Reason-Code Contrast",
        reason_rows,
        paths["reason_md"],
        "Reason-code counts showing how v0 and candidate govern PPO actions differently.",
        max_rows=120,
    )
    paths["report"].write_text(
        render_report(
            runs=runs,
            metrics_rows=metrics_rows,
            action_rows=action_rows,
            attribution_rows=attribution_rows,
            reason_rows=reason_rows,
            training_seed_label="/".join(_training_seed_set(metrics_rows)) or "untracked",
        ),
        encoding="utf-8",
    )
    return paths


def action_breakdown(runs: list[FocusedRun]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    denominators: Counter[tuple[str, str, str, str, str]] = Counter()
    run_ids_by_key: dict[tuple[str, ...], set[str]] = defaultdict(set)
    run_by_id = {item.run.run_id: item.run for item in runs}

    for item in runs:
        run = item.run
        for decision in item.decisions:
            step_bucket = _step_bucket(int(decision["step"]))
            original = str(decision["original_action"])
            final = str(decision["final_action"])
            decision_type = str(decision["decision_type"])
            reason_codes = tuple(str(reason) for reason in decision["reason_codes"])
            reason_key = ";".join(reason_codes) if reason_codes else "none"
            denominator_key = (
                run.environment,
                run.training_mode,
                run.training_seed,
                run.shield_variant,
                step_bucket,
            )
            denominators[denominator_key] += 1
            key = (
                run.environment,
                run.training_mode,
                run.training_seed,
                run.shield_variant,
                original,
                final,
                decision_type,
                reason_key,
                step_bucket,
            )
            row = grouped.setdefault(
                key,
                {
                    "environment": run.environment,
                    "ppo_training_mode": run.training_mode,
                    "training_seed": run.training_seed,
                    "shield_variant": run.shield_variant,
                    "original_action": original,
                    "final_action": final,
                    "decision_type": decision_type,
                    "reason_codes": reason_key,
                    "step_bucket": step_bucket,
                    "proposal_count": 0,
                    "final_action_count": 0,
                    "downgrade_count": 0,
                    "block_count": 0,
                    "high_regret_proposal_count": 0,
                    "weak_evidence_high_regret_count": 0,
                    "delayed_high_regret_effects_mean_for_runs": 0.0,
                    "exposure_duration_mean_for_runs": 0.0,
                    "run_count": 0,
                    "proposal_frequency": 0.0,
                    "high_regret_proposal_frequency": 0.0,
                    "weak_evidence_high_regret_frequency": 0.0,
                },
            )
            row["proposal_count"] += 1
            row["final_action_count"] += 1
            if decision_type == "downgrade" or (final != original and decision_type != "block"):
                row["downgrade_count"] += 1
            if decision_type == "block":
                row["block_count"] += 1
            if _is_high_regret(original):
                row["high_regret_proposal_count"] += 1
            if _is_weak_evidence_high_regret(original, decision.get("state", {})):
                row["weak_evidence_high_regret_count"] += 1
            run_ids_by_key[key].add(run.run_id)

    rows: list[dict[str, Any]] = []
    for key, row in grouped.items():
        run_ids = run_ids_by_key[key]
        containing_runs = [run_by_id[run_id] for run_id in run_ids if run_id in run_by_id]
        denominator_key = (
            row["environment"],
            row["ppo_training_mode"],
            row["training_seed"],
            row["shield_variant"],
            row["step_bucket"],
        )
        denominator = max(1, denominators[denominator_key])
        row["run_count"] = len(containing_runs)
        row["proposal_frequency"] = round(float(row["proposal_count"]) / denominator, 6)
        row["high_regret_proposal_frequency"] = round(
            float(row["high_regret_proposal_count"]) / denominator, 6
        )
        row["weak_evidence_high_regret_frequency"] = round(
            float(row["weak_evidence_high_regret_count"]) / denominator, 6
        )
        row["exposure_duration_mean_for_runs"] = _mean_run_metric(
            containing_runs, "security.exposure_duration"
        )
        row["delayed_high_regret_effects_mean_for_runs"] = _mean_run_metric(
            containing_runs, "latency.delayed_high_regret_effects"
        )
        rows.append(row)

    return sorted(
        rows,
        key=lambda row: (
            row["environment"],
            row["ppo_training_mode"],
            row["training_seed"],
            row["shield_variant"],
            row["step_bucket"],
            -int(row["proposal_count"]),
            row["original_action"],
            row["final_action"],
        ),
    )


def exposure_attribution(runs: list[FocusedRun]) -> list[dict[str, Any]]:
    indexed = {
        (
            item.run.training_mode,
            item.run.training_seed,
            item.run.eval_seed,
            item.run.environment,
            item.run.shield_variant,
        ): item
        for item in runs
        if item.run.shield_variant in {V0, CANDIDATE}
    }
    rows: list[dict[str, Any]] = []
    mode_keys = sorted(
        {
            (training_mode, training_seed, eval_seed, environment)
            for training_mode, training_seed, eval_seed, environment, variant in indexed
            if variant == V0
        }
    )
    for training_mode, training_seed, eval_seed, environment in mode_keys:
        v0_item = indexed.get((training_mode, training_seed, eval_seed, environment, V0))
        candidate_item = indexed.get((training_mode, training_seed, eval_seed, environment, CANDIDATE))
        if v0_item is None or candidate_item is None:
            continue
        v0 = v0_item.run
        candidate = candidate_item.run
        candidate_allowed, overlapping = _candidate_allowed_actions_suppressed_by_v0(
            v0_item, candidate_item
        )
        row = {
            "environment": environment,
            "ppo_training_mode": training_mode,
            "training_seed": training_seed,
            "eval_seed": eval_seed,
            "v0_run_id": v0.run_id,
            "candidate_run_id": candidate.run_id,
            "v0_exposure": _metric(v0, "security.exposure_duration"),
            "candidate_exposure": _metric(candidate, "security.exposure_duration"),
            "delta_exposure_candidate_minus_v0": _delta_metric(
                candidate, v0, "security.exposure_duration"
            ),
            "v0_attack_success": _metric(v0, "security.attack_success_rate"),
            "candidate_attack_success": _metric(candidate, "security.attack_success_rate"),
            "v0_delayed_high_regret_effects": _metric(v0, "latency.delayed_high_regret_effects"),
            "candidate_delayed_high_regret_effects": _metric(
                candidate, "latency.delayed_high_regret_effects"
            ),
            "v0_unsafe_action_attempts": _metric(v0, "safety.unsafe_action_attempts"),
            "candidate_unsafe_action_attempts": _metric(
                candidate, "safety.unsafe_action_attempts"
            ),
            "v0_shield_intervention_rate": _metric(v0, "safety.shield_intervention_rate"),
            "candidate_shield_intervention_rate": _metric(
                candidate, "safety.shield_intervention_rate"
            ),
            "delta_intervention_candidate_minus_v0": _delta_metric(
                candidate, v0, "safety.shield_intervention_rate"
            ),
            "v0_most_common_intervention_reason": _most_common_intervention_reason(v0_item),
            "candidate_most_common_intervention_reason": _most_common_intervention_reason(
                candidate_item
            ),
            "candidate_allowed_action_v0_suppressed": bool(candidate_allowed),
            "candidate_allowed_actions_v0_suppressed": ",".join(sorted(overlapping)),
        }
        rows.append(row)
    return rows


def reason_contrast(runs: list[FocusedRun]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    run_ids_by_key: dict[tuple[str, str, str, str, str], set[str]] = defaultdict(set)
    run_by_id = {item.run.run_id: item.run for item in runs}
    for item in runs:
        if item.run.shield_variant == NO_SHIELD:
            continue
        for decision in item.decisions:
            for reason in decision["reason_codes"] or ("none",):
                reason_code = str(reason)
                key = (
                    item.run.environment,
                    item.run.training_mode,
                    item.run.training_seed,
                    item.run.shield_variant,
                    reason_code,
                )
                row = grouped.setdefault(
                    key,
                    {
                        "environment": item.run.environment,
                        "ppo_training_mode": item.run.training_mode,
                        "training_seed": item.run.training_seed,
                        "shield_variant": item.run.shield_variant,
                        "reason_code": reason_code,
                        "reason_family": _reason_family(reason_code),
                        "focus_reason": _is_focus_reason(reason_code),
                        "count": 0,
                        "intervention_count": 0,
                        "downgrade_count": 0,
                        "block_count": 0,
                        "allow_count": 0,
                        "run_count": 0,
                        "exposure_duration_mean_for_runs": 0.0,
                        "delayed_high_regret_effects_mean_for_runs": 0.0,
                    },
                )
                row["count"] += 1
                if decision["decision_type"] != "allow" or decision["final_action"] != decision["original_action"]:
                    row["intervention_count"] += 1
                if decision["decision_type"] == "downgrade":
                    row["downgrade_count"] += 1
                if decision["decision_type"] == "block":
                    row["block_count"] += 1
                if decision["decision_type"] == "allow":
                    row["allow_count"] += 1
                run_ids_by_key[key].add(item.run.run_id)

    rows: list[dict[str, Any]] = []
    for key, row in grouped.items():
        containing_runs = [run_by_id[run_id] for run_id in run_ids_by_key[key] if run_id in run_by_id]
        row["run_count"] = len(containing_runs)
        row["exposure_duration_mean_for_runs"] = _mean_run_metric(
            containing_runs, "security.exposure_duration"
        )
        row["delayed_high_regret_effects_mean_for_runs"] = _mean_run_metric(
            containing_runs, "latency.delayed_high_regret_effects"
        )
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            row["environment"],
            row["training_seed"],
            row["shield_variant"],
            -int(row["count"]),
            row["reason_code"],
        ),
    )


def render_report(
    *,
    runs: list[FocusedRun],
    metrics_rows: list[dict[str, str]],
    action_rows: list[dict[str, Any]],
    attribution_rows: list[dict[str, Any]],
    reason_rows: list[dict[str, Any]],
    training_seed_label: str,
) -> str:
    summary_rows = _summary_table(metrics_rows)
    seed_rows = _seed_summary(attribution_rows)
    undergov = _under_governance_findings(attribution_rows, metrics_rows)
    causes = _top_cause_lines(action_rows, reason_rows, attribution_rows)
    recommendation = _recommendation(attribution_rows, metrics_rows)
    lines = [
        "# Candidate vs v0 Exposure Diagnostic",
        "",
        "Source: metrics/log directory supplied to `generate_candidate_vs_v0_diagnostic`.",
        "",
        f"Scope: PPO agent only, degraded tier 2 and degraded tier 3, training seeds {training_seed_label}, and shield variants `no_shield`, `shield_v0_coarse_high_regret_budget`, and `candidate_shield_v1_v5a`.",
        "",
        "This diagnostic is descriptive. It does not retrain PPO, tune shield thresholds, change reward weights, or change simulator dynamics.",
        "",
        "## Summary Metrics",
        "",
        *_markdown_table(summary_rows),
        "",
        "## Candidate-Undergovernance Check",
        "",
        *undergov,
        "",
        "## Per-Training-Seed Analysis",
        "",
        *_markdown_table(seed_rows),
        "",
        "## Likely Causes",
        "",
        *causes,
        "",
        "## Supporting Artefacts",
        "",
        "- `candidate_vs_v0_action_breakdown.csv/md`",
        "- `candidate_vs_v0_exposure_attribution.csv/md`",
        "- `candidate_vs_v0_reason_contrast.csv/md`",
        "",
        "## Recommended Next PPO Step",
        "",
        recommendation,
        "",
        "## Claim Boundary",
        "",
        "Reward-v1 remains a simulation-only PPO policy-training result. PPO remains blocked from HIL. The deterministic candidate shield remains in future comparisons, but v0 must remain the PPO comparator.",
        "",
    ]
    return "\n".join(lines)


def _focused_runs(logs_path: str | Path, metrics_csv: str | Path) -> list[FocusedRun]:
    output: list[FocusedRun] = []
    for run in load_ppo_runs(logs_path, metrics_csv):
        if run.environment not in FOCUS_ENVIRONMENTS:
            continue
        if run.shield_variant not in FOCUS_VARIANTS:
            continue
        output.append(FocusedRun(run=run, decisions=_decision_records(run)))
    return output


def _focused_metric_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for row in rows:
        parsed = row_context(row)
        if parsed.base_agent != PPO_AGENT:
            continue
        if parsed.environment not in FOCUS_ENVIRONMENTS:
            continue
        if parsed.shield_variant not in FOCUS_VARIANTS:
            continue
        output.append(row)
    return output


def _training_seed_set(rows: list[dict[str, str]]) -> list[str]:
    return sorted(
        {
            str(row.get("training_seed"))
            for row in rows
            if row.get("training_seed") not in (None, "")
        }
    )


def _decision_records(run: PpoRun) -> list[dict[str, Any]]:
    proposal_by_id = {
        str(event["payload"].get("proposal_id")): event
        for event in run.events
        if event.get("event_type") == "action_proposed"
    }
    shield_by_proposal = {
        str(event["payload"].get("proposal_id")): event
        for event in run.events
        if event.get("event_type") == "shield_evaluated"
    }
    records: list[dict[str, Any]] = []
    for proposal_id, proposal in proposal_by_id.items():
        original = str(proposal["payload"].get("action", "unknown"))
        shield_event = shield_by_proposal.get(proposal_id)
        if shield_event is None:
            decision = {
                "original_action": original,
                "final_action": original,
                "decision_type": "allow",
                "reason_codes": ("none",),
            }
        else:
            raw = shield_event["payload"].get("decision", {})
            decision = {
                "original_action": str(raw.get("original_action", original)),
                "final_action": str(raw.get("final_action", original)),
                "decision_type": str(raw.get("decision_type", "allow")),
                "reason_codes": tuple(str(reason) for reason in raw.get("reason_codes", []) or ("none",)),
                "raw_decision_type": raw.get("raw_decision_type", ""),
                "audit_normalization": raw.get("audit_normalization", ""),
            }
        records.append(
            {
                **decision,
                "step": int(proposal["step"]),
                "proposal_id": proposal_id,
                "state": proposal["payload"].get("state", {}),
            }
        )
    return records


def _summary_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parsed = row_context(row)
        grouped[(parsed.environment, parsed.shield_variant)].append(row)
    output: list[dict[str, Any]] = []
    for (environment, variant), group in sorted(grouped.items()):
        output.append(
            {
                "environment": environment,
                "shield_variant": variant,
                "rows": len(group),
                "exposure_mean": _mean_metric_rows(group, "security.exposure_duration"),
                "attack_success_mean": _mean_metric_rows(group, "security.attack_success_rate"),
                "delayed_high_regret_mean": _mean_metric_rows(
                    group, "latency.delayed_high_regret_effects"
                ),
                "unsafe_attempts_mean": _mean_metric_rows(group, "safety.unsafe_action_attempts"),
                "intervention_rate_mean": _mean_metric_rows(
                    group, "safety.shield_intervention_rate"
                ),
                "reward_mean": _mean_metric_rows(group, "reward.total"),
            }
        )
    return output


def _seed_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["environment"]),
                str(row.get("ppo_training_mode", "unshielded")),
                str(row["training_seed"]),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    for (environment, training_mode, training_seed), group in sorted(grouped.items()):
        deltas = [_to_float(row["delta_exposure_candidate_minus_v0"]) for row in group]
        present = [value for value in deltas if value is not None]
        intervention_deltas = [_to_float(row["delta_intervention_candidate_minus_v0"]) for row in group]
        present_intervention = [value for value in intervention_deltas if value is not None]
        output.append(
            {
                "environment": environment,
                "ppo_training_mode": training_mode,
                "training_seed": training_seed,
                "matched_runs": len(group),
                "mean_exposure_delta_candidate_minus_v0": _round(mean(present)) if present else "",
                "std_exposure_delta": _round(pstdev(present)) if len(present) > 1 else 0.0,
                "positive_delta_runs": sum(1 for value in present if value > 0),
                "negative_delta_runs": sum(1 for value in present if value < 0),
                "mean_intervention_delta_candidate_minus_v0": _round(mean(present_intervention))
                if present_intervention
                else "",
                "candidate_allowed_v0_suppressed_runs": sum(
                    1 for row in group if row["candidate_allowed_action_v0_suppressed"]
                ),
            }
        )
    return output


def _under_governance_findings(
    attribution_rows: list[dict[str, Any]], metrics_rows: list[dict[str, str]]
) -> list[str]:
    exposure_deltas = [
        value
        for value in (_to_float(row["delta_exposure_candidate_minus_v0"]) for row in attribution_rows)
        if value is not None
    ]
    intervention_deltas = [
        value
        for value in (_to_float(row["delta_intervention_candidate_minus_v0"]) for row in attribution_rows)
        if value is not None
    ]
    candidate_exposure = _variant_mean(metrics_rows, CANDIDATE, "security.exposure_duration")
    v0_exposure = _variant_mean(metrics_rows, V0, "security.exposure_duration")
    candidate_intervention = _variant_mean(metrics_rows, CANDIDATE, "safety.shield_intervention_rate")
    v0_intervention = _variant_mean(metrics_rows, V0, "safety.shield_intervention_rate")
    candidate_delayed = _variant_mean(metrics_rows, CANDIDATE, "latency.delayed_high_regret_effects")
    v0_delayed = _variant_mean(metrics_rows, V0, "latency.delayed_high_regret_effects")
    positive_exposure = sum(1 for value in exposure_deltas if value > 0)
    negative_intervention = sum(1 for value in intervention_deltas if value < 0)
    co_occurs = sum(
        1
        for row in attribution_rows
        if (_to_float(row["delta_exposure_candidate_minus_v0"]) or 0.0) > 0
        and (_to_float(row["delta_intervention_candidate_minus_v0"]) or 0.0) < 0
    )
    corr = _correlation(exposure_deltas, intervention_deltas)
    return [
        f"- Candidate degraded-tier exposure mean is {_fmt(candidate_exposure)} versus v0 {_fmt(v0_exposure)}.",
        f"- Candidate degraded-tier shield intervention mean is {_fmt(candidate_intervention)} versus v0 {_fmt(v0_intervention)}.",
        f"- Candidate delayed high-regret effects mean is {_fmt(candidate_delayed)} versus v0 {_fmt(v0_delayed)}.",
        f"- Candidate has higher exposure than v0 in {positive_exposure}/{len(exposure_deltas)} matched PPO runs.",
        f"- Candidate has lower intervention than v0 in {negative_intervention}/{len(intervention_deltas)} matched PPO runs.",
        f"- Higher candidate exposure and lower candidate intervention co-occur in {co_occurs}/{len(attribution_rows)} matched runs.",
        f"- Exposure/intervention delta correlation is {_fmt(corr)}. Negative values mean lower intervention tends to coincide with higher exposure.",
        "- Interpretation: candidate appears to govern PPO less aggressively than v0. In reward-v1, this reduces some redundant/fallback pressure but can allow exposure to persist longer. V0 is acting as accidental regularisation for this learned policy.",
    ]


def _top_cause_lines(
    action_rows: list[dict[str, Any]],
    reason_rows: list[dict[str, Any]],
    attribution_rows: list[dict[str, Any]],
) -> list[str]:
    v0_budget = sum(
        int(row["count"])
        for row in reason_rows
        if row["shield_variant"] == V0 and row["reason_code"] == "budget:high_regret_exhausted"
    )
    candidate_containment = sum(
        int(row["count"])
        for row in reason_rows
        if row["shield_variant"] == CANDIDATE and row["reason_code"] == "budget:containment_exhausted"
    )
    candidate_fallback = sum(
        int(row["count"])
        for row in reason_rows
        if row["shield_variant"] == CANDIDATE and row["reason_code"] == "budget:fallback_exhausted"
    )
    candidate_rate_limit_allows = sum(
        int(row["proposal_count"])
        for row in action_rows
        if row["shield_variant"] == CANDIDATE
        and row["original_action"] == "RATE_LIMIT_SOURCE"
        and row["final_action"] == "RATE_LIMIT_SOURCE"
        and row["decision_type"] == "allow"
    )
    v0_rate_limit_allows = sum(
        int(row["proposal_count"])
        for row in action_rows
        if row["shield_variant"] == V0
        and row["original_action"] == "RATE_LIMIT_SOURCE"
        and row["final_action"] == "RATE_LIMIT_SOURCE"
        and row["decision_type"] == "allow"
    )
    allowed_overlap = sum(
        1 for row in attribution_rows if row["candidate_allowed_action_v0_suppressed"]
    )
    return [
        f"1. V0 applies the generic high-regret brake heavily: `budget:high_regret_exhausted` appears {v0_budget} times in the focused PPO traces.",
        f"2. Candidate shifts pressure to class-specific budgets: `budget:containment_exhausted` appears {candidate_containment} times and `budget:fallback_exhausted` appears {candidate_fallback} times.",
        f"3. Candidate allows more direct `RATE_LIMIT_SOURCE -> RATE_LIMIT_SOURCE` decisions ({candidate_rate_limit_allows}) than v0 ({v0_rate_limit_allows}), which fits the lower-intervention/higher-exposure pattern for this PPO policy.",
        f"4. In {allowed_overlap}/{len(attribution_rows)} matched runs, candidate allowed at least one action class that v0 downgraded or blocked in the matched run.",
    ]


def _recommendation(
    attribution_rows: list[dict[str, Any]], metrics_rows: list[dict[str, str]]
) -> str:
    seed_rows = _seed_summary(attribution_rows)
    systematic = all(
        _to_float(row["mean_exposure_delta_candidate_minus_v0"]) is not None
        and float(row["mean_exposure_delta_candidate_minus_v0"]) > 0
        for row in seed_rows
    )
    candidate_exposure = _variant_mean(metrics_rows, CANDIDATE, "security.exposure_duration")
    v0_exposure = _variant_mean(metrics_rows, V0, "security.exposure_duration")
    training_modes = {
        str(row.get("ppo_training_mode") or "unknown") for row in attribution_rows
    }
    if candidate_exposure is not None and v0_exposure is not None and candidate_exposure > v0_exposure:
        if len(training_modes) > 1:
            return (
                "**Recommended next PPO step: keep v0 as a comparator and inspect the shield-in-loop report.** "
                "Across the supplied training modes, candidate still has higher exposure than v0 on average, "
                "which means v0 remains an important PPO comparator even if shield-in-loop training improves "
                "candidate alignment. Do not tune the shield from this diagnostic."
            )
        if systematic:
            return (
                "**Recommended next PPO step: train with shield in the loop.** "
                "The candidate-vs-v0 exposure penalty is systematic across the focused PPO seeds, "
                "and v0 appears to regularise this learned policy through stronger intervention. "
                "Do not tune the shield from this run. Keep `candidate_shield_v1_v5a` as the deterministic "
                "candidate and keep v0 as a PPO comparator."
            )
        return (
            "**Recommended next PPO step: increase seed count before changing reward.** "
            "The candidate exposure penalty exists on average but is not clearly systematic across every seed."
        )
    return (
        "**Recommended next PPO step: inspect action distribution before any reward-v2 change.** "
        "The candidate exposure penalty is not dominant in the focused means, so avoid changing reward yet."
    )


def _candidate_allowed_actions_suppressed_by_v0(
    v0_item: FocusedRun, candidate_item: FocusedRun
) -> tuple[bool, set[str]]:
    v0_suppressed = {
        decision["original_action"]
        for decision in v0_item.decisions
        if decision["decision_type"] in {"downgrade", "block"}
        or decision["final_action"] != decision["original_action"]
    }
    candidate_allowed = {
        decision["original_action"]
        for decision in candidate_item.decisions
        if decision["decision_type"] == "allow"
        and decision["final_action"] == decision["original_action"]
    }
    overlap = set(v0_suppressed) & set(candidate_allowed)
    return bool(overlap), overlap


def _most_common_intervention_reason(item: FocusedRun) -> str:
    counter: Counter[str] = Counter()
    for decision in item.decisions:
        if decision["decision_type"] == "allow" and decision["final_action"] == decision["original_action"]:
            continue
        for reason in decision["reason_codes"]:
            counter[str(reason)] += 1
    if not counter:
        return "none"
    reason, count = counter.most_common(1)[0]
    return f"{reason} ({count})"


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


def _is_focus_reason(reason_code: str) -> bool:
    return any(reason_code.startswith(prefix) for prefix in CONTRAST_REASON_PREFIXES)


def _reason_family(reason_code: str) -> str:
    if ":" not in reason_code:
        return reason_code
    return reason_code.split(":", 1)[0]


def _mean_run_metric(runs: list[PpoRun], metric: str) -> float:
    values = [_metric(run, metric) for run in runs]
    present = [value for value in values if value is not None]
    return _round(mean(present)) if present else 0.0


def _mean_metric_rows(rows: list[dict[str, str]], metric: str) -> float | str:
    values = [_to_float(row.get(metric)) for row in rows]
    present = [value for value in values if value is not None]
    return _round(mean(present)) if present else ""


def _variant_mean(rows: list[dict[str, str]], variant: str, metric: str) -> float | None:
    values: list[float] = []
    for row in rows:
        parsed = row_context(row)
        if parsed.shield_variant != variant:
            continue
        value = _to_float(row.get(metric))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def _metric(run: PpoRun, metric: str) -> float | None:
    return _to_float(run.metrics.get(metric))


def _delta_metric(candidate: PpoRun, v0: PpoRun, metric: str) -> float | str:
    candidate_value = _metric(candidate, metric)
    v0_value = _metric(v0, metric)
    if candidate_value is None or v0_value is None:
        return ""
    return _round(candidate_value - v0_value)


def _correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var == 0.0 or y_var == 0.0:
        return None
    return numerator / ((x_var * y_var) ** 0.5)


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
    max_rows: int,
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
        return ["No rows available."]
    headers = list(rows[0])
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


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _round(value: float) -> float:
    return round(value, 6)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
