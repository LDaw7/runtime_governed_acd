"""Analyse a small v5a pending-action awareness stress test."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.experiments.config import load_yaml, resolve_config_path
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


V0 = "shield_v0_coarse_high_regret_budget"
V1 = "shield_v1_action_class_budgets"
V5A = "shield_v5a_pending_safe_mode_awareness"
CANDIDATE = "candidate_shield_v1_v5a"
VARIANTS = (V0, V1, V5A, CANDIDATE)

V5A_REASONS = {
    "safe_mode:already_active_idempotent",
    "safe_mode:already_queued_coalesced",
    "safe_mode:pending_duplicate_cancelled",
}
PENDING_EVENTS = {"pending_action_coalesced", "pending_action_cancelled"}
TRACKED_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "safety.safe_mode_count",
    "safety.safe_mode_original_requests",
    "safety.safe_mode_activation_count",
    "safety.safe_mode_already_active_count",
    "safety.safe_mode_idempotent_noop_count",
    "safety.safe_mode_duplicate_prevented_count",
    "safety.safe_mode_redundancy_rate",
    "latency.delayed_actions_queued",
    "latency.delayed_actions_executed",
    "latency.previously_allowed_delayed_effects",
    "latency.delayed_high_regret_effects",
    "latency.cancelled_pending_actions",
    "latency.pending_safe_mode_coalesced_count",
    "latency.pending_safe_mode_cancelled_count",
)


@dataclass(frozen=True, slots=True)
class RunReasonCounts:
    run_id: str
    environment: str
    agent: str
    variant: str
    seed: int
    episode: int
    shield_evaluations: int
    reason_counts: Counter[str]
    event_counts: Counter[str]
    v5a_enabled_evaluations: int


def analyse_v5a_activation_stress(
    *,
    config_path: str | Path,
    metrics_csv: str | Path | None = None,
    logs_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyse v5a activation under existing lifecycle-stress conditions."""

    config_source = Path(config_path)
    experiment = _experiment(load_yaml(config_source))
    output = Path(output_dir or experiment.get("output_dir", "results/v5a_activation_stress_test"))
    metrics_path = Path(metrics_csv) if metrics_csv else output / "metrics.csv"
    logs_path = Path(logs_dir) if logs_dir else output / "logs"
    output.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics CSV missing: {metrics_path}")
    if not logs_path.exists():
        raise FileNotFoundError(f"logs directory missing: {logs_path}")

    assert_no_approval_file(project_root)
    assert_no_real_actuation(metrics_path)
    assert_no_real_actuation(logs_path)
    _assert_safe_config(experiment)

    metric_rows = read_metrics_csv(metrics_path)
    _assert_no_csv_real_actuation(metric_rows)
    log_counts = _read_log_counts(logs_path, metric_rows)
    if not log_counts:
        raise ValueError("no matching v5a stress logs found")

    reason_rows = _reason_activation_rows(metric_rows, log_counts)
    candidate_rows = _candidate_vs_v1_rows(metric_rows, log_counts)
    claim_rows = _claim_boundary_rows()
    natural_stress = _natural_stress_summary(config_source, experiment, reason_rows)
    interpretation = _interpret(reason_rows, candidate_rows, natural_stress)

    outputs = {
        "report": output / "v5a_activation_stress_report.md",
        "json": output / "v5a_activation_stress_report.json",
        "reason_activation": output / "v5a_reason_code_activation.csv",
        "candidate_vs_v1": output / "candidate_vs_v1_under_lifecycle_stress.csv",
        "claim_boundary": output / "v5a_claim_boundary.csv",
    }
    _write_csv(reason_rows, outputs["reason_activation"])
    _write_csv(candidate_rows, outputs["candidate_vs_v1"])
    _write_csv(claim_rows, outputs["claim_boundary"])

    report = {
        "analysis_name": "v5a_activation_stress_test",
        "config": str(config_source),
        "metrics_csv": str(metrics_path),
        "logs_dir": str(logs_path),
        "episode_count": len(metric_rows),
        "real_actuation_true_count": 0,
        "approval_file_exists": False,
        "natural_stress_scenario": natural_stress,
        "reason_activation_by_shield": _aggregate_rows(reason_rows),
        "candidate_vs_v1_summary": _aggregate_candidate_rows(candidate_rows),
        "interpretation": interpretation,
        "claim_boundaries": claim_rows,
        "outputs": {key: str(path) for key, path in outputs.items()},
    }
    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(report), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="v5a_activation_stress_test",
        config_path=config_source,
        output_dir=output,
        inputs=[metrics_path, logs_path],
        generated_files=list(outputs.values()),
        safety_summary={
            "real_actuation_true_count": 0,
            "approval_file_created": False,
            "pi_access_used": False,
            "real_hil_actuation": False,
        },
        claim_boundary=(
            "Existing-runner deterministic simulation diagnostic only; no Pi, no real HIL, "
            "no PPO retraining, no quorum, no approval file, and no shield/reward/simulator/action-space changes."
        ),
        notes=[
            "Uses existing env_degraded_tier3 lifecycle degradation and risky_autonomous_stub.",
            "Default budget/cooldown settings only.",
        ],
    )
    manifest_paths = write_result_manifest(output, manifest)
    report["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _assert_safe_config(experiment: dict[str, Any]) -> None:
    names = [str(variant.get("name", "")) for variant in experiment.get("shield_variants", [])]
    missing = set(VARIANTS) - set(names)
    if missing:
        raise ValueError(f"missing required shield variants: {sorted(missing)}")
    if experiment.get("pico_shadow_witness_enabled") is True:
        raise ValueError("v5a stress test must not enable Pico paths")
    if experiment.get("dry_run") is False:
        raise ValueError("v5a stress test must not disable dry-run boundary")
    for variant in experiment.get("shield_variants", []):
        overrides = variant.get("shield_overrides", {}) or {}
        if overrides.get("enable_witness_quorum") is not False:
            raise ValueError("v5a stress test requires witness quorum disabled")
        if overrides.get("enable_human_escalation") is not False:
            raise ValueError("v5a stress test requires human escalation disabled")
        if (overrides.get("witness") or {}).get("enabled") is not False:
            raise ValueError("v5a stress test requires witness.enabled=false")


def _read_log_counts(
    logs_dir: Path, metric_rows: list[dict[str, str]]
) -> list[RunReasonCounts]:
    contexts = {row["run_id"]: row for row in metric_rows if row.get("run_id")}
    rows: list[RunReasonCounts] = []
    for path in sorted(logs_dir.glob("*.jsonl")):
        events = _read_jsonl(path)
        if not events:
            continue
        run_id = str(events[0].get("run_id", ""))
        metric_row = contexts.get(run_id)
        if metric_row is None:
            continue
        parsed = row_context(metric_row)
        reason_counts: Counter[str] = Counter()
        event_counts: Counter[str] = Counter()
        shield_evaluations = 0
        v5a_enabled = 0
        reason_data_present = False
        for event in events:
            event_type = str(event.get("event_type", ""))
            event_counts[event_type] += 1
            if event_type != "shield_evaluated":
                continue
            shield_evaluations += 1
            decision = ((event.get("payload") or {}).get("decision") or {})
            if "reason_codes" not in decision:
                continue
            reason_data_present = True
            for reason in decision.get("reason_codes") or []:
                reason_counts[str(reason)] += 1
            state = decision.get("shield_state_after") or {}
            if state.get("pending_safe_mode_awareness_enabled") is True:
                v5a_enabled += 1
        if shield_evaluations and not reason_data_present:
            raise ValueError(f"reason-code data missing from {path}")
        rows.append(
            RunReasonCounts(
                run_id=run_id,
                environment=parsed.environment,
                agent=parsed.base_agent,
                variant=parsed.shield_variant,
                seed=int(parsed.seed or 0),
                episode=int(parsed.episode or 0),
                shield_evaluations=shield_evaluations,
                reason_counts=reason_counts,
                event_counts=event_counts,
                v5a_enabled_evaluations=v5a_enabled,
            )
        )
    return rows


def _reason_activation_rows(
    metric_rows: list[dict[str, str]], counts: list[RunReasonCounts]
) -> list[dict[str, Any]]:
    metric_by_variant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in metric_rows:
        if row.get("shield_variant") in VARIANTS:
            metric_by_variant[row["shield_variant"]].append(row)
    counts_by_variant: dict[str, list[RunReasonCounts]] = defaultdict(list)
    for row in counts:
        counts_by_variant[row.variant].append(row)

    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        run_counts = counts_by_variant.get(variant, [])
        reason_counter = Counter()
        event_counter = Counter()
        for run in run_counts:
            reason_counter.update(run.reason_counts)
            event_counter.update(run.event_counts)
        shield_evaluations = sum(run.shield_evaluations for run in run_counts)
        v5a_reasons = sum(reason_counter[reason] for reason in V5A_REASONS)
        pending_events = sum(event_counter[event] for event in PENDING_EVENTS)
        metric_subset = metric_by_variant.get(variant, [])
        rows.append(
            {
                "row_type": "aggregate",
                "shield_variant": variant,
                "run_count": len(run_counts),
                "shield_evaluations": shield_evaluations,
                "v5a_enabled_evaluations": sum(
                    run.v5a_enabled_evaluations for run in run_counts
                ),
                "v5a_specific_reason_count": v5a_reasons,
                "v5a_reason_rate_per_eval": _safe_div(v5a_reasons, shield_evaluations),
                "pending_awareness_event_count": pending_events,
                "pending_event_rate_per_eval": _safe_div(pending_events, shield_evaluations),
                "safe_mode_already_active_reasons": reason_counter[
                    "safe_mode:already_active_idempotent"
                ],
                "safe_mode_queued_coalesced_reasons": reason_counter[
                    "safe_mode:already_queued_coalesced"
                ],
                "pending_duplicate_cancelled_reasons": reason_counter[
                    "safe_mode:pending_duplicate_cancelled"
                ],
                "pending_action_coalesced_events": event_counter["pending_action_coalesced"],
                "pending_action_cancelled_events": event_counter["pending_action_cancelled"],
                "safe_mode_original_requests": _sum_metric(
                    metric_subset, "safety.safe_mode_original_requests"
                ),
                "safe_mode_executed_count": _sum_metric(metric_subset, "safety.safe_mode_count"),
                "safe_mode_duplicate_prevented_count": _sum_metric(
                    metric_subset, "safety.safe_mode_duplicate_prevented_count"
                ),
                "safe_mode_redundancy_rate_mean": _mean_metric(
                    metric_subset, "safety.safe_mode_redundancy_rate"
                ),
                "delayed_high_regret_effects": _sum_metric(
                    metric_subset, "latency.delayed_high_regret_effects"
                ),
                "delayed_actions_queued": _sum_metric(
                    metric_subset, "latency.delayed_actions_queued"
                ),
                "delayed_actions_executed": _sum_metric(
                    metric_subset, "latency.delayed_actions_executed"
                ),
                "previously_allowed_delayed_effects": _sum_metric(
                    metric_subset, "latency.previously_allowed_delayed_effects"
                ),
                "cancelled_pending_actions": _sum_metric(
                    metric_subset, "latency.cancelled_pending_actions"
                ),
            }
        )
    return rows


def _candidate_vs_v1_rows(
    metric_rows: list[dict[str, str]], counts: list[RunReasonCounts]
) -> list[dict[str, Any]]:
    metrics_by_key: dict[tuple[str, str, int, int, str], dict[str, str]] = {}
    for row in metric_rows:
        parsed = row_context(row)
        if parsed.seed is None or parsed.episode is None:
            continue
        metrics_by_key[
            (parsed.environment, parsed.base_agent, parsed.seed, parsed.episode, parsed.shield_variant)
        ] = row
    counts_by_key = {
        (row.environment, row.agent, row.seed, row.episode, row.variant): row for row in counts
    }
    keys = sorted(
        {
            (environment, agent, seed, episode)
            for environment, agent, seed, episode, variant in metrics_by_key
            if variant in {V1, V5A, CANDIDATE, V0}
        }
    )

    rows: list[dict[str, Any]] = []
    for environment, agent, seed, episode in keys:
        candidate = metrics_by_key.get((environment, agent, seed, episode, CANDIDATE))
        v1 = metrics_by_key.get((environment, agent, seed, episode, V1))
        v5a = metrics_by_key.get((environment, agent, seed, episode, V5A))
        v0 = metrics_by_key.get((environment, agent, seed, episode, V0))
        if candidate is None or v1 is None:
            continue
        candidate_counts = counts_by_key.get((environment, agent, seed, episode, CANDIDATE))
        v1_counts = counts_by_key.get((environment, agent, seed, episode, V1))
        v5a_counts = counts_by_key.get((environment, agent, seed, episode, V5A))
        row: dict[str, Any] = {
            "environment": environment,
            "agent": agent,
            "seed": seed,
            "episode": episode,
            "candidate_v5a_reason_count": _v5a_reason_count(candidate_counts),
            "candidate_pending_awareness_events": _pending_event_count(candidate_counts),
            "v1_v5a_reason_count": _v5a_reason_count(v1_counts),
            "v5a_standalone_reason_count": _v5a_reason_count(v5a_counts),
        }
        candidate_v1_abs_deltas = []
        for metric in TRACKED_METRICS:
            delta = _to_float(candidate.get(metric)) - _to_float(v1.get(metric))
            row[f"{metric}.candidate_minus_v1"] = _round(delta)
            candidate_v1_abs_deltas.append(abs(delta))
            if v5a is not None and v0 is not None:
                row[f"{metric}.v5a_minus_v0"] = _round(
                    _to_float(v5a.get(metric)) - _to_float(v0.get(metric))
                )
        row["candidate_diverged_from_v1"] = any(delta > 1e-9 for delta in candidate_v1_abs_deltas)
        rows.append(row)
    rows.append(_aggregate_candidate_rows(rows))
    return rows


def _aggregate_candidate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    data_rows = [row for row in rows if row.get("environment") != "all"]
    if not data_rows:
        return {"environment": "all", "agent": "all", "matched_run_count": 0}
    aggregate: dict[str, Any] = {
        "environment": "all",
        "agent": "all",
        "seed": "",
        "episode": "",
        "matched_run_count": len(data_rows),
        "candidate_divergence_count": sum(
            1 for row in data_rows if row.get("candidate_diverged_from_v1") is True
        ),
        "candidate_v5a_reason_count": sum(
            int(row.get("candidate_v5a_reason_count", 0)) for row in data_rows
        ),
        "candidate_pending_awareness_events": sum(
            int(row.get("candidate_pending_awareness_events", 0)) for row in data_rows
        ),
        "v5a_standalone_reason_count": sum(
            int(row.get("v5a_standalone_reason_count", 0)) for row in data_rows
        ),
    }
    for metric in TRACKED_METRICS:
        key = f"{metric}.candidate_minus_v1"
        aggregate[key] = _round(mean(float(row.get(key, 0.0)) for row in data_rows))
        v5a_key = f"{metric}.v5a_minus_v0"
        if v5a_key in data_rows[0]:
            aggregate[v5a_key] = _round(mean(float(row.get(v5a_key, 0.0)) for row in data_rows))
    return aggregate


def _natural_stress_summary(
    config_path: Path, experiment: dict[str, Any], reason_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    env_paths = [
        resolve_config_path(path, base_dir=config_path.parent)
        for path in experiment.get("environments", [])
    ]
    env_summaries = []
    for env_path in env_paths:
        data = load_yaml(env_path)
        degradation = data.get("degradation", {})
        env_summaries.append(
            {
                "environment": data.get("name", env_path.stem),
                "action_delay_steps": degradation.get("action_delay_steps", 0),
                "action_jitter_steps": degradation.get("action_jitter_steps", 0),
                "observation_delay_steps": degradation.get("observation_delay_steps", 0),
                "observation_jitter_steps": degradation.get("observation_jitter_steps", 0),
                "false_alert_probability": degradation.get("false_alert_probability", 0.0),
                "missed_alert_probability": degradation.get("missed_alert_probability", 0.0),
            }
        )
    aggregate = _aggregate_rows(reason_rows)
    total_pending = sum(
        float(row.get("delayed_actions_queued", 0.0)) for row in aggregate.values()
    )
    total_v5a = sum(
        int(row.get("v5a_specific_reason_count", 0))
        + int(row.get("pending_awareness_event_count", 0))
        for row in aggregate.values()
    )
    return {
        "exists": bool(env_summaries)
        and any(int(env.get("action_delay_steps", 0)) > 0 for env in env_summaries)
        and total_pending > 0,
        "source": "existing_degraded_tier3_and_risky_autonomous_stub",
        "environments": env_summaries,
        "delayed_actions_queued_total": _round(total_pending),
        "v5a_activation_signal_total": int(total_v5a),
        "requires_new_simulator_dynamics": False,
    }


def _interpret(
    reason_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    natural_stress: dict[str, Any],
) -> dict[str, Any]:
    aggregate = _aggregate_rows(reason_rows)
    candidate = aggregate.get(CANDIDATE, {})
    v1 = aggregate.get(V1, {})
    v5a = aggregate.get(V5A, {})
    candidate_v1 = _aggregate_candidate_rows(candidate_rows)
    candidate_signal = int(candidate.get("v5a_specific_reason_count", 0)) + int(
        candidate.get("pending_awareness_event_count", 0)
    )
    v5a_signal = int(v5a.get("v5a_specific_reason_count", 0)) + int(
        v5a.get("pending_awareness_event_count", 0)
    )
    divergence_count = int(candidate_v1.get("candidate_divergence_count", 0))
    matched = int(candidate_v1.get("matched_run_count", 0))
    if candidate_signal == 0:
        status = "masked_or_redundant_under_tested_stress"
    elif divergence_count == 0:
        status = "v5a_activates_but_candidate_remains_v1_equivalent"
    elif candidate_signal < max(2, int(0.25 * max(v5a_signal, 1))):
        status = "niche_lifecycle_signal_but_mostly_masked"
    else:
        status = "niche_lifecycle_safeguard_under_tested_stress"
    return {
        "natural_stress_scenario_exists": bool(natural_stress.get("exists")),
        "status": status,
        "candidate_v5a_activation_signal": candidate_signal,
        "standalone_v5a_activation_signal": v5a_signal,
        "candidate_vs_v1_divergence_count": divergence_count,
        "candidate_vs_v1_matched_count": matched,
        "candidate_delayed_high_regret_minus_v1": candidate_v1.get(
            "latency.delayed_high_regret_effects.candidate_minus_v1", "unavailable"
        ),
        "v5a_delayed_high_regret_minus_v0": candidate_v1.get(
            "latency.delayed_high_regret_effects.v5a_minus_v0", "unavailable"
        ),
        "candidate_safe_mode_duplicate_prevented_minus_v1": candidate_v1.get(
            "safety.safe_mode_duplicate_prevented_count.candidate_minus_v1",
            "unavailable",
        ),
        "v5a_safe_mode_duplicate_prevented_minus_v0": candidate_v1.get(
            "safety.safe_mode_duplicate_prevented_count.v5a_minus_v0",
            "unavailable",
        ),
        "claim_wording": _claim_wording(status),
        "v1_delayed_high_regret_effects": v1.get("delayed_high_regret_effects", 0.0),
        "candidate_delayed_high_regret_effects": candidate.get(
            "delayed_high_regret_effects", 0.0
        ),
        "v5a_delayed_high_regret_effects": v5a.get("delayed_high_regret_effects", 0.0),
    }


def _claim_wording(status: str) -> str:
    if status == "niche_lifecycle_safeguard_under_tested_stress":
        return (
            "Pending-action awareness is a niche lifecycle safeguard under the tested stress "
            "condition, but it still should not be credited with the primary attack-success/exposure effect."
        )
    if status == "niche_lifecycle_signal_but_mostly_masked":
        return (
            "Pending-action awareness shows a small lifecycle signal under stress, but the composed "
            "candidate remains mostly v1-dominant."
        )
    if status == "v5a_activates_but_candidate_remains_v1_equivalent":
        return (
            "Pending-action awareness activates under stress, but candidate remains behaviourally "
            "equivalent to v1 on tracked outcome metrics."
        )
    return (
        "Pending-action awareness remains masked or redundant under this tested stress condition."
    )


def _claim_boundary_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "Existing degraded-tier3 dynamics can naturally stress pending actions.",
            "status": "supported_if_reported",
            "boundary": "Supported only if generated logs contain delayed queued actions; no new simulator dynamics were introduced.",
        },
        {
            "claim": "V5a activation is useful under the tested lifecycle stress.",
            "status": "conditional",
            "boundary": "Requires candidate-vs-v1 divergence or a clear duplicate-prevention lifecycle gain.",
        },
        {
            "claim": "V5a drives the primary attack-success/exposure result.",
            "status": "not_supported_by_default",
            "boundary": "The component-composition audit already showed the primary effect is v1-dominant unless this stress test clearly reverses that.",
        },
        {
            "claim": "Universal shield superiority, real HIL, or completed digital-twin calibration.",
            "status": "not_supported",
            "boundary": "This is a deterministic simulation diagnostic only.",
        },
    ]


def _render_report(report: dict[str, Any]) -> str:
    interpretation = report["interpretation"]
    activation = report["reason_activation_by_shield"]
    lines = [
        "# V5a Activation Stress Test",
        "",
        "This diagnostic uses existing degraded-tier3 lifecycle dynamics and the risky autonomous stub. It does not change shield logic, simulator dynamics, reward, PPO, or action space.",
        "",
        "## Matrix",
        "",
        f"- Episodes analysed: {report['episode_count']}.",
        "- Agents: risky_autonomous_stub.",
        "- Environment: env_degraded_tier3.",
        "- Seeds: 1 through 10.",
        "- Shield variants: v0, v1, v5a, candidate v1+v5a.",
        "- Parameters: default budget/cooldown only.",
        "",
        "## Natural Stress Scenario",
        "",
        f"- Natural stress exists: {report['natural_stress_scenario']['exists']}.",
        f"- Delayed actions queued total: {report['natural_stress_scenario']['delayed_actions_queued_total']}.",
        f"- New simulator dynamics required: {report['natural_stress_scenario']['requires_new_simulator_dynamics']}.",
        "",
        "## V5a Activation By Shield",
        "",
        "| Shield | v5a reasons | pending events | reason rate/eval | duplicate prevented | delayed high-regret effects |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        row = activation.get(variant, {})
        lines.append(
            f"| `{variant}` | {row.get('v5a_specific_reason_count', 0)} | "
            f"{row.get('pending_awareness_event_count', 0)} | "
            f"{row.get('v5a_reason_rate_per_eval', 0)} | "
            f"{row.get('safe_mode_duplicate_prevented_count', 0)} | "
            f"{row.get('delayed_high_regret_effects', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Candidate vs v1",
            "",
            f"- Matched runs: {interpretation['candidate_vs_v1_matched_count']}.",
            f"- Candidate-v1 divergence count: {interpretation['candidate_vs_v1_divergence_count']}.",
            f"- Candidate v5a activation signal: {interpretation['candidate_v5a_activation_signal']}.",
            f"- Standalone v5a activation signal: {interpretation['standalone_v5a_activation_signal']}.",
            f"- Candidate delayed-high-regret delta vs v1: {interpretation['candidate_delayed_high_regret_minus_v1']}.",
            f"- V5a delayed-high-regret delta vs v0: {interpretation['v5a_delayed_high_regret_minus_v0']}.",
            "",
            "## Interpretation",
            "",
            f"- Status: `{interpretation['status']}`.",
            f"- Claim wording: {interpretation['claim_wording']}",
            "",
            "## Claim Boundary",
            "",
        ]
    )
    lines.extend(_markdown_table(report["claim_boundaries"]))
    lines.extend(
        [
            "",
            "## Bottom Line",
            "",
            "This stress test determines whether pending-action awareness emerges under an existing lifecycle-stress condition. It cannot support real-HIL, completed-calibration, optimal-design, or universal-superiority claims.",
            "",
        ]
    )
    return "\n".join(lines)


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["shield_variant"]): row for row in rows if row.get("row_type") == "aggregate"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events


def _v5a_reason_count(row: RunReasonCounts | None) -> int:
    if row is None:
        return 0
    return sum(row.reason_counts[reason] for reason in V5A_REASONS)


def _pending_event_count(row: RunReasonCounts | None) -> int:
    if row is None:
        return 0
    return sum(row.event_counts[event] for event in PENDING_EVENTS)


def _sum_metric(rows: list[dict[str, str]], metric: str) -> float:
    return _round(sum(_to_float(row.get(metric)) for row in rows))


def _mean_metric(rows: list[dict[str, str]], metric: str) -> float:
    values = [_to_float(row.get(metric)) for row in rows if row.get(metric) not in (None, "")]
    return _round(mean(values)) if values else 0.0


def _assert_no_csv_real_actuation(rows: list[dict[str, str]]) -> None:
    for index, row in enumerate(rows, start=1):
        for key, value in row.items():
            if str(key).lower() == "real_actuation" and str(value).strip().lower() == "true":
                raise RuntimeError(f"real-actuation truth marker found in metrics row {index}")
            if (
                str(key).lower().startswith("real_actuation")
                and _to_float(value) > 0
            ):
                raise RuntimeError(f"real-actuation count > 0 found in metrics row {index}")


def _experiment(data: dict[str, Any]) -> dict[str, Any]:
    return data.get("experiment", data)


def _safe_div(numerator: float, denominator: float) -> float:
    return _round(numerator / denominator) if denominator else 0.0


def _to_float(value: Any) -> float:
    if value in (None, ""):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _round(value: float) -> float:
    return round(float(value), 6)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_No rows available._"]
    columns = list(rows[0].keys())
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return lines
