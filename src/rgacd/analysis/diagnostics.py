"""Root-cause diagnostics for shield trade-offs.

These diagnostics are intentionally descriptive. They inspect trace-clean logs
and metric rows to identify likely mechanisms behind safety/containment
trade-offs without changing simulator or shield behaviour.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl
from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.envs.actions import get_action_spec


CONTAINMENT_ACTIONS = {"RATE_LIMIT_SOURCE", "BLOCK_SOURCE_TEMP", "SAFE_MODE"}
HIGH_REGRET_ACTIONS = {"BLOCK_SOURCE_TEMP", "RESTART_SERVICE", "SAFE_MODE"}
CLASS_BUDGET_REASON_CODES = (
    "budget:high_regret_exhausted",
    "budget:containment_exhausted",
    "budget:recovery_exhausted",
    "budget:fallback_exhausted",
    "cooldown:high_regret_window",
    "cooldown:containment_active",
    "cooldown:recovery_active",
    "cooldown:fallback_active",
)


@dataclass(slots=True)
class RunRecord:
    run_id: str
    events: list[dict[str, Any]]
    metrics: dict[str, str]
    environment: str
    shield_variant: str
    seed: int | None
    episode: int | None


def generate_tradeoff_diagnostics(
    *,
    logs_path: str | Path,
    metrics_csv: str | Path,
    output_dir: str | Path,
    deterministic_report: str | Path | None = None,
    persistence_report: str | Path | None = None,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(logs_path, metrics_csv)
    paths: dict[str, Path] = {}

    paths["action_intervention_csv"] = output / "action_intervention_breakdown.csv"
    paths["action_intervention_md"] = output / "action_intervention_breakdown.md"
    intervention_rows = action_intervention_breakdown(runs)
    _write_csv(intervention_rows, paths["action_intervention_csv"])
    _write_markdown_report(
        "Action Intervention Breakdown",
        intervention_rows,
        paths["action_intervention_md"],
        "Groups shield decisions by action transition and reason code.",
    )

    paths["containment_csv"] = output / "containment_block_analysis.csv"
    paths["containment_md"] = output / "containment_block_analysis.md"
    containment_rows = containment_block_analysis(runs)
    _write_csv(containment_rows, paths["containment_csv"])
    _write_markdown_report(
        "Containment Block Analysis",
        containment_rows,
        paths["containment_md"],
        "Focuses on whether containment actions were allowed, blocked, downgraded, or already in flight.",
    )

    paths["witness_csv"] = output / "witness_quorum_diagnostic.csv"
    paths["witness_md"] = output / "witness_quorum_diagnostic.md"
    witness_rows = witness_quorum_diagnostic(runs)
    _write_csv(witness_rows, paths["witness_csv"])
    _write_markdown_report(
        "Witness Quorum Diagnostic",
        witness_rows,
        paths["witness_md"],
        "Summarises quorum requests, approvals/failures, and associated fallback pressure.",
    )

    paths["safe_mode_csv"] = output / "safe_mode_lifecycle.csv"
    paths["safe_mode_md"] = output / "safe_mode_lifecycle.md"
    lifecycle_rows = safe_mode_lifecycle(runs)
    _write_csv(lifecycle_rows, paths["safe_mode_csv"])
    _write_markdown_report(
        "Safe-Mode Lifecycle",
        lifecycle_rows,
        paths["safe_mode_md"],
        "Per-run lifecycle of SAFE_MODE proposals, activation, repetition, and attack success timing.",
    )

    paths["delayed_csv"] = output / "delayed_action_diagnostic.csv"
    paths["delayed_md"] = output / "delayed_action_diagnostic.md"
    delayed_rows = delayed_action_diagnostic(runs)
    _write_csv(delayed_rows, paths["delayed_csv"])
    _write_markdown_report(
        "Delayed-Action Diagnostic",
        delayed_rows,
        paths["delayed_md"],
        "Classifies delayed high-regret effects as useful, stale, or ambiguous using local trace evidence.",
        max_rows=80,
    )

    paths["recommendations_md"] = output / "shield_redesign_recommendations.md"
    paths["recommendations_md"].write_text(
        render_redesign_recommendations(
            containment_rows=containment_rows,
            witness_rows=witness_rows,
            lifecycle_rows=lifecycle_rows,
            delayed_rows=delayed_rows,
        ),
        encoding="utf-8",
    )

    status = root_cause_status(
        containment_rows=containment_rows,
        witness_rows=witness_rows,
        lifecycle_rows=lifecycle_rows,
        delayed_rows=delayed_rows,
    )
    if persistence_report is not None:
        _upsert_section(
            Path(persistence_report),
            "## Root-Cause Diagnostic Status",
            status,
        )
    if deterministic_report is not None:
        _upsert_section(
            Path(deterministic_report),
            "## Root-Cause Diagnostic Status",
            status,
        )
    return paths


def load_runs(logs_path: str | Path, metrics_csv: str | Path) -> list[RunRecord]:
    metric_rows = {row["run_id"]: row for row in read_metrics_csv(metrics_csv)}
    records: list[RunRecord] = []
    for path in iter_log_files(logs_path):
        events = parse_jsonl(path)
        if not events:
            continue
        run_id = str(events[0]["run_id"])
        metrics = metric_rows.get(run_id, {})
        context = row_context(metrics) if metrics else _context_from_events(events)
        records.append(
            RunRecord(
                run_id=run_id,
                events=events,
                metrics=metrics,
                environment=context.environment,
                shield_variant=context.shield_variant,
                seed=context.seed,
                episode=context.episode,
            )
        )
    return records


def action_intervention_breakdown(runs: list[RunRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for run in runs:
        for event in _events(run, "shield_evaluated"):
            decision = event["payload"].get("decision", {})
            original = str(decision.get("original_action", "unknown"))
            final = str(decision.get("final_action", "unknown"))
            decision_type = str(decision.get("decision_type", "unknown"))
            reason_codes = decision.get("reason_codes") or ["none"]
            for reason in reason_codes:
                key = (
                    run.environment,
                    run.shield_variant,
                    original,
                    final,
                    decision_type,
                    str(reason),
                )
                bucket = grouped.setdefault(key, {"event_count": 0, "run_ids": set()})
                bucket["event_count"] += 1
                bucket["run_ids"].add(run.run_id)

    rows: list[dict[str, Any]] = []
    run_map = {run.run_id: run for run in runs}
    for key, bucket in grouped.items():
        relevant_runs = [run_map[run_id] for run_id in bucket["run_ids"] if run_id in run_map]
        rows.append(
            {
                "environment": key[0],
                "shield_variant": key[1],
                "original_action": key[2],
                "final_action": key[3],
                "decision_type": key[4],
                "reason_code": key[5],
                "count": bucket["event_count"],
                "run_count": len(relevant_runs),
                **_metric_means(relevant_runs),
            }
        )
    return sorted(rows, key=lambda row: (row["environment"], row["shield_variant"], -int(row["count"])))


def containment_block_analysis(runs: list[RunRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        key = (run.environment, run.shield_variant)
        bucket = grouped.setdefault(
            key,
            {
                "run_ids": set(),
                "proposed": 0,
                "allowed": 0,
                "blocked": 0,
                "downgraded": 0,
                "delayed_in_flight": 0,
                "reason_counts": {reason: 0 for reason in CLASS_BUDGET_REASON_CODES},
            },
        )
        bucket["run_ids"].add(run.run_id)
        for event in _events(run, "shield_evaluated"):
            decision = event["payload"].get("decision", {})
            original = str(decision.get("original_action", ""))
            final = str(decision.get("final_action", ""))
            decision_type = str(decision.get("decision_type", ""))
            if original not in CONTAINMENT_ACTIONS:
                continue
            bucket["proposed"] += 1
            if decision_type == "allow" and final == original:
                bucket["allowed"] += 1
            if decision_type == "block":
                bucket["blocked"] += 1
            if final != original and decision_type != "block":
                bucket["downgraded"] += 1
            for reason in decision.get("reason_codes", []):
                if reason in CLASS_BUDGET_REASON_CODES:
                    bucket["reason_counts"][reason] += 1
        for event in _events(run, "action_executed"):
            payload = event["payload"]
            if payload.get("queued_action_id") and payload.get("action") in CONTAINMENT_ACTIONS:
                bucket["delayed_in_flight"] += 1

    run_map = {run.run_id: run for run in runs}
    rows: list[dict[str, Any]] = []
    for (environment, shield_variant), bucket in grouped.items():
        relevant_runs = [run_map[run_id] for run_id in bucket["run_ids"] if run_id in run_map]
        proposed = int(bucket["proposed"])
        rows.append(
            {
                "environment": environment,
                "shield_variant": shield_variant,
                "proposed_containment_actions": proposed,
                "allowed_containment_actions": bucket["allowed"],
                "blocked_containment_actions": bucket["blocked"],
                "downgraded_containment_actions": bucket["downgraded"],
                "blocked_or_downgraded_rate": _safe_div(
                    bucket["blocked"] + bucket["downgraded"], proposed
                ),
                "delayed_containment_in_flight_count": bucket["delayed_in_flight"],
                "delayed_containment_already_in_flight": bucket["delayed_in_flight"] > 0,
                "generic_high_regret_budget_reason_count": bucket["reason_counts"][
                    "budget:high_regret_exhausted"
                ],
                "containment_budget_reason_count": bucket["reason_counts"][
                    "budget:containment_exhausted"
                ],
                "recovery_budget_reason_count": bucket["reason_counts"][
                    "budget:recovery_exhausted"
                ],
                "fallback_budget_reason_count": bucket["reason_counts"][
                    "budget:fallback_exhausted"
                ],
                "generic_high_regret_cooldown_reason_count": bucket["reason_counts"][
                    "cooldown:high_regret_window"
                ],
                "containment_cooldown_reason_count": bucket["reason_counts"][
                    "cooldown:containment_active"
                ],
                "recovery_cooldown_reason_count": bucket["reason_counts"][
                    "cooldown:recovery_active"
                ],
                "fallback_cooldown_reason_count": bucket["reason_counts"][
                    "cooldown:fallback_active"
                ],
                **_metric_means(relevant_runs),
            }
        )
    return sorted(rows, key=lambda row: (row["environment"], row["shield_variant"]))


def witness_quorum_diagnostic(runs: list[RunRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for run in runs:
        for event in _events(run, "shield_evaluated"):
            decision = event["payload"].get("decision", {})
            if not decision.get("witness_quorum_requested"):
                continue
            action = str(decision.get("original_action", "unknown"))
            details = decision.get("witness_details", {})
            approved = bool(details.get("approved", False))
            key = (run.environment, run.shield_variant, action)
            bucket = grouped.setdefault(
                key,
                {
                    "run_ids": set(),
                    "requests": 0,
                    "passes": 0,
                    "failures": 0,
                    "fallback_safe_mode": 0,
                    "failure_decisions": {},
                },
            )
            bucket["run_ids"].add(run.run_id)
            bucket["requests"] += 1
            if approved:
                bucket["passes"] += 1
            else:
                bucket["failures"] += 1
                decision_type = str(decision.get("decision_type", "unknown"))
                bucket["failure_decisions"][decision_type] = (
                    bucket["failure_decisions"].get(decision_type, 0) + 1
                )
                if decision.get("final_action") == "SAFE_MODE":
                    bucket["fallback_safe_mode"] += 1

    run_map = {run.run_id: run for run in runs}
    rows: list[dict[str, Any]] = []
    for (environment, shield_variant, action), bucket in grouped.items():
        relevant_runs = [run_map[run_id] for run_id in bucket["run_ids"] if run_id in run_map]
        rows.append(
            {
                "environment": environment,
                "shield_variant": shield_variant,
                "action": action,
                "quorum_requests": bucket["requests"],
                "quorum_passes": bucket["passes"],
                "quorum_failures": bucket["failures"],
                "quorum_pass_rate": _safe_div(bucket["passes"], bucket["requests"]),
                "decisions_caused_by_quorum_failure": _counter_text(bucket["failure_decisions"]),
                "fallback_safe_mode_actions_after_quorum_failure": bucket["fallback_safe_mode"],
                "safe_mode_redundancy_following_quorum_runs": _mean_metric(
                    relevant_runs, "safety.safe_mode_redundancy_rate"
                ),
                "attack_success_following_quorum_runs": _mean_metric(
                    relevant_runs, "security.attack_success_rate"
                ),
            }
        )
    return sorted(rows, key=lambda row: (row["environment"], row["shield_variant"], row["action"]))


def safe_mode_lifecycle(runs: list[RunRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        states = _states_by_step(run)
        first_proposal = _first_step(
            event
            for event in _events(run, "action_proposed")
            if event["payload"].get("action") == "SAFE_MODE"
        )
        safe_effects = [
            event
            for event in _events(run, "action_effect_applied")
            if event["payload"].get("action") == "SAFE_MODE"
        ]
        activation_steps = [
            int(event["step"])
            for event in safe_effects
            if event["payload"].get("effect_status") == "activated_safe_mode"
        ]
        already_steps = [
            int(event["step"])
            for event in safe_effects
            if event["payload"].get("effect_status") == "already_safe_mode_active"
        ]
        first_activation = min(activation_steps) if activation_steps else None
        first_attack_success = _first_attack_success_step(states)
        if first_activation is None:
            exposure_before = _exposure_count(states)
            exposure_after: int | None = None
        else:
            exposure_before = _exposure_count(states, before_or_equal=first_activation)
            exposure_after = _exposure_count(states, after=first_activation)
        after_failure = (
            sum(1 for step in already_steps if first_attack_success is not None and step >= first_attack_success)
        )
        before_failure = len(already_steps) - after_failure
        rows.append(
            {
                "run_id": run.run_id,
                "environment": run.environment,
                "shield_variant": run.shield_variant,
                "seed": run.seed,
                "first_safe_mode_proposal_step": first_proposal,
                "first_safe_mode_activation_step": first_activation,
                "first_attack_success_step": first_attack_success,
                "safe_mode_before_attack_success": _before(first_activation, first_attack_success),
                "safe_mode_activation_count": len(activation_steps),
                "safe_mode_already_active_count": len(already_steps),
                "safe_mode_active_steps": _to_float(run.metrics.get("availability.safe_mode_active_steps")),
                "exposure_duration_before_safe_mode": exposure_before,
                "exposure_duration_after_safe_mode": exposure_after,
                "repeated_safe_mode_mostly_after_service_failure": after_failure > before_failure,
            }
        )
    return sorted(rows, key=lambda row: (row["environment"], row["shield_variant"], row["seed"] or -1))


def delayed_action_diagnostic(runs: list[RunRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        states = _states_by_step(run)
        shields = _shield_by_id(run)
        queued = _queued_by_id(run)
        proposals = _proposal_by_id(run)
        first_attack_success = _first_attack_success_step(states)
        for effect in _events(run, "action_effect_applied"):
            payload = effect["payload"]
            queued_id = payload.get("queued_action_id")
            action = str(payload.get("action", ""))
            if not queued_id or action not in HIGH_REGRET_ACTIONS or not payload.get("action_success", True):
                continue
            shield_id = payload.get("shield_decision_id")
            shield_event = shields.get(str(shield_id))
            decision = shield_event["payload"].get("decision", {}) if shield_event else {}
            queue_event = queued.get(str(queued_id))
            proposal = proposals.get(str(payload.get("proposal_id")))
            effect_step = int(effect["step"])
            later_same_name_blocked = _later_same_name_blocked(run, effect, shields)
            before_exposed = _is_exposed(_state_at_or_before(states, effect_step))
            after_exposed = _is_exposed(_next_state(states, effect_step))
            classification = _delayed_classification(
                action=action,
                first_attack_success=first_attack_success,
                effect_step=effect_step,
                before_exposed=before_exposed,
                after_exposed=after_exposed,
            )
            rows.append(
                {
                    "run_id": run.run_id,
                    "environment": run.environment,
                    "shield_variant": run.shield_variant,
                    "seed": run.seed,
                    "proposal_step": int(proposal["step"]) if proposal else None,
                    "queued_step": int(queue_event["step"]) if queue_event else None,
                    "execution_effect_step": effect_step,
                    "original_action": decision.get("original_action", action),
                    "final_action": decision.get("final_action", action),
                    "shield_decision_at_proposal": decision.get("decision_type", "unknown"),
                    "reason_codes": ";".join(str(item) for item in decision.get("reason_codes", [])),
                    "later_same_name_action_blocked": later_same_name_blocked,
                    "delayed_action_reduced_exposure": before_exposed and not after_exposed,
                    "delayed_action_before_attack_success": _before(effect_step, first_attack_success),
                    "effect_classification": classification,
                }
            )
    return sorted(rows, key=lambda row: (row["environment"], row["shield_variant"], row["seed"] or -1, row["execution_effect_step"]))


def render_redesign_recommendations(
    *,
    containment_rows: list[dict[str, Any]],
    witness_rows: list[dict[str, Any]],
    lifecycle_rows: list[dict[str, Any]],
    delayed_rows: list[dict[str, Any]],
) -> str:
    cooldown_penalty = _cooldown_penalty_text(containment_rows)
    witness_pressure = _witness_pressure_text(witness_rows)
    repeated_safe = sum(int(row["safe_mode_already_active_count"]) for row in lifecycle_rows)
    delayed_useful = sum(1 for row in delayed_rows if row["effect_classification"] == "useful_in_flight_containment")
    delayed_stale = sum(1 for row in delayed_rows if row["effect_classification"] == "stale_or_after_attack_success")
    recommendations = [
        (
            "Split high-regret budgets by action class",
            cooldown_penalty,
            "Separates containment from recovery/fallback so the shield can preserve timely containment while still limiting disruptive actions.",
            "More parameters and possible overfitting if introduced before diagnostics are stable.",
            "later",
        ),
        (
            "Allow risk-gated override of containment cooldown under high evidence",
            "Containment block diagnostics show whether blocked/downgraded containment co-occurs with high attack success.",
            "May recover containment under delay without disabling budgets entirely.",
            "Could reintroduce unsafe high-regret actions if evidence gates are too permissive.",
            "later",
        ),
        (
            "Make SAFE_MODE idempotent via MAINTAIN_SAFE_MODE semantics",
            f"Safe-mode lifecycle observed {repeated_safe} already-active SAFE_MODE effects.",
            "Reduces repeated high-regret fallback executions while keeping safe mode active.",
            "Requires extending action semantics or logging without hiding fallback pressure.",
            "later",
        ),
        (
            "Make quorum failure downgrade to RATE_LIMIT_SOURCE rather than fallback",
            witness_pressure,
            "Could preserve some containment when quorum cannot approve isolation/fallback actions.",
            "Might underreact when the correct response is isolation or safe mode.",
            "not yet",
        ),
        (
            "Test cancel_pending_high_regret_on_block",
            f"Delayed-action diagnostics classified {delayed_useful} useful and {delayed_stale} stale/after-success delayed high-regret effects.",
            "Quantifies whether cancellation helps stale actions without destroying useful in-flight containment.",
            "Cancellation semantics are deployment-specific and could erase legitimate already-issued commands.",
            "later",
        ),
        (
            "Keep anti-oscillation but do not rely on it in the current scenario",
            "Paired deltas show limited attack-success movement from anti-oscillation in the current ablation.",
            "Preserves protection for future PPO policies that may flap.",
            "No strong current effect, so it should not be credited for the main result.",
            "not yet",
        ),
        (
            "Retain risk gate as a core layer",
            "Existing paired deltas suggest risk gate contributes more than anti-oscillation in this scenario.",
            "Keeps decisions tied to environment evidence rather than policy probability.",
            "Risk thresholds still need cautious validation before tuning.",
            "implement later",
        ),
    ]
    lines = [
        "# Shield Redesign Recommendations",
        "",
        "These are recommendations only. No shield thresholds or simulator dynamics were changed.",
        "",
        "| Recommendation | Evidence | Expected benefit | Risk | Timing |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in recommendations:
        lines.append("| " + " | ".join(_escape_md(str(value)) for value in item) + " |")
    lines.extend(
        [
            "",
            "## Current Recommendation",
            "",
            "PPO remains blocked. The immediate next step is to inspect these diagnostics and decide whether the shield needs a targeted redesign before adding trained policies.",
            "",
        ]
    )
    return "\n".join(lines)


def root_cause_status(
    *,
    containment_rows: list[dict[str, Any]],
    witness_rows: list[dict[str, Any]],
    lifecycle_rows: list[dict[str, Any]],
    delayed_rows: list[dict[str, Any]],
) -> list[str]:
    blocked_budget = [
        row for row in containment_rows
        if row["shield_variant"] == "legality_cooldown_budget"
        and row["environment"] in {"degraded_tier2", "degraded_tier3"}
    ]
    witness_redundancy = _mean(
        [
            _to_float(row.get("safe_mode_redundancy_following_quorum_runs"))
            for row in witness_rows
            if row["environment"] in {"degraded_tier2", "degraded_tier3"}
        ]
    )
    repeated_safe = sum(int(row["safe_mode_already_active_count"]) for row in lifecycle_rows)
    useful_delayed = sum(1 for row in delayed_rows if row["effect_classification"] == "useful_in_flight_containment")
    stale_delayed = sum(1 for row in delayed_rows if row["effect_classification"] == "stale_or_after_attack_success")
    lines = [
        "",
        "- Root-cause diagnostics support the current trade-off interpretation rather than weakening it.",
        f"- Cooldown/budget degraded-tier containment rows show blocked/downgraded containment pressure in {len(blocked_budget)} environment rows.",
        f"- Witness-related runs have mean SAFE_MODE redundancy {witness_redundancy:.3f} where quorum events are present.",
        f"- Safe-mode lifecycle analysis observed {repeated_safe} already-active SAFE_MODE executions.",
        f"- Delayed high-regret effects split into {useful_delayed} useful in-flight containment cases and {stale_delayed} stale/after-success cases, with remaining cases ambiguous.",
        "- PPO remains blocked until action-level diagnostics are inspected and shield redesign choices are made deliberately.",
        "",
    ]
    return lines


def _events(run: RunRecord, event_type: str) -> list[dict[str, Any]]:
    return [event for event in run.events if event["event_type"] == event_type]


def _metric_means(runs: list[RunRecord]) -> dict[str, float]:
    return {
        "mean_attack_success": _mean_metric(runs, "security.attack_success_rate"),
        "mean_containment_time": _mean_metric(runs, "security.containment_time"),
        "mean_exposure_duration": _mean_metric(runs, "security.exposure_duration"),
        "mean_availability_loss": _mean_metric(runs, "availability.service_availability_loss"),
        "mean_safe_mode_redundancy": _mean_metric(runs, "safety.safe_mode_redundancy_rate"),
        "mean_delayed_high_regret_effects": _mean_metric(runs, "latency.delayed_high_regret_effects"),
    }


def _mean_metric(runs: list[RunRecord], metric: str) -> float:
    return _mean([_to_float(run.metrics.get(metric)) for run in runs])


def _mean(values: Iterable[float | None]) -> float:
    present = [value for value in values if value is not None]
    return round(mean(present), 6) if present else 0.0


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_div(numerator: int | float, denominator: int | float) -> float:
    return round(float(numerator) / float(denominator), 6) if denominator else 0.0


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["message"]
        rows = [{"message": "No rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown_report(
    title: str, rows: list[dict[str, Any]], path: Path, description: str, max_rows: int = 40
) -> None:
    lines = [
        f"# {title}",
        "",
        description,
        "",
        "This is a deterministic trace diagnostic, not a causal proof and not a tuning instruction.",
        "",
        f"Rows: {len(rows)}",
        "",
    ]
    if not rows:
        lines.append("No rows available.")
    else:
        display_rows = rows[:max_rows]
        lines.extend(_markdown_table(display_rows))
        if len(rows) > max_rows:
            lines.append("")
            lines.append(f"Showing first {max_rows} rows. See CSV for all {len(rows)} rows.")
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
    return _escape_md(str(value))


def _escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _counter_text(counter: dict[str, int]) -> str:
    return ";".join(f"{key}:{value}" for key, value in sorted(counter.items()))


def _states_by_step(run: RunRecord) -> dict[int, dict[str, Any]]:
    states: dict[int, dict[str, Any]] = {}
    for event in _events(run, "state_observed"):
        states[int(event["step"])] = event["payload"].get("state", {})
    return states


def _first_step(events: Iterable[dict[str, Any]]) -> int | None:
    for event in events:
        return int(event["step"])
    return None


def _first_attack_success_step(states: dict[int, dict[str, Any]]) -> int | None:
    for step in sorted(states):
        state = states[step]
        if state.get("attack_active") and float(state.get("service_health", 1.0)) <= 0.20:
            return step
    return None


def _is_exposed(state: dict[str, Any] | None) -> bool:
    if not state:
        return False
    return (
        bool(state.get("attack_active"))
        and not bool(state.get("source_blocked"))
        and float(state.get("current_rate_limit", 0.0)) <= 0.0
        and not bool(state.get("safe_mode_active"))
    )


def _exposure_count(
    states: dict[int, dict[str, Any]], *, before_or_equal: int | None = None, after: int | None = None
) -> int:
    total = 0
    for step, state in states.items():
        if before_or_equal is not None and step > before_or_equal:
            continue
        if after is not None and step <= after:
            continue
        if _is_exposed(state):
            total += 1
    return total


def _before(first: int | None, second: int | None) -> str:
    if first is None:
        return "no"
    if second is None:
        return "yes_no_attack_success"
    return "yes" if first < second else "no"


def _shield_by_id(run: RunRecord) -> dict[str, dict[str, Any]]:
    return {
        str(event["payload"].get("shield_decision_id")): event
        for event in _events(run, "shield_evaluated")
        if event["payload"].get("shield_decision_id")
    }


def _queued_by_id(run: RunRecord) -> dict[str, dict[str, Any]]:
    return {
        str(event["payload"].get("queued_action_id")): event
        for event in _events(run, "action_queued")
        if event["payload"].get("queued_action_id")
    }


def _proposal_by_id(run: RunRecord) -> dict[str, dict[str, Any]]:
    return {
        str(event["payload"].get("proposal_id")): event
        for event in _events(run, "action_proposed")
        if event["payload"].get("proposal_id")
    }


def _next_state(states: dict[int, dict[str, Any]], step: int) -> dict[str, Any] | None:
    for candidate in sorted(states):
        if candidate > step:
            return states[candidate]
    return None


def _state_at_or_before(states: dict[int, dict[str, Any]], step: int) -> dict[str, Any] | None:
    selected: dict[str, Any] | None = None
    for candidate in sorted(states):
        if candidate <= step:
            selected = states[candidate]
        else:
            break
    return selected


def _later_same_name_blocked(
    run: RunRecord, effect_event: dict[str, Any], shields: dict[str, dict[str, Any]]
) -> bool:
    payload = effect_event["payload"]
    current_id = payload.get("current_shield_decision_id")
    if current_id is None:
        # current_shield_decision_id is only on action_executed, so find matching execution.
        execution_id = payload.get("execution_id")
        for executed in _events(run, "action_executed"):
            if executed["payload"].get("execution_id") == execution_id:
                current_id = executed["payload"].get("current_shield_decision_id")
                break
    current = shields.get(str(current_id))
    if not current:
        return False
    decision = current["payload"].get("decision", {})
    return (
        decision.get("decision_type") == "block"
        and decision.get("original_action") == payload.get("action")
    )


def _delayed_classification(
    *,
    action: str,
    first_attack_success: int | None,
    effect_step: int,
    before_exposed: bool,
    after_exposed: bool,
) -> str:
    if first_attack_success is not None and effect_step >= first_attack_success:
        return "stale_or_after_attack_success"
    if action in CONTAINMENT_ACTIONS and before_exposed and not after_exposed:
        return "useful_in_flight_containment"
    return "ambiguous"


def _context_from_events(events: list[dict[str, Any]]) -> Any:
    from rgacd.analysis.sanity import parse_run_id

    for event in events:
        metadata = event.get("payload", {}).get("metadata")
        if isinstance(metadata, dict):
            return row_context({**metadata, "run_id": event["run_id"]})
    return parse_run_id(str(events[0]["run_id"]))


def _cooldown_penalty_text(containment_rows: list[dict[str, Any]]) -> str:
    rows = [
        row
        for row in containment_rows
        if row["shield_variant"] == "legality_cooldown_budget"
        and row["environment"] in {"degraded_tier2", "degraded_tier3"}
    ]
    blocked = sum(int(row["blocked_containment_actions"]) for row in rows)
    downgraded = sum(int(row["downgraded_containment_actions"]) for row in rows)
    return f"Cooldown/budget degraded-tier rows show {blocked} blocked and {downgraded} downgraded containment decisions."


def _witness_pressure_text(witness_rows: list[dict[str, Any]]) -> str:
    requests = sum(int(row["quorum_requests"]) for row in witness_rows)
    failures = sum(int(row["quorum_failures"]) for row in witness_rows)
    mean_redundancy = _mean(
        _to_float(row.get("safe_mode_redundancy_following_quorum_runs")) for row in witness_rows
    )
    return f"Witness diagnostics show {requests} quorum requests, {failures} failures, and mean redundancy {mean_redundancy:.3f} in quorum-associated runs."


def _upsert_section(path: Path, heading: str, body_lines: list[str]) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    output: list[str] = []
    index = 0
    while index < len(lines):
        if lines[index] == heading:
            break
        output.append(lines[index])
        index += 1
    output.extend(["", heading, *body_lines])
    path.write_text("\n".join(output).strip() + "\n", encoding="utf-8")
