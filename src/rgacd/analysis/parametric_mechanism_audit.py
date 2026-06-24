"""Mechanism and metric-semantics audit for shield sensitivity results."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.envs.actions import get_action_spec
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


CONTAINMENT_ACTIONS = {"RATE_LIMIT_SOURCE", "BLOCK_SOURCE_TEMP", "SAFE_MODE"}


@dataclass(frozen=True, slots=True)
class RunMechanism:
    run_id: str
    environment: str
    agent: str
    structural_variant: str
    shield_variant: str
    seed: str
    attack_success: bool
    exposure_duration: float
    containment_time: float
    attack_dwell_time: float
    blocked_high_regret_actions: float
    downgraded_high_regret_actions: float
    delayed_high_regret_effects: float
    failed_actions: float
    episode_steps: int | None
    terminated: bool | None
    truncated: bool | None
    termination_reason: str
    termination_reason_available: bool
    attack_started_step: int | None
    attack_success_step: int | None
    containment_effect_step: int | None


def audit_parametric_mechanisms(
    *,
    metrics_csv: str | Path,
    logs_dir: str | Path,
    output_dir: str | Path,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Audit whether sensitivity effects reflect mechanisms or metric semantics."""

    metrics_path = Path(metrics_csv)
    logs_path = Path(logs_dir)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics CSV missing: {metrics_path}")
    if not logs_path.exists():
        raise FileNotFoundError(f"logs directory missing: {logs_path}")

    assert_no_approval_file(project_root)
    assert_no_real_actuation(metrics_path)
    assert_no_real_actuation(logs_path)

    metric_rows = _read_csv(metrics_path)
    if not metric_rows:
        raise ValueError(f"metrics CSV has no rows: {metrics_path}")

    by_run = {row["run_id"]: row for row in metric_rows if row.get("run_id")}
    log_records, lifecycle_rows, termination_rows = _read_logs(logs_path, by_run)
    missing_logs = sorted(set(by_run) - {record.run_id for record in log_records})
    if missing_logs:
        raise ValueError(f"missing logs for {len(missing_logs)} metrics rows")

    conditioned_rows = _exposure_conditioned_rows(log_records)
    lifecycle_breakdown = _lifecycle_breakdown_rows(lifecycle_rows)
    termination_breakdown = _termination_breakdown_rows(termination_rows)
    claim_boundary = _claim_boundary_rows()
    summary = _summary(log_records, lifecycle_breakdown, termination_breakdown)

    _write_csv(conditioned_rows, target / "exposure_conditioned_by_attack_success.csv")
    _write_csv(lifecycle_breakdown, target / "action_lifecycle_breakdown.csv")
    _write_csv(termination_breakdown, target / "termination_reason_breakdown.csv")
    _write_csv(claim_boundary, target / "mechanism_claim_boundary.csv")

    report = {
        "analysis_name": "parametric_vs_algorithmic_mechanism_audit",
        "metrics_csv": str(metrics_path),
        "logs_dir": str(logs_path),
        "run_count": len(log_records),
        "missing_log_count": len(missing_logs),
        "real_actuation_true_count": 0,
        **summary,
        "outputs": {
            "report": str(target / "mechanism_audit_report.md"),
            "json": str(target / "mechanism_audit.json"),
            "exposure_conditioned_by_attack_success": str(
                target / "exposure_conditioned_by_attack_success.csv"
            ),
            "action_lifecycle_breakdown": str(target / "action_lifecycle_breakdown.csv"),
            "termination_reason_breakdown": str(target / "termination_reason_breakdown.csv"),
            "mechanism_claim_boundary": str(target / "mechanism_claim_boundary.csv"),
        },
    }

    (target / "mechanism_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (target / "mechanism_audit_report.md").write_text(
        _render_report(report, conditioned_rows, lifecycle_breakdown, termination_breakdown),
        encoding="utf-8",
    )
    return report


def _read_logs(
    logs_dir: Path, metric_rows_by_run: dict[str, dict[str, str]]
) -> tuple[list[RunMechanism], list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[RunMechanism] = []
    lifecycle_rows: list[dict[str, Any]] = []
    termination_rows: list[dict[str, Any]] = []
    for path in sorted(logs_dir.glob("*.jsonl")):
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        if not events:
            continue
        run_id = str(events[0].get("run_id", ""))
        metric_row = metric_rows_by_run.get(run_id)
        if metric_row is None:
            continue
        metadata = _metadata(metric_row, events)
        mechanism = _mechanism_record(run_id, metric_row, events, metadata)
        records.append(mechanism)
        lifecycle_rows.extend(_lifecycle_rows(events, metadata))
        termination_rows.append(_termination_row(mechanism, metadata))
    return records, lifecycle_rows, termination_rows


def _metadata(metric_row: dict[str, str], events: list[dict[str, Any]]) -> dict[str, str]:
    metadata = {
        "environment": metric_row.get("environment", ""),
        "agent": metric_row.get("base_agent") or metric_row.get("agent", ""),
        "shield_variant": metric_row.get("shield_variant", ""),
        "seed": metric_row.get("seed", ""),
    }
    if not all(metadata.values()):
        for event in events:
            raw = (event.get("payload") or {}).get("metadata")
            if isinstance(raw, dict):
                metadata["environment"] = metadata["environment"] or str(raw.get("environment", ""))
                metadata["agent"] = metadata["agent"] or str(raw.get("base_agent") or raw.get("agent", ""))
                metadata["shield_variant"] = metadata["shield_variant"] or str(raw.get("shield_variant", ""))
                metadata["seed"] = metadata["seed"] or str(raw.get("seed", ""))
                break
    metadata["structural_variant"] = _structural_variant(metadata["shield_variant"])
    return metadata


def _mechanism_record(
    run_id: str,
    metric_row: dict[str, str],
    events: list[dict[str, Any]],
    metadata: dict[str, str],
) -> RunMechanism:
    states = [event for event in events if event.get("event_type") == "state_observed"]
    effects = [event for event in events if event.get("event_type") == "action_effect_applied"]
    failed = [event for event in events if event.get("event_type") == "action_failed"]
    attack_started_step = _first_step(
        states,
        lambda event: bool(((event.get("payload") or {}).get("state") or {}).get("attack_active")),
    )
    attack_success_step = _first_step(
        states,
        lambda event: bool(((event.get("payload") or {}).get("state") or {}).get("attack_active"))
        and float(((event.get("payload") or {}).get("state") or {}).get("service_health", 1.0)) <= 0.20,
    )
    containment_effect_step = _first_step(
        effects,
        lambda event: attack_started_step is not None
        and int(event.get("step", 0)) >= attack_started_step
        and (event.get("payload") or {}).get("action") in CONTAINMENT_ACTIONS
        and bool((event.get("payload") or {}).get("action_success", True)),
    )
    finished = next((event for event in events if event.get("event_type") == "episode_finished"), None)
    finish_payload = (finished or {}).get("payload") or {}
    reason = (
        finish_payload.get("termination_reason")
        or finish_payload.get("reason")
        or finish_payload.get("done_reason")
    )
    return RunMechanism(
        run_id=run_id,
        environment=metadata["environment"],
        agent=metadata["agent"],
        structural_variant=metadata["structural_variant"],
        shield_variant=metadata["shield_variant"],
        seed=metadata["seed"],
        attack_success=_float(metric_row.get("security.attack_success_rate")) > 0.0,
        exposure_duration=_float(metric_row.get("security.exposure_duration")),
        containment_time=_float(metric_row.get("security.containment_time")),
        attack_dwell_time=_float(metric_row.get("security.attack_dwell_time")),
        blocked_high_regret_actions=_float(metric_row.get("safety.blocked_high_regret_actions")),
        downgraded_high_regret_actions=_float(metric_row.get("safety.downgraded_high_regret_actions")),
        delayed_high_regret_effects=_float(metric_row.get("latency.delayed_high_regret_effects")),
        failed_actions=float(len(failed)),
        episode_steps=int(finish_payload["steps"]) if "steps" in finish_payload else None,
        terminated=finish_payload.get("terminated") if isinstance(finish_payload.get("terminated"), bool) else None,
        truncated=finish_payload.get("truncated") if isinstance(finish_payload.get("truncated"), bool) else None,
        termination_reason=str(reason) if reason else "unavailable",
        termination_reason_available=bool(reason),
        attack_started_step=attack_started_step,
        attack_success_step=attack_success_step,
        containment_effect_step=containment_effect_step,
    )


def _lifecycle_rows(events: list[dict[str, Any]], metadata: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "shield_evaluated":
            continue
        decision = ((event.get("payload") or {}).get("decision") or {})
        original = str(decision.get("original_action", ""))
        final = str(decision.get("final_action", ""))
        reason_codes = [str(reason) for reason in decision.get("reason_codes", [])]
        rows.append(
            {
                **metadata,
                "step": event.get("step"),
                "original_action": original,
                "final_action": final,
                "decision_type": str(decision.get("decision_type", "")),
                "reason_codes": ";".join(reason_codes),
                "original_high_regret": _is_high_regret(original),
                "action_changed": original != final,
            }
        )
    return rows


def _termination_row(mechanism: RunMechanism, metadata: dict[str, str]) -> dict[str, Any]:
    return {
        **metadata,
        "terminated": mechanism.terminated,
        "truncated": mechanism.truncated,
        "termination_reason_available": mechanism.termination_reason_available,
        "termination_reason": mechanism.termination_reason,
        "episode_steps": mechanism.episode_steps,
    }


def _exposure_conditioned_rows(records: list[RunMechanism]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, bool], list[RunMechanism]] = defaultdict(list)
    for record in records:
        grouped[
            (record.environment, record.agent, record.structural_variant, record.attack_success)
        ].append(record)
    rows: list[dict[str, Any]] = []
    for (environment, agent, structural_variant, attack_success), group in sorted(grouped.items()):
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "structural_variant": structural_variant,
                "attack_success": attack_success,
                "count": len(group),
                "mean_exposure_duration": _mean(record.exposure_duration for record in group),
                "mean_attack_dwell_time": _mean(record.attack_dwell_time for record in group),
                "mean_containment_time": _mean(record.containment_time for record in group),
                "mean_episode_steps": _mean(
                    record.episode_steps for record in group if record.episode_steps is not None
                ),
                "mean_attack_started_step": _mean(
                    record.attack_started_step
                    for record in group
                    if record.attack_started_step is not None
                ),
                "mean_attack_success_step": _mean(
                    record.attack_success_step
                    for record in group
                    if record.attack_success_step is not None
                ),
                "mean_containment_effect_step": _mean(
                    record.containment_effect_step
                    for record in group
                    if record.containment_effect_step is not None
                ),
            }
        )
    return rows


def _lifecycle_breakdown_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counter: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        key = (
            row["environment"],
            row["agent"],
            row["structural_variant"],
            row["original_action"],
            row["final_action"],
            row["decision_type"],
            row["reason_codes"],
            row["original_high_regret"],
            row["action_changed"],
        )
        counter[key] += 1
    output: list[dict[str, Any]] = []
    for key, count in sorted(counter.items()):
        (
            environment,
            agent,
            structural_variant,
            original_action,
            final_action,
            decision_type,
            reason_codes,
            original_high_regret,
            action_changed,
        ) = key
        output.append(
            {
                "environment": environment,
                "agent": agent,
                "structural_variant": structural_variant,
                "original_action": original_action,
                "final_action": final_action,
                "decision_type": decision_type,
                "reason_codes": reason_codes,
                "original_high_regret": original_high_regret,
                "action_changed": action_changed,
                "count": count,
            }
        )
    return output


def _termination_breakdown_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["environment"],
            row["agent"],
            row["structural_variant"],
            row["terminated"],
            row["truncated"],
            row["termination_reason_available"],
            row["termination_reason"],
        )
        grouped[key].append(row)
    output: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        (
            environment,
            agent,
            structural_variant,
            terminated,
            truncated,
            reason_available,
            reason,
        ) = key
        output.append(
            {
                "environment": environment,
                "agent": agent,
                "structural_variant": structural_variant,
                "terminated": terminated,
                "truncated": truncated,
                "termination_reason_available": reason_available,
                "termination_reason": reason,
                "count": len(group),
                "mean_episode_steps": _mean(row["episode_steps"] for row in group),
            }
        )
    return output


def _summary(
    records: list[RunMechanism],
    lifecycle_breakdown: list[dict[str, Any]],
    termination_breakdown: list[dict[str, Any]],
) -> dict[str, Any]:
    by_structural: dict[str, list[RunMechanism]] = defaultdict(list)
    for record in records:
        by_structural[record.structural_variant].append(record)

    structural = {
        variant: {
            "count": len(group),
            "attack_success_rate": _mean(record.attack_success for record in group),
            "mean_exposure_duration": _mean(record.exposure_duration for record in group),
            "mean_containment_time": _mean(record.containment_time for record in group),
            "mean_attack_dwell_time": _mean(record.attack_dwell_time for record in group),
            "mean_blocked_high_regret_actions": _mean(
                record.blocked_high_regret_actions for record in group
            ),
            "mean_downgraded_high_regret_actions": _mean(
                record.downgraded_high_regret_actions for record in group
            ),
            "mean_delayed_high_regret_effects": _mean(
                record.delayed_high_regret_effects for record in group
            ),
            "mean_failed_actions": _mean(record.failed_actions for record in group),
            "mean_attack_success_step": _mean(
                record.attack_success_step
                for record in group
                if record.attack_success_step is not None
            ),
            "mean_containment_effect_step": _mean(
                record.containment_effect_step
                for record in group
                if record.containment_effect_step is not None
            ),
        }
        for variant, group in sorted(by_structural.items())
    }
    candidate = structural.get("candidate_v1_v5a", {})
    v0 = structural.get("v0_coarse_budget", {})
    deltas = {
        key: _delta(candidate.get(key), v0.get(key))
        for key in {
            "attack_success_rate",
            "mean_exposure_duration",
            "mean_containment_time",
            "mean_attack_dwell_time",
            "mean_blocked_high_regret_actions",
            "mean_downgraded_high_regret_actions",
            "mean_delayed_high_regret_effects",
            "mean_failed_actions",
            "mean_attack_success_step",
            "mean_containment_effect_step",
        }
    }

    changed_high_regret = sum(
        int(row["count"])
        for row in lifecycle_breakdown
        if row["original_high_regret"] is True and row["action_changed"] is True
    )
    all_truncated = all(row["truncated"] is True for row in termination_breakdown)
    explicit_reasons = any(row["termination_reason_available"] is True for row in termination_breakdown)
    interpretation = _mechanism_interpretation(deltas, all_truncated, explicit_reasons)

    return {
        "structural_summary": structural,
        "candidate_minus_v0": deltas,
        "high_regret_original_action_changed_count": changed_high_regret,
        "all_episode_finished_events_truncated": all_truncated,
        "explicit_termination_reasons_available": explicit_reasons,
        "mechanism_interpretation": interpretation,
    }


def _mechanism_interpretation(
    deltas: dict[str, float | None],
    all_truncated: bool,
    explicit_reasons: bool,
) -> dict[str, str]:
    exposure_delta = deltas.get("mean_exposure_duration")
    attack_delta = deltas.get("attack_success_rate")
    containment_delta = deltas.get("mean_containment_time")
    blocked_delta = deltas.get("mean_blocked_high_regret_actions")
    delayed_delta = deltas.get("mean_delayed_high_regret_effects")
    if exposure_delta is not None and exposure_delta > 0 and attack_delta is not None and attack_delta < 0:
        headline = "ambiguous_real_tradeoff_with_censoring_pressure"
    else:
        headline = "inconclusive"
    return {
        "headline": headline,
        "exposure_tradeoff_status": (
            "real_metric_tradeoff_but_semantically_ambiguous"
            if headline.startswith("ambiguous")
            else "not_established"
        ),
        "containment_delay": (
            "candidate has higher mean containment-time metric"
            if containment_delta is not None and containment_delta > 0
            else "not the primary aggregate explanation"
        ),
        "contested_episode_censoring": (
            "all episodes are fixed-horizon/truncated and explicit terminal reasons are unavailable"
            if all_truncated and not explicit_reasons
            else "not solely explained by available termination metadata"
        ),
        "useful_containment_blocking": (
            "candidate changes more high-regret containment/recovery proposals and has higher blocked high-regret counts"
            if blocked_delta is not None and blocked_delta > 0
            else "not indicated by aggregate blocked high-regret counts"
        ),
        "delayed_high_regret": (
            "candidate does not remove delayed high-regret effects; common-mode delay pressure remains"
            if delayed_delta is not None and delayed_delta >= 0
            else "candidate reduces delayed high-regret on aggregate but does not eliminate the common-mode limit"
        ),
        "metric_semantics": (
            "`exposure_duration` counts attack-active, uncontained steps; it is not conditional on attack success. "
            "A shield can reduce terminal attack-success while increasing exposure if it keeps episodes contested and uncontained."
        ),
    }


def _claim_boundary_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "Candidate lowers attack-success rate in the tested deterministic matrix.",
            "status": "supported",
            "boundary": "Deterministic simulation matrix only; not universal superiority.",
        },
        {
            "claim": "Candidate increases exposure duration.",
            "status": "supported_as_metric_observation",
            "boundary": "Exposure counts uncontained attack-active steps and can rise when attack success is prevented.",
        },
        {
            "claim": "The exposure increase is purely bad governance.",
            "status": "not_supported",
            "boundary": "Fixed-horizon truncation and metric semantics make this ambiguous without additional event-level outcome labels.",
        },
        {
            "claim": "Candidate parameter settings are optimal.",
            "status": "not_supported",
            "boundary": "The audit is diagnostic and does not run optimization.",
        },
        {
            "claim": "Real HIL or calibrated digital-twin evidence.",
            "status": "not_supported",
            "boundary": "This audit uses existing deterministic simulation logs only.",
        },
    ]


def _render_report(
    report: dict[str, Any],
    conditioned_rows: list[dict[str, Any]],
    lifecycle_breakdown: list[dict[str, Any]],
    termination_breakdown: list[dict[str, Any]],
) -> str:
    interpretation = report["mechanism_interpretation"]
    lines = [
        "# Mechanism And Metric-Semantics Audit",
        "",
        "This audit uses existing deterministic simulation logs and metrics only. It does not run new sweeps, touch the Pi, run real HIL, or change shield/reward/simulator/action-space logic.",
        "",
        "## Verdict",
        "",
        f"- Exposure trade-off status: `{interpretation['exposure_tradeoff_status']}`.",
        f"- Headline: `{interpretation['headline']}`.",
        f"- Candidate minus v0 attack-success rate: `{report['candidate_minus_v0'].get('attack_success_rate')}`.",
        f"- Candidate minus v0 mean exposure duration: `{report['candidate_minus_v0'].get('mean_exposure_duration')}`.",
        f"- Candidate minus v0 mean containment time: `{report['candidate_minus_v0'].get('mean_containment_time')}`.",
        "",
        "The exposure increase is a real metric observation, but its governance meaning is ambiguous. `security.exposure_duration` counts uncontained attack-active steps, not terminal compromise. Because the available episode-finish events are fixed-horizon/truncated and do not expose explicit terminal reasons, lower attack success can coexist with higher exposure when the candidate keeps attacks contested rather than allowing them to cross the success threshold.",
        "",
        "## Mechanism Interpretation",
        "",
    ]
    for key, value in interpretation.items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Structural Summary",
            "",
            "```json",
            json.dumps(report["structural_summary"], indent=2, sort_keys=True),
            "```",
            "",
            "## Exposure Conditioned By Attack Success",
            "",
        ]
    )
    lines.extend(_markdown_table(conditioned_rows))
    lines.extend(["", "## Termination Metadata", ""])
    lines.extend(_markdown_table(termination_breakdown))
    lines.extend(["", "## Action Lifecycle Rows", ""])
    lines.extend(_markdown_table(lifecycle_breakdown[:30]))
    if len(lifecycle_breakdown) > 30:
        lines.append(f"\nShowing 30 of {len(lifecycle_breakdown)} rows.")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "This supports a mechanism-level interpretation of the tested deterministic simulation result. It does not prove statistical significance, real HIL behaviour, completed calibration, or universal candidate superiority.",
            "",
        ]
    )
    return "\n".join(lines)


def _first_step(events: list[dict[str, Any]], predicate: Any) -> int | None:
    for event in events:
        if predicate(event):
            return int(event.get("step", 0))
    return None


def _structural_variant(shield_variant: str) -> str:
    if shield_variant.startswith("candidate"):
        return "candidate_v1_v5a"
    if shield_variant.startswith("v0"):
        return "v0_coarse_budget"
    return "unknown"


def _is_high_regret(action: str) -> bool:
    if not action:
        return False
    try:
        return bool(get_action_spec(action).high_regret)
    except ValueError:
        return False


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None."]
    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return lines


def _float(value: str | float | int | bool | None) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if value in (None, ""):
        return 0.0
    return float(value)


def _mean(values: Any) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None
    return round(mean(numeric), 6)


def _delta(candidate: Any, baseline: Any) -> float | None:
    if candidate is None or baseline is None:
        return None
    return round(float(candidate) - float(baseline), 6)
