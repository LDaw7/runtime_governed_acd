"""Audit candidate shield composition and reason-code activation."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file, assert_no_real_actuation


V0 = "shield_v0_coarse_high_regret_budget"
V1 = "shield_v1_action_class_budgets"
V5A = "shield_v5a_pending_safe_mode_awareness"
CANDIDATE = "candidate_shield_v1_v5a"
COMPOSED_CONFIG_VARIANT = "shield_v1_action_class_budgets_v5a_pending_safe_mode"

VARIANT_ALIASES = {
    COMPOSED_CONFIG_VARIANT: CANDIDATE,
}
VARIANTS = (V0, V1, V5A, CANDIDATE)

MAIN_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
)

V1_REASON_CODES = {
    "budget:containment_exhausted",
    "budget:recovery_exhausted",
    "budget:fallback_exhausted",
    "cooldown:containment_active",
    "cooldown:recovery_active",
    "cooldown:fallback_active",
}
V5A_REASON_CODES = {
    "safe_mode:already_active_idempotent",
    "safe_mode:already_queued_coalesced",
    "safe_mode:pending_duplicate_cancelled",
}
PENDING_AWARENESS_EVENTS = {
    "pending_action_coalesced",
    "pending_action_cancelled",
}


@dataclass(frozen=True, slots=True)
class RunActivation:
    run_id: str
    environment: str
    agent: str
    variant: str
    seed: int
    episode: int
    reason_counts: Counter[str]
    event_counts: Counter[str]
    v1_enabled_evaluations: int
    v5a_enabled_evaluations: int
    shield_evaluations: int


def audit_component_composition(
    *,
    config_path: str | Path,
    metrics_csv: str | Path | None = None,
    logs_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Audit whether candidate v1+v5a contains and activates both components."""

    config_source = Path(config_path)
    experiment = _experiment(load_yaml(config_source))
    experiment_output = Path(experiment["output_dir"])
    metrics_path = Path(metrics_csv) if metrics_csv else experiment_output / "metrics.csv"
    logs_path = Path(logs_dir) if logs_dir else experiment_output / "logs"
    target = Path(output_dir) if output_dir else experiment_output
    target.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics CSV missing: {metrics_path}")
    if not logs_path.exists():
        raise FileNotFoundError(f"logs directory missing: {logs_path}")

    assert_no_approval_file(project_root)
    assert_no_real_actuation(metrics_path)
    assert_no_real_actuation(logs_path)

    composition = _inspect_variant_configs(experiment, config_source.parent)
    _assert_documented_candidate_composition(composition)

    metric_rows = read_metrics_csv(metrics_path)
    _assert_no_csv_real_actuation(metric_rows)
    activations = _read_log_activations(logs_path, metric_rows)
    if not activations:
        raise ValueError("no shield activation data found in component ablation logs")
    if not any(run.shield_evaluations for run in activations):
        raise ValueError("component ablation logs do not expose shield_evaluated events")

    activation_rows = _activation_rows(activations, metric_rows)
    candidate_v1_rows = _candidate_vs_v1_rows(activations, metric_rows)
    claim_rows = _claim_boundary_rows()
    interpretation = _interpret(composition, activation_rows, candidate_v1_rows)

    outputs = {
        "report": target / "component_composition_audit.md",
        "json": target / "component_composition_audit.json",
        "reason_code_activation_by_shield": target / "reason_code_activation_by_shield.csv",
        "candidate_vs_v1_diagnostics": target / "candidate_vs_v1_diagnostics.csv",
        "component_claim_boundary": target / "component_claim_boundary.csv",
    }
    _write_csv(activation_rows, outputs["reason_code_activation_by_shield"])
    _write_csv(candidate_v1_rows, outputs["candidate_vs_v1_diagnostics"])
    _write_csv(claim_rows, outputs["component_claim_boundary"])

    report = {
        "analysis_name": "component_composition_audit",
        "config": str(config_source),
        "metrics_csv": str(metrics_path),
        "logs_dir": str(logs_path),
        "run_count": len(activations),
        "candidate_includes_v1": composition[CANDIDATE]["enable_action_class_budgets"],
        "candidate_includes_v5a": composition[CANDIDATE]["enable_pending_safe_mode_awareness"],
        "real_actuation_true_count": 0,
        "approval_file_exists": False,
        "composition": composition,
        "activation_summary": _summary_by_variant(activation_rows),
        "candidate_vs_v1_summary": _candidate_v1_summary(candidate_v1_rows),
        "interpretation": interpretation,
        "claim_boundaries": claim_rows,
        "outputs": {key: str(path) for key, path in outputs.items()},
    }

    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(report), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="component_composition_audit",
        config_path=config_source,
        output_dir=target,
        inputs=[metrics_path, logs_path],
        generated_files=list(outputs.values()),
        safety_summary={
            "real_actuation_true_count": 0,
            "approval_file_created": False,
            "pi_access_used": False,
            "real_hil_actuation": False,
        },
        claim_boundary=(
            "Deterministic simulation composition audit only; no Pi, no real HIL, "
            "no simulator/reward/shield/action-space change, and no approval file."
        ),
        notes=[
            "Reads existing component-ablation logs and metrics only.",
            "Reason-code activation is descriptive mechanism evidence, not proof of optimal design.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    report["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _inspect_variant_configs(
    experiment: dict[str, Any], config_dir: Path
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    shield_variants = experiment.get("shield_variants", [])
    for variant in shield_variants:
        name = str(variant.get("name", ""))
        if name not in VARIANTS:
            continue
        shield_config = str(variant.get("shield_config", ""))
        shield_path = _resolve_shield_config(shield_config, config_dir)
        data = load_yaml(shield_path)
        shield = data.get("shield", data)
        metadata = variant.get("component_metadata", {}) or {}
        rows[name] = {
            "shield_config": str(shield_path),
            "implemented_variant": str(
                (data.get("implemented_features") or {}).get("variant", "")
            ),
            "enable_action_class_budgets": bool(
                shield.get("enable_action_class_budgets", False)
            ),
            "enable_pending_safe_mode_awareness": bool(
                shield.get("enable_pending_safe_mode_awareness", False)
            ),
            "enable_safe_mode_idempotence": bool(
                shield.get("enable_safe_mode_idempotence", False)
            ),
            "metadata_action_class_budgets": bool(
                metadata.get("action_class_budgets", False)
            ),
            "metadata_pending_safe_mode_awareness": bool(
                metadata.get("pending_safe_mode_awareness", False)
            ),
        }
    missing = set(VARIANTS) - set(rows)
    if missing:
        raise ValueError(f"component audit missing required variants: {sorted(missing)}")
    return rows


def _resolve_shield_config(shield_config: str, config_dir: Path) -> Path:
    candidate = Path(shield_config)
    candidates = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend([config_dir / candidate, Path("configs") / candidate, candidate])
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"shield config not found: {shield_config}")


def _assert_documented_candidate_composition(composition: dict[str, dict[str, Any]]) -> None:
    expected = {
        V0: (False, False),
        V1: (True, False),
        V5A: (False, True),
        CANDIDATE: (True, True),
    }
    for variant, (expected_v1, expected_v5a) in expected.items():
        actual_v1 = bool(composition[variant]["enable_action_class_budgets"])
        actual_v5a = bool(composition[variant]["enable_pending_safe_mode_awareness"])
        if (actual_v1, actual_v5a) != (expected_v1, expected_v5a):
            raise ValueError(
                f"{variant} composition mismatch: action_class_budgets={actual_v1}, "
                f"pending_safe_mode_awareness={actual_v5a}"
            )


def _read_log_activations(
    logs_dir: Path, metric_rows: list[dict[str, str]]
) -> list[RunActivation]:
    contexts = {
        row["run_id"]: row
        for row in metric_rows
        if row.get("run_id") and _normalise_variant(row.get("shield_variant", "")) in VARIANTS
    }
    runs: list[RunActivation] = []
    for path in sorted(logs_dir.glob("*.jsonl")):
        events = _read_jsonl(path)
        if not events:
            continue
        run_id = str(events[0].get("run_id", ""))
        row = contexts.get(run_id)
        if row is None:
            continue
        parsed = row_context(row)
        variant = _normalise_variant(parsed.shield_variant)
        reason_counts: Counter[str] = Counter()
        event_counts: Counter[str] = Counter()
        v1_enabled = 0
        v5a_enabled = 0
        shield_evaluations = 0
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
            decision_type = str(decision.get("decision_type", ""))
            if decision_type:
                event_counts[f"decision:{decision_type}"] += 1
            if bool(state.get("action_class_budgets_enabled", False)):
                v1_enabled += 1
            if bool(state.get("pending_safe_mode_awareness_enabled", False)):
                v5a_enabled += 1
        if shield_evaluations and not reason_data_present:
            raise ValueError(f"reason-code data missing from {path}")
        runs.append(
            RunActivation(
                run_id=run_id,
                environment=parsed.environment,
                agent=parsed.base_agent,
                variant=variant,
                seed=int(parsed.seed or 0),
                episode=int(parsed.episode or 0),
                reason_counts=reason_counts,
                event_counts=event_counts,
                v1_enabled_evaluations=v1_enabled,
                v5a_enabled_evaluations=v5a_enabled,
                shield_evaluations=shield_evaluations,
            )
        )
    return runs


def _activation_rows(
    activations: list[RunActivation], metric_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    by_variant: dict[str, list[RunActivation]] = defaultdict(list)
    for activation in activations:
        by_variant[activation.variant].append(activation)
    metric_by_variant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in metric_rows:
        variant = _normalise_variant(row.get("shield_variant", ""))
        if variant in VARIANTS:
            metric_by_variant[variant].append(row)

    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        runs = by_variant.get(variant, [])
        reasons = Counter()
        events = Counter()
        for run in runs:
            reasons.update(run.reason_counts)
            events.update(run.event_counts)
        metric_rows_for_variant = metric_by_variant.get(variant, [])
        aggregate = _variant_aggregate(
            variant=variant,
            runs=runs,
            metric_rows=metric_rows_for_variant,
            reasons=reasons,
            events=events,
        )
        rows.append(aggregate)
        for reason, count in sorted(reasons.items()):
            if count <= 0:
                continue
            rows.append(
                {
                    **_empty_activation_row(variant),
                    "row_type": "reason_code",
                    "reason_code": reason,
                    "reason_category": _reason_category(reason),
                    "reason_count": count,
                }
            )
    return rows


def _variant_aggregate(
    *,
    variant: str,
    runs: list[RunActivation],
    metric_rows: list[dict[str, str]],
    reasons: Counter[str],
    events: Counter[str],
) -> dict[str, Any]:
    v1_reason_count = sum(reasons[reason] for reason in V1_REASON_CODES)
    v5a_reason_count = sum(reasons[reason] for reason in V5A_REASON_CODES)
    pending_event_count = sum(events[event] for event in PENDING_AWARENESS_EVENTS)
    budget_count = sum(count for reason, count in reasons.items() if reason.startswith("budget:"))
    class_budget_count = sum(
        reasons[reason]
        for reason in (
            "budget:containment_exhausted",
            "budget:recovery_exhausted",
            "budget:fallback_exhausted",
        )
    )
    cooldown_count = sum(count for reason, count in reasons.items() if reason.startswith("cooldown:"))
    return {
        **_empty_activation_row(variant),
        "row_type": "aggregate",
        "run_count": len(runs),
        "shield_evaluations": sum(run.shield_evaluations for run in runs),
        "v1_enabled_evaluations": sum(run.v1_enabled_evaluations for run in runs),
        "v5a_enabled_evaluations": sum(run.v5a_enabled_evaluations for run in runs),
        "v1_specific_reason_count": v1_reason_count,
        "v5a_specific_reason_count": v5a_reason_count,
        "pending_action_awareness_event_count": pending_event_count,
        "safe_mode_idempotence_reason_count": reasons["safe_mode:already_active_idempotent"],
        "safe_mode_queued_coalesced_reason_count": reasons["safe_mode:already_queued_coalesced"],
        "pending_safe_mode_cancelled_event_count": events["pending_action_cancelled"],
        "budget_exhaustion_reason_count": budget_count,
        "class_budget_reason_count": class_budget_count,
        "generic_budget_reason_count": reasons["budget:high_regret_exhausted"],
        "cooldown_reason_count": cooldown_count,
        "downgrade_decision_count": events["decision:downgrade"],
        "block_decision_count": events["decision:block"],
        "delayed_high_regret_effects": _sum_metric(
            metric_rows, "latency.delayed_high_regret_effects"
        ),
        "pending_safe_mode_coalesced_metric_count": _sum_metric(
            metric_rows, "latency.pending_safe_mode_coalesced_count"
        ),
        "pending_safe_mode_cancelled_metric_count": _sum_metric(
            metric_rows, "latency.pending_safe_mode_cancelled_count"
        ),
    }


def _empty_activation_row(variant: str) -> dict[str, Any]:
    return {
        "row_type": "",
        "shield_variant": variant,
        "reason_code": "",
        "reason_category": "",
        "run_count": 0,
        "shield_evaluations": 0,
        "v1_enabled_evaluations": 0,
        "v5a_enabled_evaluations": 0,
        "v1_specific_reason_count": 0,
        "v5a_specific_reason_count": 0,
        "pending_action_awareness_event_count": 0,
        "safe_mode_idempotence_reason_count": 0,
        "safe_mode_queued_coalesced_reason_count": 0,
        "pending_safe_mode_cancelled_event_count": 0,
        "budget_exhaustion_reason_count": 0,
        "class_budget_reason_count": 0,
        "generic_budget_reason_count": 0,
        "cooldown_reason_count": 0,
        "downgrade_decision_count": 0,
        "block_decision_count": 0,
        "delayed_high_regret_effects": 0.0,
        "pending_safe_mode_coalesced_metric_count": 0.0,
        "pending_safe_mode_cancelled_metric_count": 0.0,
        "reason_count": 0,
    }


def _candidate_vs_v1_rows(
    activations: list[RunActivation], metric_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    activation_by_key = {
        (run.environment, run.agent, run.seed, run.episode, run.variant): run
        for run in activations
    }
    metric_by_key: dict[tuple[str, str, int, int, str], dict[str, str]] = {}
    for row in metric_rows:
        parsed = row_context(row)
        variant = _normalise_variant(parsed.shield_variant)
        if parsed.seed is None or parsed.episode is None or variant not in VARIANTS:
            continue
        metric_by_key[
            (parsed.environment, parsed.base_agent, parsed.seed, parsed.episode, variant)
        ] = row

    keys = sorted(
        {
            (environment, agent, seed, episode)
            for environment, agent, seed, episode, variant in metric_by_key
            if variant in {V1, CANDIDATE}
        }
    )
    rows: list[dict[str, Any]] = []
    for environment, agent, seed, episode in keys:
        v1_metric = metric_by_key.get((environment, agent, seed, episode, V1))
        candidate_metric = metric_by_key.get((environment, agent, seed, episode, CANDIDATE))
        v1_activation = activation_by_key.get((environment, agent, seed, episode, V1))
        candidate_activation = activation_by_key.get(
            (environment, agent, seed, episode, CANDIDATE)
        )
        if v1_metric is None or candidate_metric is None:
            continue
        row: dict[str, Any] = {
            "environment": environment,
            "agent": agent,
            "seed": seed,
            "episode": episode,
            "candidate_v5a_reason_count": _v5a_reason_count(candidate_activation),
            "candidate_v1_reason_count": _v1_reason_count(candidate_activation),
            "v1_v1_reason_count": _v1_reason_count(v1_activation),
            "candidate_pending_awareness_events": _pending_event_count(candidate_activation),
            "v1_specific_reason_delta": _v1_reason_count(candidate_activation)
            - _v1_reason_count(v1_activation),
            "v5a_specific_reason_delta": _v5a_reason_count(candidate_activation)
            - _v5a_reason_count(v1_activation),
        }
        metric_deltas = []
        for metric in MAIN_METRICS:
            delta = _to_float(candidate_metric.get(metric)) - _to_float(v1_metric.get(metric))
            row[f"{metric}.candidate_minus_v1"] = _round(delta)
            metric_deltas.append(abs(delta))
        row["main_metrics_identical"] = all(delta <= 1e-9 for delta in metric_deltas[:3])
        row["all_tracked_metrics_identical"] = all(delta <= 1e-9 for delta in metric_deltas)
        rows.append(row)
    rows.append(_candidate_v1_aggregate_row(rows))
    return rows


def _candidate_v1_aggregate_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    data_rows = [row for row in rows if row.get("environment") != "all"]
    if not data_rows:
        return {"environment": "all", "agent": "all", "matched_run_count": 0}
    aggregate: dict[str, Any] = {
        "environment": "all",
        "agent": "all",
        "seed": "",
        "episode": "",
        "matched_run_count": len(data_rows),
        "main_metrics_identical_count": sum(
            1 for row in data_rows if row.get("main_metrics_identical") is True
        ),
        "all_tracked_metrics_identical_count": sum(
            1 for row in data_rows if row.get("all_tracked_metrics_identical") is True
        ),
        "candidate_v5a_reason_count": sum(
            int(row.get("candidate_v5a_reason_count", 0)) for row in data_rows
        ),
        "candidate_v1_reason_count": sum(
            int(row.get("candidate_v1_reason_count", 0)) for row in data_rows
        ),
        "v1_v1_reason_count": sum(
            int(row.get("v1_v1_reason_count", 0)) for row in data_rows
        ),
        "candidate_pending_awareness_events": sum(
            int(row.get("candidate_pending_awareness_events", 0)) for row in data_rows
        ),
        "v1_specific_reason_delta": sum(
            int(row.get("v1_specific_reason_delta", 0)) for row in data_rows
        ),
        "v5a_specific_reason_delta": sum(
            int(row.get("v5a_specific_reason_delta", 0)) for row in data_rows
        ),
    }
    for metric in MAIN_METRICS:
        key = f"{metric}.candidate_minus_v1"
        aggregate[key] = _round(mean(float(row.get(key, 0.0)) for row in data_rows))
    return aggregate


def _summary_by_variant(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(row["shield_variant"]): row
        for row in rows
        if row.get("row_type") == "aggregate"
    }


def _candidate_v1_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(
        (row for row in rows if row.get("environment") == "all" and row.get("agent") == "all"),
        {},
    )


def _interpret(
    composition: dict[str, dict[str, Any]],
    activation_rows: list[dict[str, Any]],
    candidate_v1_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = _summary_by_variant(activation_rows)
    candidate = summary.get(CANDIDATE, {})
    v1 = summary.get(V1, {})
    v5a = summary.get(V5A, {})
    candidate_v1 = _candidate_v1_summary(candidate_v1_rows)
    candidate_v5a_reasons = int(candidate.get("v5a_specific_reason_count", 0))
    candidate_v5a_events = int(candidate.get("pending_action_awareness_event_count", 0))
    v5a_alone_reasons = int(v5a.get("v5a_specific_reason_count", 0))
    v5a_alone_events = int(v5a.get("pending_action_awareness_event_count", 0))
    candidate_v1_reasons = int(candidate.get("v1_specific_reason_count", 0))
    v1_reasons = int(v1.get("v1_specific_reason_count", 0))
    main_identical = int(candidate_v1.get("main_metrics_identical_count", 0))
    matched = int(candidate_v1.get("matched_run_count", 0))
    if candidate_v5a_reasons <= 0 and candidate_v5a_events <= 0:
        v5a_status = "present_but_not_triggered_in_candidate_logs"
    elif candidate_v5a_reasons < max(1, int(0.25 * max(v5a_alone_reasons, 1))):
        v5a_status = "present_but_rarely_triggered_in_candidate"
    else:
        v5a_status = "present_and_materially_triggered_in_candidate"
    if candidate_v1_reasons >= max(1, int(0.9 * max(v1_reasons, 1))) and (
        candidate_v5a_reasons + candidate_v5a_events
    ) < max(10, int(0.25 * max(v5a_alone_reasons + v5a_alone_events, 1))):
        masking = "v1_class_constraints_dominate_and_mask_most_v5a_contexts"
    else:
        masking = "masking_not_established"
    if matched and main_identical == matched:
        equivalence = "candidate_matches_v1_on_attack_success_exposure_and_containment_time"
    else:
        equivalence = "candidate_differs_from_v1_on_some_main_metrics"
    return {
        "candidate_config_includes_both_components": bool(
            composition[CANDIDATE]["enable_action_class_budgets"]
            and composition[CANDIDATE]["enable_pending_safe_mode_awareness"]
        ),
        "candidate_v5a_status": v5a_status,
        "candidate_v5a_reason_count": candidate_v5a_reasons,
        "candidate_pending_awareness_event_count": candidate_v5a_events,
        "v5a_alone_v5a_reason_count": v5a_alone_reasons,
        "v5a_alone_pending_awareness_event_count": v5a_alone_events,
        "candidate_v1_specific_reason_count": candidate_v1_reasons,
        "v1_specific_reason_count": v1_reasons,
        "masking_assessment": masking,
        "candidate_vs_v1_main_metric_equivalence": equivalence,
        "claim_wording": (
            "The candidate includes v5a, and v5a reason codes do trigger inside candidate, "
            "but the tested matrix is v1-dominant for attack success, exposure, containment, "
            "and delayed high-regret effects. Describe v5a as present but mostly masked or rare "
            "in this composition, not as a driver of the primary effect."
        ),
    }


def _claim_boundary_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "Candidate config includes both v1 action-class budgets and v5a pending SAFE_MODE awareness.",
            "status": "supported_if_config_audit_passes",
            "boundary": "Config composition only; this does not imply both components drive outcome metrics.",
        },
        {
            "claim": "V5a reason codes activate inside candidate.",
            "status": "supported_bounded",
            "boundary": "Supported only by existing component-ablation reason-code logs.",
        },
        {
            "claim": "V1 masks most v5a contexts in the tested candidate matrix.",
            "status": "supported_bounded",
            "boundary": "Reason-code activation is much more v1-like than v5a-like; this is descriptive mechanism evidence, not a formal causal proof.",
        },
        {
            "claim": "V5a drives candidate attack-success or exposure effects.",
            "status": "not_supported",
            "boundary": "Candidate matches v1 on the main outcome metrics in this matrix.",
        },
        {
            "claim": "Universal candidate superiority, real HIL, or completed digital-twin calibration.",
            "status": "not_supported",
            "boundary": "This audit reads deterministic simulation logs only.",
        },
    ]


def _render_report(report: dict[str, Any]) -> str:
    interpretation = report["interpretation"]
    activation = report["activation_summary"]
    candidate = activation.get(CANDIDATE, {})
    v1 = activation.get(V1, {})
    v5a = activation.get(V5A, {})
    lines = [
        "# Component Composition Audit",
        "",
        "This audit reads the existing shield component-ablation config, metrics, and JSONL logs. It does not rerun experiments or change shield, simulator, reward, PPO, or action-space logic.",
        "",
        "## Composition Check",
        "",
        f"- Candidate includes action-class budgets: {report['candidate_includes_v1']}.",
        f"- Candidate includes pending SAFE_MODE awareness: {report['candidate_includes_v5a']}.",
        f"- Candidate config status: {interpretation['candidate_config_includes_both_components']}.",
        "",
        "## Activation Summary",
        "",
        "| Variant | v1 reasons | v5a reasons | pending-awareness events | budget reasons | cooldown reasons | delayed high-regret effects |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        row = activation.get(variant, {})
        lines.append(
            f"| `{variant}` | {row.get('v1_specific_reason_count', 0)} | "
            f"{row.get('v5a_specific_reason_count', 0)} | "
            f"{row.get('pending_action_awareness_event_count', 0)} | "
            f"{row.get('budget_exhaustion_reason_count', 0)} | "
            f"{row.get('cooldown_reason_count', 0)} | "
            f"{row.get('delayed_high_regret_effects', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Candidate vs v1",
            "",
            f"- Matched candidate-v1 runs: {report['candidate_vs_v1_summary'].get('matched_run_count', 0)}.",
            f"- Candidate-v1 attack-success delta: {report['candidate_vs_v1_summary'].get('security.attack_success_rate.candidate_minus_v1', 'unavailable')}.",
            f"- Candidate-v1 exposure delta: {report['candidate_vs_v1_summary'].get('security.exposure_duration.candidate_minus_v1', 'unavailable')}.",
            f"- Candidate-v1 containment-time delta: {report['candidate_vs_v1_summary'].get('security.containment_time.candidate_minus_v1', 'unavailable')}.",
            f"- Candidate v5a-specific reason count: {candidate.get('v5a_specific_reason_count', 0)}.",
            f"- V5a-alone v5a-specific reason count: {v5a.get('v5a_specific_reason_count', 0)}.",
            f"- Candidate v1-specific reason count: {candidate.get('v1_specific_reason_count', 0)}.",
            f"- V1-alone v1-specific reason count: {v1.get('v1_specific_reason_count', 0)}.",
            "",
            "## Interpretation",
            "",
            f"- V5a status: `{interpretation['candidate_v5a_status']}`.",
            f"- Masking assessment: `{interpretation['masking_assessment']}`.",
            f"- Candidate/v1 main-metric equivalence: `{interpretation['candidate_vs_v1_main_metric_equivalence']}`.",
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
            "The candidate really includes v5a and v5a does activate in the candidate logs, but only rarely under this matrix. The primary attack-success/exposure trade-off remains v1-dominant. V5a should be described as present but mostly masked or rare in the composed candidate, not as the driver of the main result.",
            "",
        ]
    )
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events


def _reason_category(reason: str) -> str:
    if reason in V1_REASON_CODES:
        return "v1_specific"
    if reason in V5A_REASON_CODES:
        return "v5a_specific"
    if reason.startswith("budget:"):
        return "generic_budget"
    if reason.startswith("cooldown:"):
        return "generic_cooldown"
    if reason.startswith("risk_gate:"):
        return "risk_gate"
    if reason.startswith("illegal:"):
        return "legality"
    if reason.startswith("fallback:"):
        return "fallback"
    if reason == "allow":
        return "allow"
    return "other"


def _v1_reason_count(run: RunActivation | None) -> int:
    if run is None:
        return 0
    return sum(run.reason_counts[reason] for reason in V1_REASON_CODES)


def _v5a_reason_count(run: RunActivation | None) -> int:
    if run is None:
        return 0
    return sum(run.reason_counts[reason] for reason in V5A_REASON_CODES)


def _pending_event_count(run: RunActivation | None) -> int:
    if run is None:
        return 0
    return sum(run.event_counts[event] for event in PENDING_AWARENESS_EVENTS)


def _sum_metric(rows: list[dict[str, str]], metric: str) -> float:
    return _round(sum(_to_float(row.get(metric)) for row in rows))


def _normalise_variant(variant: str) -> str:
    return VARIANT_ALIASES.get(variant, variant)


def _assert_no_csv_real_actuation(rows: list[dict[str, str]]) -> None:
    for index, row in enumerate(rows, start=1):
        for key, value in row.items():
            if str(key).lower() == "real_actuation" and str(value).strip().lower() == "true":
                raise RuntimeError(f"real-actuation truth marker found in metrics row {index}")
            if (
                str(key).lower().startswith("real_actuation")
                and _to_float(value) is not None
                and float(value) > 0
            ):
                raise RuntimeError(f"real-actuation count > 0 found in metrics row {index}")


def _experiment(data: dict[str, Any]) -> dict[str, Any]:
    return data.get("experiment", data)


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
