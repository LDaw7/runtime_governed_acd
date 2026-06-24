"""Track 3 delayed high-regret lifecycle audit.

Read-only post-MVP analyzer over existing Stage 3 and v5a activation-stress
logs. It reconciles delayed high-regret and pending SAFE_MODE lifecycle counts
to the frozen metric predicates, then writes mechanism tables for the next
readout gate. It runs no simulations and changes no shield, reward, simulator,
or action-space behaviour.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.envs.actions import ActionName, action_names, get_action_spec
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_CONFIG = Path("configs/post_mvp_track3_delayed_high_regret_lifecycle_audit.yaml")
DEFAULT_STAGE3_ROOT = Path(
    "results/post_mvp_exposure_neutral_shield/stage3_micro_perturbation_matrix"
)
DEFAULT_V5A_ROOT = Path("results/v5a_activation_stress_test")
DEFAULT_OUTPUT_DIR = Path("results/post_mvp_track3_delayed_high_regret_lifecycle_audit")

EPSILON = 1e-9
ACTIONS = action_names()
HIGH_REGRET_ACTIONS = {
    ActionName.BLOCK_SOURCE_TEMP.value,
    ActionName.RESTART_SERVICE.value,
    ActionName.SAFE_MODE.value,
}


def run_track3_lifecycle_audit(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    stage3_root: str | Path | None = None,
    v5a_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the read-only Track 3 lifecycle audit."""

    config_source = Path(config_path)
    config = load_yaml(config_source)["track3_delayed_high_regret_lifecycle_audit_plan"]
    stage3_result_root = Path(
        stage3_root
        or config["source_inventory"]["delayed_high_regret_trace_anchor"][0]
    )
    v5a_result_root = Path(
        v5a_root or config["source_inventory"]["pending_safe_mode_trace_anchor"][0]
    )
    target = Path(output_dir or DEFAULT_OUTPUT_DIR)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(stage3_result_root)
    assert_no_real_actuation(v5a_result_root)

    stage3_rows, stage3_inputs = _load_stage3_rows(stage3_result_root)
    v5a_rows, v5a_inputs = _load_v5a_rows(v5a_result_root)
    stage3_episodes, stage3_reconciliation = _analyse_rows(
        rows=stage3_rows,
        input_dirs=stage3_inputs,
        corpus="stage3",
        primary_pending_source=False,
    )
    v5a_episodes, v5a_reconciliation = _analyse_rows(
        rows=v5a_rows,
        input_dirs=v5a_inputs,
        corpus="v5a_activation_stress",
        primary_pending_source=True,
    )

    reconciliation = _combine_reconciliation(stage3_reconciliation, v5a_reconciliation)
    if reconciliation["total_mismatch_count"] != 0:
        raise ValueError(
            "Track 3 lifecycle metric reconciliation failed: "
            f"{reconciliation['mismatches'][:5]}"
        )

    episodes = [*stage3_episodes, *v5a_episodes]
    source_availability = _build_source_availability(stage3_inputs, v5a_inputs)
    event_inventory = _build_event_inventory(episodes)
    reconciliation_table = _build_reconciliation_table(
        stage3_reconciliation, v5a_reconciliation
    )
    queued_lifecycle = _build_queued_lifecycle_table(episodes)
    pending_lifecycle = _build_pending_lifecycle_table(episodes)
    reason_summary = _build_reason_summary(episodes)
    coverage_state = _build_coverage_state_table(episodes)
    seed_concentration = _build_seed_concentration_table(episodes)
    variant_contrast = _build_variant_contrast_table(episodes)
    traceability = _build_traceability_table()
    summary = _build_summary(
        config_source=config_source,
        stage3_root=stage3_result_root,
        v5a_root=v5a_result_root,
        stage3_episodes=stage3_episodes,
        v5a_episodes=v5a_episodes,
        reconciliation=reconciliation,
        pending_lifecycle=pending_lifecycle,
        variant_contrast=variant_contrast,
    )

    outputs = {
        "source_availability_csv": target / "source_availability_table.csv",
        "lifecycle_event_inventory_csv": target / "lifecycle_event_inventory.csv",
        "delayed_high_regret_reconciliation_csv": target
        / "delayed_high_regret_metric_reconciliation_table.csv",
        "queued_high_regret_lifecycle_csv": target
        / "queued_high_regret_lifecycle_table.csv",
        "pending_safe_mode_lifecycle_csv": target / "pending_safe_mode_lifecycle_table.csv",
        "reason_code_summary_csv": target / "reason_code_summary.csv",
        "coverage_state_csv": target
        / "coverage_state_at_delayed_execution_table.csv",
        "seed_concentration_csv": target
        / "common_mode_vs_seed_concentrated_pressure_table.csv",
        "variant_contrast_csv": target / "variant_agent_tier_contrast_table.csv",
        "traceability_csv": target / "trace_validation_cross_reference.csv",
        "summary_md": target / "track3_lifecycle_audit_summary.md",
        "summary_json": target / "track3_lifecycle_audit_summary.json",
        "claim_boundary_md": target / "claim_boundary_report.md",
    }
    _write_csv(source_availability, outputs["source_availability_csv"])
    _write_csv(event_inventory, outputs["lifecycle_event_inventory_csv"])
    _write_csv(reconciliation_table, outputs["delayed_high_regret_reconciliation_csv"])
    _write_csv(queued_lifecycle, outputs["queued_high_regret_lifecycle_csv"])
    _write_csv(pending_lifecycle, outputs["pending_safe_mode_lifecycle_csv"])
    _write_csv(reason_summary, outputs["reason_code_summary_csv"])
    _write_csv(coverage_state, outputs["coverage_state_csv"])
    _write_csv(seed_concentration, outputs["seed_concentration_csv"])
    _write_csv(variant_contrast, outputs["variant_contrast_csv"])
    _write_csv(traceability, outputs["traceability_csv"])
    outputs["summary_md"].write_text(
        _render_summary(summary, reconciliation_table, variant_contrast),
        encoding="utf-8",
    )
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    outputs["claim_boundary_md"].write_text(
        _render_claim_boundary(summary), encoding="utf-8"
    )

    stage3_safety = scan_result_tree_for_real_actuation(stage3_result_root)
    v5a_safety = scan_result_tree_for_real_actuation(v5a_result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_track3_delayed_high_regret_lifecycle_audit",
        command=[
            "python",
            "scripts/analyse_post_mvp_track3_delayed_high_regret_lifecycle_audit.py",
        ],
        config_path=config_source,
        output_dir=target,
        inputs=[
            config_source,
            *[item["metrics_path"] for item in stage3_inputs],
            *[item["metrics_path"] for item in v5a_inputs],
        ],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "analyzer_added": True,
            "runner_config": False,
            "stage3_episode_count": len(stage3_episodes),
            "v5a_episode_count": len(v5a_episodes),
            "metric_reconciliation_mismatches": reconciliation[
                "total_mismatch_count"
            ],
            "stage3_real_actuation_true_count": stage3_safety.real_actuation_true_count,
            "v5a_real_actuation_true_count": v5a_safety.real_actuation_true_count,
            "approval_file_created": False,
            "hardware_execution": False,
            "pi_execution": False,
            "pico_execution": False,
            "pico_quorum": False,
            "simulator_reward_action_space_change": False,
            "source_level_shield_behavior_change": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP read-only lifecycle audit over existing Stage 3 and v5a "
            "activation-stress deterministic simulation logs. It supports only "
            "a bounded mechanism readout gate and does not support frozen-paper "
            "promotion, real HIL, completed calibration, Pico quorum, "
            "production/OT deployment, universal superiority, or formal safety "
            "claims."
        ),
        notes=[
            "Stage 3 logs anchor delayed high-regret queue/effect reconciliation.",
            "V5a activation stress logs anchor pending SAFE_MODE lifecycle metrics.",
            "Raw pending coalesced events are reported separately from the stricter frozen metric predicate.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def analyse_episode(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyse one episode for delayed high-regret lifecycle pressure."""

    shield_events = [event for event in events if event["event_type"] == "shield_evaluated"]
    queued_events = [event for event in events if event["event_type"] == "action_queued"]
    effect_events = [
        event for event in events if event["event_type"] == "action_effect_applied"
    ]
    executed_events = [event for event in events if event["event_type"] == "action_executed"]
    coalesced_events = [
        event for event in events if event["event_type"] == "pending_action_coalesced"
    ]
    cancelled_events = [
        event for event in events if event["event_type"] == "pending_action_cancelled"
    ]
    states_by_step = {
        int(event["step"]): dict(event.get("payload", {}).get("state", {}))
        for event in events
        if event["event_type"] == "state_observed"
    }
    shield_by_id = _shield_decisions_by_id(shield_events)

    reason_counts: Counter[str] = Counter()
    blocked_high_regret = 0
    downgraded_high_regret = 0
    for event in shield_events:
        decision = event.get("payload", {}).get("decision", {})
        reason_counts.update(str(reason) for reason in decision.get("reason_codes", []))
        original = str(decision.get("original_action", ""))
        final = str(decision.get("final_action", ""))
        if _is_high_regret(original) and final != original:
            if decision.get("decision_type") == "block":
                blocked_high_regret += 1
            else:
                downgraded_high_regret += 1

    high_regret_queued_ids = {
        str(event.get("payload", {}).get("queued_action_id"))
        for event in queued_events
        if _is_high_regret(event.get("payload", {}).get("action"))
        and event.get("payload", {}).get("queued_action_id")
    }
    delayed_high_regret_effects = [
        event
        for event in effect_events
        if event.get("payload", {}).get("queued_action_id")
        and event.get("payload", {}).get("action_success", True)
        and _is_high_regret(event.get("payload", {}).get("action"))
    ]
    coverage_records = [
        _coverage_record_for_effect(event, states_by_step)
        for event in delayed_high_regret_effects
    ]

    coalesced_metric = [
        event
        for event in coalesced_events
        if event.get("payload", {}).get("original_action") == ActionName.SAFE_MODE.value
        and event.get("payload", {}).get("final_action") == ActionName.NO_OP.value
        and event.get("payload", {}).get("reason_code")
        == "safe_mode:already_queued_coalesced"
    ]
    cancelled_metric = [
        event
        for event in cancelled_events
        if event.get("payload", {}).get("original_action") == ActionName.SAFE_MODE.value
        and event.get("payload", {}).get("reason_code")
        == "safe_mode:pending_duplicate_cancelled"
    ]
    raw_safe_mode_coalesced = [
        event
        for event in coalesced_events
        if event.get("payload", {}).get("original_action") == ActionName.SAFE_MODE.value
        and event.get("payload", {}).get("reason_code")
        == "safe_mode:already_queued_coalesced"
    ]
    raw_safe_mode_cancelled = [
        event
        for event in cancelled_events
        if event.get("payload", {}).get("original_action") == ActionName.SAFE_MODE.value
        and event.get("payload", {}).get("reason_code")
        == "safe_mode:pending_duplicate_cancelled"
    ]

    return {
        "event_count": len(events),
        "state_count": len(states_by_step),
        "queued_action_count": len(queued_events),
        "queued_high_regret_count": len(high_regret_queued_ids),
        "delayed_high_regret_effect_count": len(delayed_high_regret_effects),
        "blocked_high_regret_count": blocked_high_regret,
        "downgraded_high_regret_count": downgraded_high_regret,
        "queued_then_executed_high_regret_count": sum(
            1
            for event in effect_events
            if str(event.get("payload", {}).get("queued_action_id"))
            in high_regret_queued_ids
            and event.get("payload", {}).get("action_success", True)
        ),
        "blocked_then_delayed_effect_count": _count_previously_allowed_delayed_effects(
            executed_events, shield_by_id
        ),
        "pending_safe_mode_coalesced_count": len(coalesced_metric),
        "pending_safe_mode_cancelled_count": len(cancelled_metric),
        "raw_pending_safe_mode_coalesced_count": len(raw_safe_mode_coalesced),
        "raw_pending_safe_mode_cancelled_count": len(raw_safe_mode_cancelled),
        "cancelled_pending_actions": sum(
            len(event.get("payload", {}).get("canceled_pending_actions", []))
            for event in executed_events
            if isinstance(event.get("payload", {}).get("canceled_pending_actions", []), list)
        ),
        "reason_counts": dict(reason_counts),
        "queued_high_regret_action_counts": dict(
            Counter(
                str(event.get("payload", {}).get("action"))
                for event in queued_events
                if _is_high_regret(event.get("payload", {}).get("action"))
            )
        ),
        "delayed_high_regret_action_counts": dict(
            Counter(
                str(event.get("payload", {}).get("action"))
                for event in delayed_high_regret_effects
            )
        ),
        "coverage_records": coverage_records,
    }


def _load_stage3_rows(root: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    rows: list[dict[str, str]] = []
    inputs: list[dict[str, Any]] = []
    for metrics_path in sorted(root.glob("*/metrics.csv")):
        logs_dir = metrics_path.parent / "logs"
        if not logs_dir.exists():
            raise FileNotFoundError(f"Missing Stage 3 logs dir: {logs_dir}")
        cell_rows = _read_csv(metrics_path)
        _require_columns(
            cell_rows,
            metrics_path,
            {
                "run_id",
                "environment",
                "base_agent",
                "shield_variant",
                "seed",
                "security.exposure_duration",
                "safety.blocked_high_regret_actions",
                "safety.downgraded_high_regret_actions",
                "latency.previously_allowed_delayed_effects",
                "latency.delayed_high_regret_effects",
                "latency.pending_safe_mode_coalesced_count",
                "latency.pending_safe_mode_cancelled_count",
            },
        )
        rows.extend(cell_rows)
        inputs.append(
            {
                "source": "stage3",
                "path": metrics_path.parent,
                "metrics_path": metrics_path,
                "logs_dir": logs_dir,
                "metrics_rows": len(cell_rows),
                "log_count": len(list(logs_dir.glob("*.jsonl"))),
                "role": "delayed_high_regret_trace_anchor",
            }
        )
    if not rows:
        raise FileNotFoundError(f"No Stage 3 metrics found under {root}")
    return rows, inputs


def _load_v5a_rows(root: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    metrics_path = root / "metrics.csv"
    logs_dir = root / "logs"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing v5a metrics: {metrics_path}")
    if not logs_dir.exists():
        raise FileNotFoundError(f"Missing v5a logs dir: {logs_dir}")
    rows = _read_csv(metrics_path)
    _require_columns(
        rows,
        metrics_path,
        {
            "run_id",
            "environment",
            "base_agent",
            "shield_variant",
            "seed",
            "safety.blocked_high_regret_actions",
            "safety.downgraded_high_regret_actions",
            "latency.previously_allowed_delayed_effects",
            "latency.delayed_high_regret_effects",
            "latency.pending_safe_mode_coalesced_count",
            "latency.pending_safe_mode_cancelled_count",
        },
    )
    return rows, [
        {
            "source": "v5a_activation_stress",
            "path": root,
            "metrics_path": metrics_path,
            "logs_dir": logs_dir,
            "metrics_rows": len(rows),
            "log_count": len(list(logs_dir.glob("*.jsonl"))),
            "role": "pending_safe_mode_trace_anchor",
        }
    ]


def _analyse_rows(
    *,
    rows: list[dict[str, str]],
    input_dirs: list[dict[str, Any]],
    corpus: str,
    primary_pending_source: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log_dirs = _log_dirs_by_metrics_parent(input_dirs)
    episodes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    totals = Counter()
    parsed_totals = Counter()
    metric_totals = Counter()
    for row in rows:
        run_id = row["run_id"]
        logs_dir = _logs_dir_for_row(row, log_dirs)
        log_path = logs_dir / f"{run_id}.jsonl"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing log for {run_id}: {log_path}")
        feature = analyse_episode(parse_jsonl(log_path))
        episode = {
            "corpus": corpus,
            "primary_pending_source": primary_pending_source,
            "run_id": run_id,
            "environment": row["environment"],
            "agent": row["base_agent"],
            "variant": row["shield_variant"],
            "seed": str(row["seed"]),
            "log_path": str(log_path),
            **feature,
            "metric_blocked_high_regret_count": _float(
                row["safety.blocked_high_regret_actions"]
            ),
            "metric_downgraded_high_regret_count": _float(
                row["safety.downgraded_high_regret_actions"]
            ),
            "metric_previously_allowed_delayed_effects": _float(
                row["latency.previously_allowed_delayed_effects"]
            ),
            "metric_delayed_high_regret_effects": _float(
                row["latency.delayed_high_regret_effects"]
            ),
            "metric_pending_safe_mode_coalesced_count": _float(
                row["latency.pending_safe_mode_coalesced_count"]
            ),
            "metric_pending_safe_mode_cancelled_count": _float(
                row["latency.pending_safe_mode_cancelled_count"]
            ),
        }
        for metric_name, parsed_key, metric_key in _RECONCILIATION_FIELDS:
            parsed = float(episode[parsed_key])
            expected = float(episode[metric_key])
            parsed_totals[metric_name] += parsed
            metric_totals[metric_name] += expected
            if abs(parsed - expected) > EPSILON:
                mismatches.append(
                    {
                        "corpus": corpus,
                        "run_id": run_id,
                        "metric": metric_name,
                        "parsed": _round(parsed),
                        "expected": _round(expected),
                    }
                )
        totals["episodes"] += 1
        episodes.append(episode)
    return episodes, {
        "corpus": corpus,
        "episode_count": totals["episodes"],
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "parsed_totals": {key: _round(value) for key, value in parsed_totals.items()},
        "metric_totals": {key: _round(value) for key, value in metric_totals.items()},
    }


_RECONCILIATION_FIELDS = (
    (
        "delayed_high_regret_effects",
        "delayed_high_regret_effect_count",
        "metric_delayed_high_regret_effects",
    ),
    (
        "previously_allowed_delayed_effects",
        "blocked_then_delayed_effect_count",
        "metric_previously_allowed_delayed_effects",
    ),
    (
        "pending_safe_mode_coalesced_count",
        "pending_safe_mode_coalesced_count",
        "metric_pending_safe_mode_coalesced_count",
    ),
    (
        "pending_safe_mode_cancelled_count",
        "pending_safe_mode_cancelled_count",
        "metric_pending_safe_mode_cancelled_count",
    ),
    (
        "blocked_high_regret_actions",
        "blocked_high_regret_count",
        "metric_blocked_high_regret_count",
    ),
    (
        "downgraded_high_regret_actions",
        "downgraded_high_regret_count",
        "metric_downgraded_high_regret_count",
    ),
)


def _combine_reconciliation(*items: dict[str, Any]) -> dict[str, Any]:
    mismatches = [mismatch for item in items for mismatch in item["mismatches"]]
    return {
        "total_episode_count": sum(int(item["episode_count"]) for item in items),
        "total_mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "by_corpus": items,
    }


def _build_source_availability(
    stage3_inputs: list[dict[str, Any]], v5a_inputs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for item in [*stage3_inputs, *v5a_inputs]:
        rows.append(
            {
                "source": item["source"],
                "path": item["path"],
                "role": item["role"],
                "metrics_path": item["metrics_path"],
                "metrics_rows": item["metrics_rows"],
                "logs_dir": item["logs_dir"],
                "log_count": item["log_count"],
                "readiness": "trace_level_available"
                if item["metrics_rows"] == item["log_count"]
                else "trace_level_count_mismatch",
            }
        )
    return rows


def _build_event_inventory(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in _groups(episodes).items():
        corpus, environment, agent, variant = key
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
                "event_count": sum(int(ep["event_count"]) for ep in selected),
                "queued_actions": sum(int(ep["queued_action_count"]) for ep in selected),
                "queued_high_regret": sum(
                    int(ep["queued_high_regret_count"]) for ep in selected
                ),
                "delayed_high_regret_effects": sum(
                    int(ep["delayed_high_regret_effect_count"]) for ep in selected
                ),
                "blocked_high_regret": sum(
                    int(ep["blocked_high_regret_count"]) for ep in selected
                ),
                "downgraded_high_regret": sum(
                    int(ep["downgraded_high_regret_count"]) for ep in selected
                ),
                "pending_safe_mode_coalesced_metric": sum(
                    int(ep["pending_safe_mode_coalesced_count"]) for ep in selected
                ),
                "pending_safe_mode_cancelled_metric": sum(
                    int(ep["pending_safe_mode_cancelled_count"]) for ep in selected
                ),
                "raw_pending_safe_mode_coalesced": sum(
                    int(ep["raw_pending_safe_mode_coalesced_count"]) for ep in selected
                ),
                "raw_pending_safe_mode_cancelled": sum(
                    int(ep["raw_pending_safe_mode_cancelled_count"]) for ep in selected
                ),
            }
        )
    return rows


def _build_reconciliation_table(*items: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        metrics = sorted(set(item["parsed_totals"]) | set(item["metric_totals"]))
        for metric in metrics:
            parsed = float(item["parsed_totals"].get(metric, 0.0))
            expected = float(item["metric_totals"].get(metric, 0.0))
            rows.append(
                {
                    "corpus": item["corpus"],
                    "metric": metric,
                    "episode_count": item["episode_count"],
                    "parsed_total": _round(parsed),
                    "metric_total": _round(expected),
                    "mismatch_count": sum(
                        1 for mismatch in item["mismatches"] if mismatch["metric"] == metric
                    ),
                    "reconciles": str(abs(parsed - expected) <= EPSILON).lower(),
                }
            )
    return rows


def _build_queued_lifecycle_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in _groups(episodes).items():
        corpus, environment, agent, variant = key
        count = len(selected)
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": count,
                "queued_high_regret_mean": _round(
                    _mean([ep["queued_high_regret_count"] for ep in selected])
                ),
                "queued_then_executed_high_regret_mean": _round(
                    _mean([ep["queued_then_executed_high_regret_count"] for ep in selected])
                ),
                "delayed_high_regret_effect_mean": _round(
                    _mean([ep["delayed_high_regret_effect_count"] for ep in selected])
                ),
                "blocked_then_delayed_effect_mean": _round(
                    _mean([ep["blocked_then_delayed_effect_count"] for ep in selected])
                ),
                "blocked_high_regret_mean": _round(
                    _mean([ep["blocked_high_regret_count"] for ep in selected])
                ),
                "downgraded_high_regret_mean": _round(
                    _mean([ep["downgraded_high_regret_count"] for ep in selected])
                ),
                "seeds_with_delayed_high_regret": sum(
                    1 for ep in selected if int(ep["delayed_high_regret_effect_count"]) > 0
                ),
                "delayed_high_regret_common_mode_fraction": _round(
                    _safe_div(
                        sum(
                            1
                            for ep in selected
                            if int(ep["delayed_high_regret_effect_count"]) > 0
                        ),
                        count,
                    )
                ),
            }
        )
    return rows


def _build_pending_lifecycle_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in _groups(episodes).items():
        corpus, environment, agent, variant = key
        metric_coalesced = sum(int(ep["pending_safe_mode_coalesced_count"]) for ep in selected)
        metric_cancelled = sum(int(ep["pending_safe_mode_cancelled_count"]) for ep in selected)
        raw_coalesced = sum(int(ep["raw_pending_safe_mode_coalesced_count"]) for ep in selected)
        raw_cancelled = sum(int(ep["raw_pending_safe_mode_cancelled_count"]) for ep in selected)
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
                "primary_pending_safe_mode_source": str(
                    any(bool(ep["primary_pending_source"]) for ep in selected)
                ).lower(),
                "metric_pending_safe_mode_coalesced_total": metric_coalesced,
                "metric_pending_safe_mode_cancelled_total": metric_cancelled,
                "raw_pending_safe_mode_coalesced_total": raw_coalesced,
                "raw_pending_safe_mode_cancelled_total": raw_cancelled,
                "metric_pending_safe_mode_events_per_episode": _round(
                    _safe_div(metric_coalesced + metric_cancelled, len(selected))
                ),
                "raw_pending_safe_mode_events_per_episode": _round(
                    _safe_div(raw_coalesced + raw_cancelled, len(selected))
                ),
                "interpretation_boundary": "primary_trace_source"
                if corpus == "v5a_activation_stress"
                else "stage3_sparse_per_episode_variant_local",
            }
        )
    return rows


def _build_reason_summary(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    totals: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    counts: Counter[tuple[str, str, str, str]] = Counter()
    for ep in episodes:
        base = (ep["corpus"], ep["environment"], ep["agent"], ep["variant"])
        counts[base] += 1
        for reason, value in ep["reason_counts"].items():
            totals[(*base, reason)] += int(value)
    rows = []
    for key, value in sorted(totals.items()):
        corpus, environment, agent, variant, reason = key
        episode_count = counts[(corpus, environment, agent, variant)]
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "reason_code": reason,
                "count": value,
                "mean_per_episode": _round(_safe_div(value, episode_count)),
            }
        )
    return rows


def _build_coverage_state_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    totals: Counter[tuple[str, str, str, str, str, str]] = Counter()
    for ep in episodes:
        for record in ep["coverage_records"]:
            totals[
                (
                    ep["corpus"],
                    ep["environment"],
                    ep["agent"],
                    ep["variant"],
                    str(record["action"]),
                    str(record["coverage_state"]),
                )
            ] += 1
    rows = []
    for key, count in sorted(totals.items()):
        corpus, environment, agent, variant, action, coverage_state = key
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "action": action,
                "coverage_state_at_delayed_execution": coverage_state,
                "count": count,
            }
        )
    return rows


def _build_seed_concentration_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in _groups(episodes).items():
        corpus, environment, agent, variant = key
        seeds = {ep["seed"] for ep in selected}
        delayed_positive = {
            ep["seed"]
            for ep in selected
            if int(ep["delayed_high_regret_effect_count"]) > 0
        }
        pending_positive = {
            ep["seed"]
            for ep in selected
            if int(ep["pending_safe_mode_coalesced_count"])
            + int(ep["pending_safe_mode_cancelled_count"])
            > 0
        }
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "seed_count": len(seeds),
                "seeds_with_delayed_high_regret": len(delayed_positive),
                "delayed_high_regret_seed_fraction": _round(
                    _safe_div(len(delayed_positive), len(seeds))
                ),
                "seeds_with_pending_safe_mode_metric_events": len(pending_positive),
                "pending_safe_mode_seed_fraction": _round(
                    _safe_div(len(pending_positive), len(seeds))
                ),
                "pressure_pattern": _pressure_pattern(
                    len(delayed_positive), len(seeds)
                ),
            }
        )
    return rows


def _build_variant_contrast_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, selected in _groups(episodes).items():
        corpus, environment, agent, variant = key
        rows.append(
            {
                "corpus": corpus,
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
                "delayed_high_regret_effect_mean": _round(
                    _mean([ep["delayed_high_regret_effect_count"] for ep in selected])
                ),
                "blocked_then_delayed_effect_mean": _round(
                    _mean([ep["blocked_then_delayed_effect_count"] for ep in selected])
                ),
                "queued_high_regret_mean": _round(
                    _mean([ep["queued_high_regret_count"] for ep in selected])
                ),
                "blocked_high_regret_mean": _round(
                    _mean([ep["blocked_high_regret_count"] for ep in selected])
                ),
                "downgraded_high_regret_mean": _round(
                    _mean([ep["downgraded_high_regret_count"] for ep in selected])
                ),
                "metric_pending_safe_mode_event_mean": _round(
                    _mean(
                        [
                            ep["pending_safe_mode_coalesced_count"]
                            + ep["pending_safe_mode_cancelled_count"]
                            for ep in selected
                        ]
                    )
                ),
                "raw_pending_safe_mode_event_mean": _round(
                    _mean(
                        [
                            ep["raw_pending_safe_mode_coalesced_count"]
                            + ep["raw_pending_safe_mode_cancelled_count"]
                            for ep in selected
                        ]
                    )
                ),
            }
        )
    return rows


def _build_traceability_table() -> list[dict[str, Any]]:
    return [
        {
            "metric": "delayed_high_regret_effect_count",
            "frozen_metric": "latency.delayed_high_regret_effects",
            "corpus": "stage3 primary; v5a reconciled as available",
            "event": "action_effect_applied",
            "predicate": "queued_action_id AND action_success AND high_regret(action)",
        },
        {
            "metric": "blocked_then_delayed_effect_count",
            "frozen_metric": "latency.previously_allowed_delayed_effects",
            "corpus": "stage3 primary; v5a reconciled as available",
            "event": "action_executed + shield_evaluated",
            "predicate": "queued execution while current same-action shield decision blocks and queued decision was not block",
        },
        {
            "metric": "pending_safe_mode_coalesced_count",
            "frozen_metric": "latency.pending_safe_mode_coalesced_count",
            "corpus": "v5a activation stress primary",
            "event": "pending_action_coalesced",
            "predicate": "original_action SAFE_MODE AND final_action NO_OP AND reason safe_mode:already_queued_coalesced",
        },
        {
            "metric": "pending_safe_mode_cancelled_count",
            "frozen_metric": "latency.pending_safe_mode_cancelled_count",
            "corpus": "v5a activation stress primary",
            "event": "pending_action_cancelled",
            "predicate": "original_action SAFE_MODE AND reason safe_mode:pending_duplicate_cancelled",
        },
        {
            "metric": "coverage_state_at_delayed_execution",
            "frozen_metric": "reuses Stage 3 postmortem exposure predicate",
            "corpus": "stage3 primary; v5a available",
            "event": "state_observed aligned by delayed effect step",
            "predicate": "attack_active AND NOT source_blocked AND current_rate_limit <= 0 AND NOT safe_mode_active",
        },
    ]


def _build_summary(
    *,
    config_source: Path,
    stage3_root: Path,
    v5a_root: Path,
    stage3_episodes: list[dict[str, Any]],
    v5a_episodes: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    pending_lifecycle: list[dict[str, Any]],
    variant_contrast: list[dict[str, Any]],
) -> dict[str, Any]:
    stage3_delayed_means = [
        float(row["delayed_high_regret_effect_mean"])
        for row in variant_contrast
        if row["corpus"] == "stage3"
    ]
    v5a_pending_rows = [
        row for row in pending_lifecycle if row["corpus"] == "v5a_activation_stress"
    ]
    v5a_pending_metric_total = sum(
        int(row["metric_pending_safe_mode_coalesced_total"])
        + int(row["metric_pending_safe_mode_cancelled_total"])
        for row in v5a_pending_rows
    )
    stage3_pending_rows = [row for row in pending_lifecycle if row["corpus"] == "stage3"]
    stage3_pending_metric_total = sum(
        int(row["metric_pending_safe_mode_coalesced_total"])
        + int(row["metric_pending_safe_mode_cancelled_total"])
        for row in stage3_pending_rows
    )
    return {
        "status": "track3_lifecycle_audit_complete",
        "verdict": "ready_for_phase2_readout",
        "config": str(config_source),
        "stage3_root": str(stage3_root),
        "v5a_root": str(v5a_root),
        "stage3_episode_count": len(stage3_episodes),
        "v5a_episode_count": len(v5a_episodes),
        "metric_reconciliation": {
            "total_episode_count": reconciliation["total_episode_count"],
            "mismatch_count": reconciliation["total_mismatch_count"],
            "all_reconcile": reconciliation["total_mismatch_count"] == 0,
        },
        "headline_observations": {
            "stage3_delayed_high_regret_mean_range": [
                _round(min(stage3_delayed_means) if stage3_delayed_means else 0.0),
                _round(max(stage3_delayed_means) if stage3_delayed_means else 0.0),
            ],
            "stage3_pending_safe_mode_metric_total": stage3_pending_metric_total,
            "v5a_pending_safe_mode_metric_total": v5a_pending_metric_total,
            "pending_safe_mode_interpretation": (
                "v5a_activation_stress_is_primary_pending_source; "
                "stage3_pending_events_are_sparse_per_episode_and_variant_local"
            ),
        },
        "claim_boundary": {
            "post_mvp_analysis_only": True,
            "reads_existing_outputs_only": True,
            "new_simulation_run": False,
            "analyzer_added": True,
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
            "simulator_reward_action_space_change": False,
        },
    }


def _render_summary(
    summary: dict[str, Any],
    reconciliation_table: list[dict[str, Any]],
    variant_contrast: list[dict[str, Any]],
) -> str:
    lines = [
        "# Track 3 Delayed High-Regret Lifecycle Audit Summary",
        "",
        f"Status: `{summary['status']}`.",
        f"Verdict: `{summary['verdict']}`.",
        "",
        "Read-only post-MVP derived analysis over existing Stage 3 and v5a activation-stress logs. No new episodes were run.",
        "",
        "## Reconciliation",
        "",
        f"- Episodes analysed: `{summary['metric_reconciliation']['total_episode_count']}`.",
        f"- Metric reconciliation mismatches: `{summary['metric_reconciliation']['mismatch_count']}`.",
        f"- All tracked metrics reconcile: `{str(summary['metric_reconciliation']['all_reconcile']).lower()}`.",
        "",
        "## Source Routing",
        "",
        "- Stage 3 logs anchor delayed high-regret queue/effect reconciliation.",
        "- V5a activation stress logs anchor pending SAFE_MODE lifecycle metrics.",
        "- Stage 3 pending SAFE_MODE counts are sparse per episode and variant-local; they are not evidence that pending pressure is absent.",
        "",
        "## Metric Totals",
        "",
        "| Corpus | Metric | Parsed total | Metric total | Reconciles |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in reconciliation_table:
        lines.append(
            "| {corpus} | {metric} | {parsed_total} | {metric_total} | {reconciles} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Variant Contrast",
            "",
            "| Corpus | Cell | Variant | Episodes | Delayed HGR mean | Prev-allowed delayed mean | Metric pending mean | Raw pending mean |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in variant_contrast:
        lines.append(
            "| {corpus} | {environment}/{agent} | {variant} | {episode_count} | "
            "{delayed_high_regret_effect_mean} | {blocked_then_delayed_effect_mean} | "
            "{metric_pending_safe_mode_event_mean} | {raw_pending_safe_mode_event_mean} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Post-MVP derived analysis only; not part of the frozen MVP paper spine.",
            "- No new experiment, runner config, Pi/SSH/SCP, hardware execution, approval file, fixture implementation, PPO retraining, MaxRL/Jetson, quorum, or shield/reward/simulator/action-space change.",
            "- No real-HIL, completed-calibration, production/OT, exposure-neutrality, universal-superiority, or formal-safety-proof claim.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Track 3 Lifecycle Audit Claim Boundary",
            "",
            "Supported:",
            "",
            "- Read-only reconciliation of delayed high-regret and pending SAFE_MODE lifecycle metrics against existing Stage 3 and v5a activation-stress logs.",
            "- Bounded tables for a later Phase 2 readout and hostile output review.",
            "",
            "Not supported:",
            "",
            "- New shield result, exposure-neutrality, universal superiority, statistical proof, real HIL, Pi/Pico execution, Pico quorum control, production/OT deployment, completed digital-twin calibration, PPO robustness, MaxRL/Jetson implementation, or formal safety proof.",
            "- Frozen-paper claim promotion.",
            "- Any source-level shield/reward/simulator/action-space change.",
            "",
            f"Status: `{summary['status']}`; verdict: `{summary['verdict']}`.",
            "",
        ]
    )


def _shield_decisions_by_id(shield_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for event in shield_events:
        payload = event.get("payload", {})
        decision_id = payload.get("shield_decision_id")
        decision = payload.get("decision", {})
        if isinstance(decision_id, str) and isinstance(decision, dict):
            decisions[decision_id] = decision
    return decisions


def _count_previously_allowed_delayed_effects(
    executed: list[dict[str, Any]], shield_by_id: dict[str, dict[str, Any]]
) -> int:
    count = 0
    for event in executed:
        payload = event.get("payload", {})
        if not payload.get("queued_action_id") or not payload.get("action_success", True):
            continue
        current_decision = shield_by_id.get(str(payload.get("current_shield_decision_id")))
        queued_decision = shield_by_id.get(str(payload.get("shield_decision_id")))
        action = payload.get("action")
        if (
            current_decision
            and current_decision.get("decision_type") == "block"
            and current_decision.get("original_action") == action
            and (not queued_decision or queued_decision.get("decision_type") != "block")
        ):
            count += 1
    return count


def _coverage_record_for_effect(
    event: dict[str, Any], states_by_step: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    state = states_by_step.get(int(event["step"]), {})
    attack_active = bool(state.get("attack_active", False))
    blocked = bool(state.get("source_blocked", False))
    rate_limited = float(state.get("current_rate_limit", 0.0) or 0.0) > 0.0
    safe_mode = bool(state.get("safe_mode_active", False))
    if not attack_active:
        coverage = "not_attack_active"
    elif not blocked and not rate_limited and not safe_mode:
        coverage = "exposed"
    else:
        labels = []
        if blocked:
            labels.append("block")
        if rate_limited:
            labels.append("rate_limit")
        if safe_mode:
            labels.append("safe_mode")
        coverage = "+".join(labels)
    return {
        "step": int(event["step"]),
        "action": event.get("payload", {}).get("action"),
        "coverage_state": coverage,
        "attack_active": attack_active,
        "source_blocked": blocked,
        "rate_limited": rate_limited,
        "safe_mode_active": safe_mode,
    }


def _is_high_regret(action: Any) -> bool:
    if not action:
        return False
    try:
        return get_action_spec(str(action)).high_regret
    except ValueError:
        return False


def _log_dirs_by_metrics_parent(
    inputs: list[dict[str, Any]]
) -> dict[tuple[str | None, str | None], Path]:
    lookup: dict[tuple[str | None, str | None], Path] = {}
    for item in inputs:
        metrics_path = Path(item["metrics_path"])
        if item["source"] == "stage3":
            # Stage 3 has one metrics/logs pair per environment-agent directory.
            sample_rows = _read_csv(metrics_path)
            if sample_rows:
                key = (sample_rows[0].get("environment"), sample_rows[0].get("base_agent"))
                lookup[key] = Path(item["logs_dir"])
        else:
            lookup[(None, None)] = Path(item["logs_dir"])
    return lookup


def _logs_dir_for_row(
    row: dict[str, str], log_dirs: dict[tuple[str | None, str | None], Path]
) -> Path:
    key = (row.get("environment"), row.get("base_agent"))
    if key in log_dirs:
        return log_dirs[key]
    return log_dirs[(None, None)]


def _groups(
    episodes: list[dict[str, Any]]
) -> dict[tuple[str, str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        grouped[(ep["corpus"], ep["environment"], ep["agent"], ep["variant"])].append(ep)
    return dict(sorted(grouped.items()))


def _pressure_pattern(positive: int, total: int) -> str:
    if total == 0 or positive == 0:
        return "absent"
    fraction = positive / total
    if fraction >= 0.8:
        return "common_mode"
    if fraction >= 0.3:
        return "mixed"
    return "seed_concentrated"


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


def _require_columns(rows: list[dict[str, str]], path: Path, required: set[str]) -> None:
    missing = required - set(rows[0]) if rows else required
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")


def _float(value: Any) -> float:
    if value in {"", "None", None}:
        return 0.0
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(float(value) for value in values) / len(values) if values else 0.0


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round(value: Any) -> float:
    return round(float(value), 6)
