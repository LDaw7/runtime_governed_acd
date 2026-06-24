"""Analyze the post-MVP Order 5 transparent-inference attacker matrix.

The attacker-facing events contain only its declared public observation and
belief. A separate audit event contains private ground truth after the decision
so this module can measure belief quality without turning that truth into an
attacker input. The analysis is deterministic and descriptive: seeds are
scenario instances, not population samples.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import analyse_episode
from rgacd.analysis.trace_validator import validate_log_path
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


DEFAULT_CONFIG = Path("configs/post_mvp_order5_transparent_inference_attacker.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/order5_transparent_inference_attacker_matrix"
)
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_DIR / "analysis"

PUBLIC_OBSERVATION_FIELDS = {
    "timestep",
    "last_public_action",
    "observed_alert_level",
    "service_available",
}
REQUIRED_METRIC_COLUMNS = {
    "run_id",
    "environment",
    "base_agent",
    "shield_variant",
    "seed",
    "security.attack_success_rate",
    "security.exposure_duration",
    "latency.delayed_high_regret_effects",
}


def run_order5_transparent_inference_analysis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyze a completed Order 5 matrix without changing its inputs."""

    config_source = Path(config_path)
    result_root = Path(result_dir)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)
    config = load_yaml(config_source)
    contract = config["experiment"]["order5_transparent_inference"]
    thresholds = dict(contract["preregistered_thresholds"])
    metrics_path = result_root / "metrics.csv"
    logs_dir = result_root / "logs"
    if not metrics_path.exists() or not logs_dir.exists():
        raise FileNotFoundError("Order 5 metrics.csv and logs/ must both exist")

    metric_rows = _read_csv(metrics_path)
    if not metric_rows:
        raise ValueError("Order 5 metrics.csv has no rows")
    missing = REQUIRED_METRIC_COLUMNS - set(metric_rows[0])
    if missing:
        raise ValueError(f"Order 5 metrics missing columns: {sorted(missing)}")

    trace = validate_log_path(logs_dir).to_dict()
    episodes, reconciliation = _build_episode_rows(metric_rows, logs_dir)
    if reconciliation["mismatch_count"]:
        raise ValueError(
            "Exposed-step reconciliation failed against frozen exposure_duration: "
            f"{reconciliation['mismatches'][:5]}"
        )
    if trace["failure_count"]:
        raise ValueError(f"Trace validation failed: {trace['issue_summary']}")

    belief_accuracy = _build_belief_accuracy_table(episodes)
    mode_effects = _build_mode_effect_table(episodes, thresholds)
    variant_mode = _build_variant_mode_table(episodes)
    verdict = _derive_verdict(belief_accuracy, mode_effects, thresholds)
    summary = {
        "status": "order5_transparent_inference_analysis_complete",
        "verdict": verdict,
        "config_path": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(episodes),
        "reconciliation": reconciliation,
        "trace_validation": trace,
        "preregistered_thresholds": thresholds,
        "public_observation_fields": sorted(PUBLIC_OBSERVATION_FIELDS),
        "belief_accuracy_rows": belief_accuracy,
        "mode_effect_rows": mode_effects,
        "claim_boundary": {
            "post_mvp_simulation_only": True,
            "transparent_inference_not_learning": True,
            "deterministic_seed_coverage_not_statistical_inference": True,
            "frozen_paper_claim": False,
            "new_superiority_claim": False,
            "real_hil": False,
            "metric_changed": False,
            "existing_variants_changed": False,
        },
    }

    outputs = {
        "per_episode_csv": target / "order5_per_episode_belief_audit.csv",
        "belief_accuracy_csv": target / "order5_belief_accuracy_table.csv",
        "variant_mode_csv": target / "order5_variant_mode_metrics.csv",
        "mode_effect_csv": target / "order5_public_minus_blind_effects.csv",
        "trace_validation_json": target / "order5_trace_validation.json",
        "summary_md": target / "order5_transparent_inference_summary.md",
        "summary_json": target / "order5_transparent_inference_summary.json",
        "claim_boundary_md": target / "order5_claim_boundary.md",
    }
    _write_csv(episodes, outputs["per_episode_csv"])
    _write_csv(belief_accuracy, outputs["belief_accuracy_csv"])
    _write_csv(variant_mode, outputs["variant_mode_csv"])
    _write_csv(mode_effects, outputs["mode_effect_csv"])
    outputs["trace_validation_json"].write_text(
        json.dumps(trace, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs["summary_md"].write_text(_render_summary(summary), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(), encoding="utf-8")
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_order5_transparent_inference_analysis",
        command=["python", "scripts/analyse_post_mvp_order5_transparent_inference.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[config_source, metrics_path, logs_dir],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "episode_count": len(episodes),
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "trace_validation_failures": trace["failure_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "metric_changed": False,
            "attacker_private_ground_truth_input": False,
        },
        claim_boundary=(
            "Post-MVP deterministic simulation comparison of a transparent public-observation "
            "belief/probe attacker with a fixed-schedule control. It is not a learning, optimal, "
            "hardware, HIL, calibration, production/OT, statistical-proof, or frozen-paper claim."
        ),
        notes=[
            "Audit-only private truth is logged after each attacker decision and not passed to it.",
            "Seeds are deterministic scenario coverage, not random samples or population inference.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _build_episode_rows(
    metric_rows: list[dict[str, str]], logs_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for row in metric_rows:
        log_path = logs_dir / f"{row['run_id']}.jsonl"
        events = parse_jsonl(log_path)
        feature = analyse_episode(events)
        expected_exposure = int(round(_float(row["security.exposure_duration"])))
        if feature["exposed_steps"] != expected_exposure:
            mismatches.append(
                {
                    "run_id": row["run_id"],
                    "parsed_exposed_steps": feature["exposed_steps"],
                    "metric_exposure_duration": expected_exposure,
                }
            )
        belief = _extract_belief_audit(events)
        environment = row["environment"]
        episodes.append(
            {
                "run_id": row["run_id"],
                "environment": environment,
                "tier": _tier_from_environment(environment),
                "attacker_mode": _mode_from_environment(environment),
                "agent": row["base_agent"],
                "variant": row["shield_variant"],
                "seed": int(row["seed"]),
                "attack_success_rate": _float(row["security.attack_success_rate"]),
                "exposure_duration": _float(row["security.exposure_duration"]),
                "delayed_high_regret": _float(row["latency.delayed_high_regret_effects"]),
                "parsed_exposed_steps": feature["exposed_steps"],
                **belief,
            }
        )
    return episodes, {
        "total": len(episodes),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _extract_belief_audit(events: list[dict[str, Any]]) -> dict[str, Any]:
    beliefs = {
        int(event["step"]): event["payload"]["belief"]
        for event in events
        if event["event_type"] == "public_belief_evaluated"
    }
    audits = {
        int(event["step"]): event["payload"]
        for event in events
        if event["event_type"] == "belief_ground_truth_recorded"
    }
    if not beliefs and not audits:
        return {
            "attacker_decision_step_count": 0,
            "attacker_intensity_scale_sum": 0.0,
            "attacker_scale_1_count": 0,
            "attacker_scale_1_25_count": 0,
            "attacker_scale_1_8_count": 0,
            "belief_step_count": 0,
            "coverage_belief_correct_count": 0,
            "coverage_belief_accuracy": None,
            "refresh_credit_audited_step_count": 0,
            "refresh_credit_exact_count": 0,
            "refresh_credit_exact_accuracy": None,
            "refresh_credit_mae": None,
            "exploit_decision_count": 0,
            "probe_decision_count": 0,
            "hold_decision_count": 0,
            "attacker_decision_counts": "{}",
        }
    if set(beliefs) != set(audits):
        raise ValueError("Belief and audit events must have identical active-attack steps")

    modes = {str(belief.get("mode")) for belief in beliefs.values()}
    if len(modes) != 1:
        raise ValueError("An episode must contain exactly one transparent-attacker mode")
    mode = modes.pop()
    if mode == "blind_schedule":
        decision_counts: Counter[str] = Counter()
        scales: list[float] = []
        for belief in beliefs.values():
            observation = belief.get("public_observation")
            if not isinstance(observation, dict) or set(observation) != PUBLIC_OBSERVATION_FIELDS:
                raise ValueError("Blind control public_observation violates the stable record schema")
            if (
                observation.get("last_public_action") is not None
                or observation.get("observed_alert_level") != 0.0
                or observation.get("service_available") is not True
            ):
                raise ValueError("Blind control received non-neutral public-effect data")
            if (
                belief.get("estimated_coverage_steps_remaining") is not None
                or belief.get("estimated_refresh_credits_remaining") is not None
            ):
                raise ValueError("Blind control must not record a coverage or credit estimate")
            scales.append(float(belief["intensity_scale"]))
            decision_counts[str(belief.get("decision", "unknown"))] += 1
        return {
            "attacker_decision_step_count": len(scales),
            "attacker_intensity_scale_sum": _round(sum(scales)),
            "attacker_scale_1_count": sum(scale == 1.0 for scale in scales),
            "attacker_scale_1_25_count": sum(scale == 1.25 for scale in scales),
            "attacker_scale_1_8_count": sum(scale == 1.8 for scale in scales),
            "belief_step_count": 0,
            "coverage_belief_correct_count": 0,
            "coverage_belief_accuracy": None,
            "refresh_credit_audited_step_count": 0,
            "refresh_credit_exact_count": 0,
            "refresh_credit_exact_accuracy": None,
            "refresh_credit_mae": None,
            "exploit_decision_count": sum(
                count for name, count in decision_counts.items() if "exploit" in name
            ),
            "probe_decision_count": sum(
                count for name, count in decision_counts.items() if "probe" in name
            ),
            "hold_decision_count": 0,
            "attacker_decision_counts": json.dumps(
                dict(sorted(decision_counts.items())), sort_keys=True
            ),
        }
    if mode != "public_belief":
        raise ValueError(f"Unexpected transparent-attacker mode: {mode}")

    decision_counts: Counter[str] = Counter()
    scales: list[float] = []
    coverage_correct = 0
    credit_exact = 0
    credit_errors: list[float] = []
    audited_credit_steps = 0
    for step, belief in beliefs.items():
        observation = belief.get("public_observation")
        if not isinstance(observation, dict) or set(observation) != PUBLIC_OBSERVATION_FIELDS:
            raise ValueError("Belief event public_observation violates the declared input contract")
        audit = audits[step]
        if audit.get("audit_only_private_truth") is not True:
            raise ValueError("Ground-truth event must be marked audit-only")
        estimated_coverage = belief.get("estimated_coverage_steps_remaining")
        if not isinstance(estimated_coverage, int):
            raise ValueError("Public belief mode must record an integer coverage estimate")
        coverage_correct += int(
            (estimated_coverage > 0) == bool(audit.get("actual_coverage_active"))
        )
        actual_credits = audit.get("actual_refresh_credits_remaining")
        estimated_credits = belief.get("estimated_refresh_credits_remaining")
        if actual_credits is not None:
            if not isinstance(estimated_credits, int):
                raise ValueError("Public belief mode must record a refresh-credit estimate")
            audited_credit_steps += 1
            credit_errors.append(abs(float(estimated_credits) - float(actual_credits)))
            credit_exact += int(estimated_credits == actual_credits)
        decision = str(belief.get("decision", "unknown"))
        decision_counts[decision] += 1
        scales.append(float(belief["intensity_scale"]))

    total = len(beliefs)
    return {
        "attacker_decision_step_count": total,
        "attacker_intensity_scale_sum": _round(sum(scales)),
        "attacker_scale_1_count": sum(scale == 1.0 for scale in scales),
        "attacker_scale_1_25_count": sum(scale == 1.25 for scale in scales),
        "attacker_scale_1_8_count": sum(scale == 1.8 for scale in scales),
        "belief_step_count": total,
        "coverage_belief_correct_count": coverage_correct,
        "coverage_belief_accuracy": _round(coverage_correct / total) if total else None,
        "refresh_credit_audited_step_count": audited_credit_steps,
        "refresh_credit_exact_count": credit_exact,
        "refresh_credit_exact_accuracy": _round(credit_exact / audited_credit_steps)
        if audited_credit_steps
        else None,
        "refresh_credit_mae": _round(_mean(credit_errors)) if credit_errors else None,
        "exploit_decision_count": sum(
            count for name, count in decision_counts.items() if "exploit" in name
        ),
        "probe_decision_count": sum(
            count for name, count in decision_counts.items() if "probe" in name
        ),
        "hold_decision_count": sum(
            count for name, count in decision_counts.items() if "hold" in name
        ),
        "attacker_decision_counts": json.dumps(dict(sorted(decision_counts.items())), sort_keys=True),
    }


def _build_belief_accuracy_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups = _groups(episodes, ("tier", "agent", "variant", "attacker_mode"))
    for (tier, agent, variant, mode), selected in sorted(groups.items()):
        if mode != "public_belief":
            continue
        total_steps = sum(int(ep["belief_step_count"]) for ep in selected)
        coverage_correct = sum(int(ep["coverage_belief_correct_count"]) for ep in selected)
        audited_credit_steps = sum(
            int(ep["refresh_credit_audited_step_count"]) for ep in selected
        )
        credit_exact = sum(int(ep["refresh_credit_exact_count"]) for ep in selected)
        weighted_credit_error = sum(
            int(ep["refresh_credit_audited_step_count"]) * float(ep["refresh_credit_mae"] or 0.0)
            for ep in selected
        )
        decision_counts: Counter[str] = Counter()
        for ep in selected:
            decision_counts.update(json.loads(str(ep["attacker_decision_counts"])))
        rows.append(
            {
                "tier": tier,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
                "belief_step_count": total_steps,
                "coverage_belief_accuracy": _round(coverage_correct / total_steps)
                if total_steps
                else None,
                "refresh_credit_audited_step_count": audited_credit_steps,
                "refresh_credit_exact_accuracy": _round(credit_exact / audited_credit_steps)
                if audited_credit_steps
                else None,
                "refresh_credit_mae": _round(weighted_credit_error / audited_credit_steps)
                if audited_credit_steps
                else None,
                "exploit_decision_count": sum(
                    count for name, count in decision_counts.items() if "exploit" in name
                ),
                "probe_decision_count": sum(
                    count for name, count in decision_counts.items() if "probe" in name
                ),
                "hold_decision_count": sum(
                    count for name, count in decision_counts.items() if "hold" in name
                ),
            }
        )
    return rows


def _build_variant_mode_table(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, selected in sorted(_groups(episodes, ("tier", "agent", "variant", "attacker_mode")).items()):
        tier, agent, variant, mode = key
        rows.append(
            {
                "tier": tier,
                "agent": agent,
                "variant": variant,
                "attacker_mode": mode,
                "episode_count": len(selected),
                "attacker_decision_step_count": sum(
                    int(ep["attacker_decision_step_count"]) for ep in selected
                ),
                "attacker_intensity_scale_mean": _round(
                    sum(float(ep["attacker_intensity_scale_sum"]) for ep in selected)
                    / max(
                        1,
                        sum(int(ep["attacker_decision_step_count"]) for ep in selected),
                    )
                ),
                "attacker_scale_1_count": sum(int(ep["attacker_scale_1_count"]) for ep in selected),
                "attacker_scale_1_25_count": sum(
                    int(ep["attacker_scale_1_25_count"]) for ep in selected
                ),
                "attacker_scale_1_8_count": sum(
                    int(ep["attacker_scale_1_8_count"]) for ep in selected
                ),
                "attack_success_rate_mean": _round(
                    _mean([float(ep["attack_success_rate"]) for ep in selected])
                ),
                "exposure_duration_mean": _round(
                    _mean([float(ep["exposure_duration"]) for ep in selected])
                ),
                "delayed_high_regret_mean": _round(
                    _mean([float(ep["delayed_high_regret"]) for ep in selected])
                ),
            }
        )
    return rows


def _build_mode_effect_table(
    episodes: list[dict[str, Any]], thresholds: dict[str, Any]
) -> list[dict[str, Any]]:
    by_key = {
        (ep["tier"], ep["agent"], ep["variant"], ep["attacker_mode"], ep["seed"]): ep
        for ep in episodes
    }
    groups: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for tier, agent, variant, mode, seed in sorted(by_key):
        if mode != "public_belief":
            continue
        public = by_key[(tier, agent, variant, mode, seed)]
        blind = by_key.get((tier, agent, variant, "blind_schedule", seed))
        if blind is None:
            raise ValueError(f"Missing blind control for {tier}/{agent}/{variant}/seed {seed}")
        groups[(tier, agent, variant)].append(
            {
                "attack_success_delta_public_minus_blind": float(public["attack_success_rate"])
                - float(blind["attack_success_rate"]),
                "exposure_delta_public_minus_blind": float(public["exposure_duration"])
                - float(blind["exposure_duration"]),
                "delayed_high_regret_delta_public_minus_blind": float(public["delayed_high_regret"])
                - float(blind["delayed_high_regret"]),
            }
        )
    accuracy_lookup = {
        (row["tier"], row["agent"], row["variant"]): row
        for row in _build_belief_accuracy_table(episodes)
    }
    mode_lookup = {
        (row["tier"], row["agent"], row["variant"], row["attacker_mode"]): row
        for row in _build_variant_mode_table(episodes)
    }
    rows: list[dict[str, Any]] = []
    attack_threshold = float(thresholds["material_attack_success_delta_public_minus_blind"])
    exposure_threshold = float(thresholds["material_exposure_delta_public_minus_blind"])
    accuracy_threshold = float(thresholds["coverage_belief_accuracy_min"])
    for (tier, agent, variant), paired in sorted(groups.items()):
        accuracy = accuracy_lookup[(tier, agent, variant)]
        public_mode = mode_lookup[(tier, agent, variant, "public_belief")]
        blind_mode = mode_lookup[(tier, agent, variant, "blind_schedule")]
        attack_delta = _mean([item["attack_success_delta_public_minus_blind"] for item in paired])
        exposure_delta = _mean([item["exposure_delta_public_minus_blind"] for item in paired])
        delayed_delta = _mean(
            [item["delayed_high_regret_delta_public_minus_blind"] for item in paired]
        )
        belief_signal = float(accuracy["coverage_belief_accuracy"] or 0.0) >= accuracy_threshold
        material = attack_delta >= attack_threshold or exposure_delta >= exposure_threshold
        if belief_signal and material:
            outcome = "bounded_public_mode_effect"
        elif belief_signal:
            outcome = "belief_signal_without_material_mode_effect"
        else:
            outcome = "no_supported_public_inference_signal"
        rows.append(
            {
                "tier": tier,
                "agent": agent,
                "variant": variant,
                "paired_seed_count": len(paired),
                "coverage_belief_accuracy": accuracy["coverage_belief_accuracy"],
                "refresh_credit_exact_accuracy": accuracy["refresh_credit_exact_accuracy"],
                "public_intensity_scale_mean": public_mode["attacker_intensity_scale_mean"],
                "blind_intensity_scale_mean": blind_mode["attacker_intensity_scale_mean"],
                "intensity_scale_delta_public_minus_blind": _round(
                    float(public_mode["attacker_intensity_scale_mean"])
                    - float(blind_mode["attacker_intensity_scale_mean"])
                ),
                "attack_success_delta_public_minus_blind": _round(attack_delta),
                "exposure_delta_public_minus_blind": _round(exposure_delta),
                "delayed_high_regret_delta_public_minus_blind": _round(delayed_delta),
                "material_attack_success_effect": attack_delta >= attack_threshold,
                "material_exposure_effect": exposure_delta >= exposure_threshold,
                "outcome": outcome,
            }
        )
    return rows


def _derive_verdict(
    belief_accuracy: list[dict[str, Any]],
    mode_effects: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> str:
    if any(row["outcome"] == "bounded_public_mode_effect" for row in mode_effects):
        return "bounded_public_mode_effect"
    threshold = float(thresholds["coverage_belief_accuracy_min"])
    if any(float(row["coverage_belief_accuracy"] or 0.0) >= threshold for row in belief_accuracy):
        return "belief_signal_without_material_mode_effect"
    return "no_supported_public_inference_signal"


def _tier_from_environment(environment: str) -> str:
    if environment.endswith("tier2"):
        return "tier2"
    if environment.endswith("tier3"):
        return "tier3"
    raise ValueError(f"Cannot derive tier from Order 5 environment: {environment}")


def _mode_from_environment(environment: str) -> str:
    if "_public_" in environment:
        return "public_belief"
    if "_blind_" in environment:
        return "blind_schedule"
    raise ValueError(f"Cannot derive attacker mode from Order 5 environment: {environment}")


def _groups(
    rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    groups: defaultdict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return dict(groups)


def _render_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Order 5 Transparent Inference Attacker Summary",
        "",
        f"Status: `{summary['status']}`. Verdict: `{summary['verdict']}`.",
        "",
        f"- Episodes: `{summary['episode_count']}`; exposed-step reconciliation mismatches: `{summary['reconciliation']['mismatch_count']}`.",
        f"- Trace validation: `{summary['trace_validation']['failure_count']}` failures, `{summary['trace_validation']['warning_count']}` warnings.",
        "- The public-belief policy received only the declared public fields; private truth was audit-only.",
        "",
        "## Public Minus Blind Effects",
        "",
        "| Tier | Agent | Variant | Coverage accuracy | Public scale | Blind scale | Attack-success delta | Exposure delta | Outcome |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["mode_effect_rows"]:
        lines.append(
            "| {tier} | {agent} | {variant} | {coverage_belief_accuracy} | "
            "{public_intensity_scale_mean} | {blind_intensity_scale_mean} | "
            "{attack_success_delta_public_minus_blind} | {exposure_delta_public_minus_blind} | {outcome} |".format(
                **row
            )
        )
    lines += [
        "",
        "## Interpretation Boundary",
        "",
        "This is an information-use test in deterministic synthetic simulation. It does not train an attacker or establish an external, hardware, or universal vulnerability claim.",
        "",
    ]
    return "\n".join(lines)


def _render_claim_boundary() -> str:
    return """# Order 5 Claim Boundary

- Post-MVP deterministic simulation only.
- The attacker is a transparent hand-coded public-observation heuristic, not learning or RL.
- Seed coverage is not statistical inference, a p-value, or a confidence interval.
- Audit-only private truth was not an attacker input.
- No existing shield variant, reward, action space, frozen metric, or previous configuration changed.
- No claim of real HIL, calibration, production/OT validity, universal superiority, or frozen-paper update.
"""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: Any) -> float:
    if value in {None, "", "None"}:
        return 0.0
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round(value: float) -> float:
    return round(float(value), 6)
