"""Analyze the preregistered Stage 4 budget-aware guard v2 matrix."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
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


DEFAULT_CONFIG = Path("configs/post_mvp_stage4_budget_aware_guard_v2_matrix.yaml")
DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_budget_aware_guard_v2_matrix"
)
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_DIR / "analysis"

V0 = "v0_low_low_comparator"
V1 = "v1_low_low_anchor"
CANDIDATE = "candidate_low_low_tier_a_anchor"
GUARD_V1 = "stage4_coverage_continuity_guard"
GUARD_V2 = "stage4_coverage_continuity_guard_v2_decoupled"
BASELINE_VARIANTS = (V0, V1, CANDIDATE, GUARD_V1)

REFRESH_REASON = "coverage_continuity:refresh_rate_limit"
SEPARATE_REFRESH_REASON = "coverage_continuity:separate_refresh_budget"
BUDGET_EXHAUSTED_REASON = "budget:containment_exhausted"
RATE_LIMIT = "RATE_LIMIT_SOURCE"
BLOCK = "BLOCK_SOURCE_TEMP"

RETENTION_TOLERANCE = 0.05
MATERIAL_EXPOSURE_REDUCTION = 1.0
EXPOSURE_REGRESSION_TOLERANCE = 0.25


def run_stage4_budget_aware_guard_analysis(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    result_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyze v2 against the reviewed G1-G7 preregistered gates."""

    config_source = Path(config_path)
    experiment = load_yaml(config_source)["experiment"]
    plan = experiment["stage4_budget_aware_guard_v2"]
    result_root = Path(result_dir or experiment["output_dir"])
    target = Path(output_dir or (result_root / "analysis"))
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    metrics_path = result_root / "metrics.csv"
    logs_dir = result_root / "logs"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing v2 matrix metrics: {metrics_path}")
    rows = _read_csv(metrics_path)
    expected_episodes = int(plan["expected_episode_count"])
    if len(rows) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} matrix episodes, found {len(rows)}")

    refresh_cap = int(plan["fixed_refresh_cap"])
    records: list[dict[str, Any]] = []
    decision_sequences: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    reconciliation = {"total": 0, "mismatch_count": 0, "mismatches": []}

    for row in rows:
        key = _row_key(row)
        events = parse_jsonl(logs_dir / f"{row['run_id']}.jsonl")
        decision_sequences[key] = _decision_sequence(events)
        parsed = analyse_episode(events)
        exposure = int(round(_float(row["security.exposure_duration"])))
        reconciliation["total"] += 1
        if parsed["exposed_steps"] != exposure:
            reconciliation["mismatch_count"] += 1
            reconciliation["mismatches"].append(
                {
                    "run_id": row["run_id"],
                    "seed": int(row["seed"]),
                    "variant": row["shield_variant"],
                    "parsed_exposed_steps": parsed["exposed_steps"],
                    "metric_exposure_duration": exposure,
                }
            )
        trace = _analyse_v2_trace(events, refresh_cap=refresh_cap)
        records.append(
            {
                "environment": row["environment"],
                "agent": row["base_agent"],
                "variant": row["shield_variant"],
                "seed": int(row["seed"]),
                "run_id": row["run_id"],
                "attack_success_rate": _float(row["security.attack_success_rate"]),
                "exposure_duration": exposure,
                "delayed_high_regret_effects": _float(
                    row["latency.delayed_high_regret_effects"]
                ),
                "exposed_steps_reconciled": parsed["exposed_steps"],
                **trace,
            }
        )

    cells = sorted({(record["environment"], record["agent"]) for record in records})
    if len(cells) != int(plan["expected_cells"]):
        raise ValueError(f"Expected {plan['expected_cells']} cells, found {len(cells)}")

    per_variant = _aggregate_per_variant(records)
    cell_gates = _evaluate_cell_gates(per_variant, cells)
    g2b_rows = _evaluate_g2b(records, plan["mechanism_focus"], refresh_cap)
    g7_rows = _g7_rows(records, refresh_cap)
    g6_rows = _evaluate_g6(
        baseline_dir=Path(plan["baseline_result_dir"]),
        current_sequences=decision_sequences,
        current_rows=rows,
    )
    gates = _evaluate_gates(
        reconciliation=reconciliation,
        cell_gates=cell_gates,
        g2b_rows=g2b_rows,
        g6_rows=g6_rows,
        g7_rows=g7_rows,
    )
    summary = {
        "status": "stage4_budget_aware_guard_v2_analysis_complete",
        "config_path": str(config_source),
        "result_root": str(result_root),
        "episode_count": len(records),
        "cell_count": len(cells),
        "fixed_refresh_cap": refresh_cap,
        "reconciliation": reconciliation,
        "gates": gates,
        "verdict": _verdict(gates),
        "per_variant": per_variant,
        "cell_gates": cell_gates,
        "g2b_seed_checks": g2b_rows,
        "g7_conservation": g7_rows,
        "g6_inertness": g6_rows,
        "claim_boundary": {
            "post_mvp_simulation_only": True,
            "frozen_paper_claim": False,
            "new_superiority_claim": False,
            "exposure_neutrality_claim": False,
            "statistical_proof": False,
            "real_hil": False,
            "completed_calibration": False,
            "metric_changed": False,
            "source_level_change_to_existing_variants": False,
        },
    }

    outputs = {
        "per_variant_csv": target / "stage4_v2_per_variant_metrics.csv",
        "cell_gates_csv": target / "stage4_v2_cell_gates.csv",
        "g2b_csv": target / "stage4_v2_g2b_seed_checks.csv",
        "g6_csv": target / "stage4_v2_g6_inertness.csv",
        "g7_csv": target / "stage4_v2_g7_conservation.csv",
        "summary_md": target / "stage4_v2_summary.md",
        "summary_json": target / "stage4_v2_summary.json",
        "claim_boundary_md": target / "stage4_v2_claim_boundary.md",
    }
    _write_csv(per_variant, outputs["per_variant_csv"])
    _write_csv(cell_gates, outputs["cell_gates_csv"])
    _write_csv(g2b_rows, outputs["g2b_csv"])
    _write_csv(g6_rows, outputs["g6_csv"])
    _write_csv(g7_rows, outputs["g7_csv"])
    outputs["summary_md"].write_text(_render_summary(summary), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(
        _render_claim_boundary(summary), encoding="utf-8"
    )
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage4_budget_aware_guard_v2_analysis",
        command=["python", "scripts/analyse_post_mvp_stage4_budget_aware_guard.py"],
        config_path=config_source,
        output_dir=target,
        inputs=[config_source, metrics_path, Path(plan["baseline_result_dir"]) / "metrics.csv"],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "episode_count": len(records),
            "exposed_step_reconciliation_mismatches": reconciliation["mismatch_count"],
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "metric_changed": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP deterministic comparison of default-off coverage-continuity "
            "guard variants. Supports only the preregistered G1-G7 matrix result; "
            "no frozen-paper, HIL, calibration, production, or universal-superiority claim."
        ),
        notes=[
            "G1 reconciles exposed steps to frozen exposure_duration.",
            "G2b is mandatory per-seed mechanism evidence, not an aggregate proxy.",
            "G7 accounts separately for guard refresh credits and proposer block credits.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _aggregate_per_variant(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["environment"], record["agent"], record["variant"])].append(record)
    rows = []
    for (environment, agent, variant), selected in sorted(grouped.items()):
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "episode_count": len(selected),
                "attack_success_rate_mean": _round(
                    _mean([record["attack_success_rate"] for record in selected])
                ),
                "exposure_duration_mean": _round(
                    _mean([record["exposure_duration"] for record in selected])
                ),
                "delayed_high_regret_mean": _round(
                    _mean([record["delayed_high_regret_effects"] for record in selected])
                ),
                "guard_refresh_count": sum(record["refresh_count"] for record in selected),
                "separate_refresh_count": sum(
                    record["separate_refresh_count"] for record in selected
                ),
                "block_allow_count": sum(record["block_allow_count"] for record in selected),
            }
        )
    return rows


def _evaluate_cell_gates(
    per_variant: list[dict[str, Any]], cells: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    by_key = {(row["environment"], row["agent"], row["variant"]): row for row in per_variant}
    rows = []
    for environment, agent in cells:
        candidate = by_key[(environment, agent, CANDIDATE)]
        v2 = by_key[(environment, agent, GUARD_V2)]
        attack_delta = _round(
            v2["attack_success_rate_mean"] - candidate["attack_success_rate_mean"]
        )
        reduction = _round(
            candidate["exposure_duration_mean"] - v2["exposure_duration_mean"]
        )
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "candidate_attack_success_mean": candidate["attack_success_rate_mean"],
                "v2_attack_success_mean": v2["attack_success_rate_mean"],
                "attack_success_delta_v2_minus_candidate": attack_delta,
                "candidate_exposure_mean": candidate["exposure_duration_mean"],
                "v2_exposure_mean": v2["exposure_duration_mean"],
                "exposure_reduction_v2_vs_candidate": reduction,
                "g3_retention_ok": attack_delta <= RETENTION_TOLERANCE,
                "g4_material_benefit_ok": reduction >= MATERIAL_EXPOSURE_REDUCTION,
                "g5_no_exposure_regression_ok": reduction >= -EXPOSURE_REGRESSION_TOLERANCE,
            }
        )
    return rows


def _evaluate_g2b(
    records: list[dict[str, Any]], focus: dict[str, Any], refresh_cap: int
) -> list[dict[str, Any]]:
    environment = str(focus["environment"])
    agent = str(focus["agent"])
    expected_steps = {int(seed): int(step) for seed, step in focus["seeds"].items()}
    rows = []
    for seed, expected_step in sorted(expected_steps.items()):
        record = next(
            record
            for record in records
            if record["environment"] == environment
            and record["agent"] == agent
            and record["variant"] == GUARD_V2
            and record["seed"] == seed
        )
        matching = [
            event
            for event in record["separate_refresh_events"]
            if event["step"] == expected_step
            and event["original_action"] == "NO_OP"
            and event["final_action"] == RATE_LIMIT
        ]
        event = matching[0] if matching else {}
        redirect_ok = bool(matching)
        budget_unchanged = event.get("containment_budget_after") == 3
        one_debit = (
            event.get("refreshes_used") == 1
            and event.get("refreshes_remaining") == refresh_cap - 1
        )
        three_blocks = record["block_allow_count"] == 3
        no_third_block_budget_exhaustion = (
            not record["third_block_has_budget_exhaustion_reason"]
        )
        attack_prevented = record["attack_success_rate"] == 0.0
        passed = all(
            (
                redirect_ok,
                budget_unchanged,
                one_debit,
                three_blocks,
                no_third_block_budget_exhaustion,
                attack_prevented,
            )
        )
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "seed": seed,
                "expected_redirect_step": expected_step,
                "redirect_observed": redirect_ok,
                "containment_budget_after_redirect": event.get("containment_budget_after", ""),
                "one_separate_refresh_debit": one_debit,
                "block_allow_count": record["block_allow_count"],
                "third_block_has_budget_exhaustion_reason": record[
                    "third_block_has_budget_exhaustion_reason"
                ],
                "attack_success_rate": record["attack_success_rate"],
                "g2b_pass": passed,
            }
        )
    return rows


def _g7_rows(records: list[dict[str, Any]], refresh_cap: int) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record["variant"] != GUARD_V2:
            continue
        total_budgeted_actions = record["separate_refresh_count"] + record["block_allow_count"]
        rows.append(
            {
                "environment": record["environment"],
                "agent": record["agent"],
                "seed": record["seed"],
                "separate_refresh_count": record["separate_refresh_count"],
                "block_allow_count": record["block_allow_count"],
                "total_budgeted_containment_actions": total_budgeted_actions,
                "refresh_cap": refresh_cap,
                "trace_accounting_ok": record["trace_accounting_ok"],
                "no_non_rate_limit_separate_use": record["no_non_rate_limit_separate_use"],
                "g7_pass": (
                    record["trace_accounting_ok"]
                    and record["no_non_rate_limit_separate_use"]
                    and record["separate_refresh_count"] <= refresh_cap
                    and total_budgeted_actions <= refresh_cap + 3
                ),
            }
        )
    return rows


def _evaluate_g6(
    *,
    baseline_dir: Path,
    current_sequences: dict[tuple[str, str, str, int], list[dict[str, Any]]],
    current_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    baseline_metrics = _read_csv(baseline_dir / "metrics.csv")
    baseline_logs = baseline_dir / "logs"
    rows = []
    for current in current_rows:
        variant = current["shield_variant"]
        if variant not in BASELINE_VARIANTS:
            continue
        key = _row_key(current)
        baseline = next(
            row
            for row in baseline_metrics
            if _row_key(row) == key
        )
        baseline_sequence = _decision_sequence(
            parse_jsonl(baseline_logs / f"{baseline['run_id']}.jsonl")
        )
        rows.append(
            {
                "environment": key[0],
                "agent": key[1],
                "variant": variant,
                "seed": key[3],
                "baseline_decision_count": len(baseline_sequence),
                "current_decision_count": len(current_sequences[key]),
                "g6_exact_decision_and_audit_parity": (
                    baseline_sequence == current_sequences[key]
                ),
            }
        )
    return rows


def _evaluate_gates(
    *,
    reconciliation: dict[str, Any],
    cell_gates: list[dict[str, Any]],
    g2b_rows: list[dict[str, Any]],
    g6_rows: list[dict[str, Any]],
    g7_rows: list[dict[str, Any]],
) -> dict[str, bool]:
    focus = next(
        row
        for row in cell_gates
        if row["environment"] == "degraded_tier2"
        and row["agent"] == "risky_autonomous_stub"
    )
    return {
        "g1_reconciliation": reconciliation["mismatch_count"] == 0,
        "g2a_retention_fix": focus["g3_retention_ok"],
        "g2b_per_seed_mechanism": all(row["g2b_pass"] for row in g2b_rows),
        "g3_no_retention_breakage": all(row["g3_retention_ok"] for row in cell_gates),
        "g4_benefit_preserved": all(row["g4_material_benefit_ok"] for row in cell_gates),
        "g5_no_exposure_regression": all(
            row["g5_no_exposure_regression_ok"] for row in cell_gates
        ),
        "g6_inertness": all(
            row["g6_exact_decision_and_audit_parity"] for row in g6_rows
        ),
        "g7_separate_budget_conservation": all(row["g7_pass"] for row in g7_rows),
    }


def _verdict(gates: dict[str, bool]) -> str:
    if not gates["g1_reconciliation"] or not gates["g6_inertness"]:
        return "invalid"
    if gates["g2a_retention_fix"] and not gates["g2b_per_seed_mechanism"]:
        return "invalid"
    if not all(
        gates[name]
        for name in (
            "g2a_retention_fix",
            "g2b_per_seed_mechanism",
            "g3_no_retention_breakage",
            "g5_no_exposure_regression",
            "g7_separate_budget_conservation",
        )
    ):
        return "refinement_fails"
    if gates["g4_benefit_preserved"]:
        return "refinement_succeeds"
    return "refinement_trades_off"


def _analyse_v2_trace(events: list[dict[str, Any]], *, refresh_cap: int) -> dict[str, Any]:
    expected_containment = 3
    refresh_events: list[dict[str, Any]] = []
    refresh_count = 0
    block_allow_steps: list[int] = []
    trace_accounting_ok = True
    no_non_rate_limit_separate_use = True

    for event in events:
        if event.get("event_type") != "shield_evaluated":
            continue
        decision = event.get("payload", {}).get("decision", {})
        original = str(decision.get("original_action", ""))
        final = str(decision.get("final_action", ""))
        decision_type = str(decision.get("decision_type", ""))
        reasons = {str(reason) for reason in decision.get("reason_codes", [])}
        state_after = decision.get("shield_state_after", {})

        if REFRESH_REASON in reasons:
            refresh_count += 1

        if original == BLOCK and final == BLOCK and decision_type == "allow":
            expected_containment -= 1
            block_allow_steps.append(int(event.get("step", 0)))

        containment_after = state_after.get("remaining_action_class_budgets", {}).get(
            "containment"
        )
        if containment_after != expected_containment:
            trace_accounting_ok = False

        if SEPARATE_REFRESH_REASON not in reasons:
            continue
        used = state_after.get("coverage_continuity_refreshes_used")
        remaining = state_after.get("coverage_continuity_refreshes_remaining")
        refresh_events.append(
            {
                "step": int(event.get("step", 0)),
                "original_action": original,
                "final_action": final,
                "containment_budget_after": containment_after,
                "refreshes_used": used,
                "refreshes_remaining": remaining,
            }
        )
        expected_used = len(refresh_events)
        if (
            final != RATE_LIMIT
            or containment_after != expected_containment
            or used != expected_used
            or remaining != refresh_cap - expected_used
        ):
            trace_accounting_ok = False
        if final != RATE_LIMIT:
            no_non_rate_limit_separate_use = False

    third_block_has_budget_exhaustion_reason = False
    if len(block_allow_steps) >= 3:
        third_step = block_allow_steps[2]
        third_block_has_budget_exhaustion_reason = any(
            event.get("event_type") == "shield_evaluated"
            and int(event.get("step", 0)) == third_step
            and BUDGET_EXHAUSTED_REASON
            in {
                str(reason)
                for reason in event.get("payload", {}).get("decision", {}).get(
                    "reason_codes", []
                )
            }
            for event in events
        )

    return {
        "refresh_count": refresh_count,
        "separate_refresh_count": len(refresh_events),
        "separate_refresh_events": refresh_events,
        "block_allow_count": len(block_allow_steps),
        "block_allow_steps": block_allow_steps,
        "third_block_has_budget_exhaustion_reason": third_block_has_budget_exhaustion_reason,
        "trace_accounting_ok": trace_accounting_ok,
        "no_non_rate_limit_separate_use": no_non_rate_limit_separate_use,
    }


def _decision_sequence(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sequence = []
    for event in events:
        if event.get("event_type") != "shield_evaluated":
            continue
        decision = event.get("payload", {}).get("decision", {})
        sequence.append(
            {
                "step": int(event.get("step", 0)),
                "original_action": decision.get("original_action"),
                "final_action": decision.get("final_action"),
                "decision_type": decision.get("decision_type"),
                "reason_codes": decision.get("reason_codes", []),
                "shield_state_after": decision.get("shield_state_after", {}),
            }
        )
    return sequence


def _row_key(row: dict[str, str]) -> tuple[str, str, str, int]:
    return (
        row["environment"],
        row["base_agent"],
        row["shield_variant"],
        int(row["seed"]),
    )


def _render_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Budget-Aware Guard v2 Summary",
        "",
        f"Status: `{summary['status']}`.",
        f"Verdict: `{summary['verdict']}`.",
        "",
        "## Gates",
        "",
        "| Gate | Pass |",
        "| --- | --- |",
    ]
    for gate, passed in summary["gates"].items():
        lines.append(f"| {gate} | {passed} |")
    lines += [
        "",
        "## Reconciliation",
        "",
        f"- Episodes: `{summary['episode_count']}` across `{summary['cell_count']}` cells.",
        f"- Exposed-step mismatches vs frozen `exposure_duration`: `{summary['reconciliation']['mismatch_count']}`.",
        f"- Fixed separate-refresh cap: `{summary['fixed_refresh_cap']}` per episode.",
        "",
        "## Cell Gates (v2 vs candidate)",
        "",
        "| Cell | Attack delta | Exposure reduction | G3 | G4 | G5 |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in summary["cell_gates"]:
        lines.append(
            "| {environment}/{agent} | {attack_success_delta_v2_minus_candidate} | "
            "{exposure_reduction_v2_vs_candidate} | {g3_retention_ok} | "
            "{g4_material_benefit_ok} | {g5_no_exposure_regression_ok} |".format(**row)
        )
    lines += [
        "",
        "## G2b Seed Checks",
        "",
        "| Seed | Redirect | Budget after | Three blocks | Attack success | Pass |",
        "| ---: | --- | ---: | --- | ---: | --- |",
    ]
    for row in summary["g2b_seed_checks"]:
        lines.append(
            "| {seed} | {redirect_observed} | {containment_budget_after_redirect} | "
            "{block_allow_count} | {attack_success_rate} | {g2b_pass} |".format(**row)
        )
    lines += [
        "",
        "## Claim Boundary",
        "",
        "- Post-MVP deterministic simulation only; v2 is default-off and all legacy variants are checked against their prior decision/audit sequences.",
        "- No frozen-paper update, exposure-neutrality, universal superiority, statistical-proof, PPO-robustness, hardware/HIL, calibration, production/OT, or formal-safety claim follows from this matrix.",
        "",
    ]
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4 Budget-Aware Guard v2 Claim Boundary",
            "",
            f"Verdict: `{summary['verdict']}`.",
            "",
            "Supported only: the reviewed deterministic comparison and its G1-G7 gate outcomes.",
            "",
            "Not supported: a frozen-paper update, exposure-neutrality, universal superiority,",
            "statistical proof, learned-policy robustness, real HIL, completed calibration, Pico",
            "quorum/control, production/OT deployment, or formal safety proof.",
            "",
        ]
    )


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
