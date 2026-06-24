"""Post-MVP Stage 4 multi-cell generality analyzer.

Cell-agnostic: discovers every (environment, base_agent) cell in a Stage 4
matrix, reconciles exposed steps to the frozen ``exposure_duration``, and
evaluates the coverage-continuity guard against the candidate anchor under the
preregistered cross-cell generality criteria. Reused for both the deterministic
cross-cell matrix and the PPO shield-in-loop evaluation matrix.

Reads existing matrix outputs only; changes no metric/simulator/reward/shield.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import parse_jsonl
from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import analyse_episode
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import (
    assert_no_approval_file,
    assert_no_real_actuation,
    scan_result_tree_for_real_actuation,
)


CANDIDATE_ANCHOR = "candidate_low_low_tier_a_anchor"
GUARD = "stage4_coverage_continuity_guard"

# Preregistered generality thresholds (docs/POST_MVP_STAGE4_CROSS_CELL_GENERALITY_PLAN.md).
RETENTION_TOLERANCE = 0.05
EXPOSURE_REGRESSION_TOLERANCE = 0.25
HIGH_EXPOSURE_THRESHOLD = 3.0
MATERIAL_REDUCTION_MIN = 1.0


def run_stage4_generality_analysis(
    *,
    result_dir: str | Path,
    output_dir: str | Path,
    label: str = "stage4_generality",
    guard_variant: str = GUARD,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    result_root = Path(result_dir)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    metrics_path = result_root / "metrics.csv"
    logs_dir = result_root / "logs"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing matrix metrics: {metrics_path}")
    rows = _read_csv(metrics_path)

    cells = sorted({(r["environment"], r["base_agent"]) for r in rows})
    per_variant: list[dict[str, Any]] = []
    reconcile_total = 0
    reconcile_mismatch = 0

    for environment, agent in cells:
        for variant in sorted({r["shield_variant"] for r in rows}):
            selected = [
                r
                for r in rows
                if r["environment"] == environment
                and r["base_agent"] == agent
                and r["shield_variant"] == variant
            ]
            if not selected:
                continue
            exposed_steps: list[int] = []
            guard_acts = 0
            for r in selected:
                reconcile_total += 1
                events = parse_jsonl(logs_dir / f"{r['run_id']}.jsonl")
                feat = analyse_episode(events)
                if feat["exposed_steps"] != int(round(_float(r["security.exposure_duration"]))):
                    reconcile_mismatch += 1
                exposed_steps.append(feat["exposed_steps"])
                guard_acts += _count_guard_activations(events)
            per_variant.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "variant": variant,
                    "episode_count": len(selected),
                    "attack_success_rate_mean": _round(
                        _mean([_float(r["security.attack_success_rate"]) for r in selected])
                    ),
                    "exposure_duration_mean": _round(
                        _mean([_float(r["security.exposure_duration"]) for r in selected])
                    ),
                    "exposed_steps_reconciled_mean": _round(_mean(exposed_steps)),
                    "delayed_high_regret_mean": _round(
                        _mean([_float(r["latency.delayed_high_regret_effects"]) for r in selected])
                    ),
                    "guard_activation_count": guard_acts,
                }
            )

    by_key = {(r["environment"], r["agent"], r["variant"]): r for r in per_variant}
    cell_evals: list[dict[str, Any]] = []
    for environment, agent in cells:
        cand = by_key.get((environment, agent, CANDIDATE_ANCHOR))
        guard = by_key.get((environment, agent, guard_variant))
        if cand is None or guard is None:
            continue
        reduction = _round(cand["exposure_duration_mean"] - guard["exposure_duration_mean"])
        retention_ok = (
            guard["attack_success_rate_mean"] - cand["attack_success_rate_mean"]
        ) <= RETENTION_TOLERANCE
        no_regression_ok = guard["exposure_duration_mean"] <= (
            cand["exposure_duration_mean"] + EXPOSURE_REGRESSION_TOLERANCE
        )
        high_exposure = cand["exposure_duration_mean"] >= HIGH_EXPOSURE_THRESHOLD
        material_ok = (not high_exposure) or (reduction >= MATERIAL_REDUCTION_MIN)
        cell_evals.append(
            {
                "environment": environment,
                "agent": agent,
                "guard_activation_count": guard["guard_activation_count"],
                "candidate_attack_mean": cand["attack_success_rate_mean"],
                "guard_attack_mean": guard["attack_success_rate_mean"],
                "candidate_exposure_mean": cand["exposure_duration_mean"],
                "guard_exposure_mean": guard["exposure_duration_mean"],
                "exposure_reduction": reduction,
                "high_exposure_cell": high_exposure,
                "delayed_hgr_delta_guard_minus_candidate": _round(
                    guard["delayed_high_regret_mean"] - cand["delayed_high_regret_mean"]
                ),
                "retention_ok": retention_ok,
                "no_regression_ok": no_regression_ok,
                "material_reduction_ok": material_ok,
                "cell_pass": retention_ok and no_regression_ok and material_ok,
            }
        )

    reconciliation_ok = reconcile_mismatch == 0
    retention_all = all(c["retention_ok"] for c in cell_evals)
    no_regression_all = all(c["no_regression_ok"] for c in cell_evals)
    high_cells = [c for c in cell_evals if c["high_exposure_cell"]]
    material_high = [c for c in high_cells if c["exposure_reduction"] >= MATERIAL_REDUCTION_MIN]

    if not (reconciliation_ok and retention_all and no_regression_all):
        verdict = "fails_generality"
        interpretation = (
            "Retention broke or exposure materially worsened in at least one cell "
            "(or reconciliation failed). The guard does not generalize as specified."
        )
    elif high_cells and len(material_high) == len(high_cells):
        verdict = "generalizes"
        interpretation = (
            "Across all tested cells: attack-success retained, no exposure regression, "
            "and material exposure reduction in every high-exposure cell. Bounded "
            "multi-cell deterministic evidence only."
        )
    else:
        verdict = "partial_generality"
        interpretation = (
            "Attack-success retained and no exposure regression in all cells, but "
            "material exposure reduction held in only some (or no) high-exposure cells. "
            "The guard does no harm and helps where exposure is high enough, but the "
            "effect is regime-dependent."
        )

    summary = {
        "status": "stage4_generality_analysis_complete",
        "label": label,
        "guard_variant": guard_variant,
        "result_root": str(result_root),
        "cell_count": len(cell_evals),
        "episode_count": reconcile_total,
        "reconciliation": {
            "total": reconcile_total,
            "mismatch_count": reconcile_mismatch,
            "all_reconcile": reconciliation_ok,
        },
        "preregistered_thresholds": {
            "retention_tolerance": RETENTION_TOLERANCE,
            "exposure_regression_tolerance": EXPOSURE_REGRESSION_TOLERANCE,
            "high_exposure_threshold": HIGH_EXPOSURE_THRESHOLD,
            "material_reduction_min": MATERIAL_REDUCTION_MIN,
        },
        "verdict": verdict,
        "interpretation": interpretation,
        "high_exposure_cells": len(high_cells),
        "high_exposure_cells_with_material_reduction": len(material_high),
        "cell_evaluations": cell_evals,
        "claim_boundary": {
            "post_mvp_simulation_only": True,
            "frozen_paper_claim": False,
            "new_superiority_claim": False,
            "exposure_neutrality_claim": False,
            "statistical_proof": False,
            "real_hil": False,
            "metric_changed": False,
            "source_level_change_to_existing_variants": False,
        },
    }

    outputs = {
        "per_variant_csv": target / "stage4_generality_per_variant.csv",
        "cell_eval_csv": target / "stage4_generality_cell_pass_fail.csv",
        "summary_md": target / "stage4_generality_summary.md",
        "summary_json": target / "stage4_generality_summary.json",
    }
    _write_csv(per_variant, outputs["per_variant_csv"])
    _write_csv(cell_evals, outputs["cell_eval_csv"])
    outputs["summary_md"].write_text(_render(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name=f"post_mvp_{label}",
        command=["python", "scripts/analyse_post_mvp_stage4_generality.py"],
        config_path=Path("docs/POST_MVP_STAGE4_CROSS_CELL_GENERALITY_PLAN.md"),
        output_dir=target,
        inputs=[metrics_path],
        generated_files=list(outputs.values()),
        safety_summary={
            "post_mvp_simulation_only": True,
            "episode_count": reconcile_total,
            "exposed_step_reconciliation_mismatches": reconcile_mismatch,
            "real_actuation_true_count": safety_scan.real_actuation_true_count,
            "approval_file_created": False,
            "metric_changed": False,
            "frozen_paper_claim": False,
        },
        claim_boundary=(
            "Post-MVP deterministic multi-cell comparison of an opt-in shield guard. "
            "No metric/simulator/reward change; no HIL/calibration/production/"
            "superiority/generality-beyond-tested-cells claim."
        ),
        notes=["Reconciles exposed steps to the frozen exposure_duration metric per cell."],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {k: str(v) for k, v in outputs.items()}
    summary["outputs"].update({k: str(v) for k, v in manifest_paths.items()})
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _count_guard_activations(events: list[dict[str, Any]]) -> int:
    count = 0
    for ev in events:
        if ev.get("event_type") != "shield_evaluated":
            continue
        reasons = ev.get("payload", {}).get("decision", {}).get("reason_codes", [])
        if any(str(reason) == "coverage_continuity:refresh_rate_limit" for reason in reasons):
            count += 1
    return count


def _render(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Generality Analysis Summary",
        "",
        f"Label: `{summary['label']}`. Status: `{summary['status']}`. Verdict: `{summary['verdict']}`.",
        "",
        summary["interpretation"],
        "",
        f"- Cells: `{summary['cell_count']}`; episodes: `{summary['episode_count']}`.",
        f"- Reconciliation mismatches vs frozen exposure_duration: `{summary['reconciliation']['mismatch_count']}`.",
        f"- High-exposure cells with material reduction: `{summary['high_exposure_cells_with_material_reduction']}/{summary['high_exposure_cells']}`.",
        "",
        "## Per-Cell (guard vs candidate anchor)",
        "",
        "| Cell | Guard acts | Cand exp | Guard exp | Reduction | High-exp | Attack retained | No regression | Material | Pass |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    for c in summary["cell_evaluations"]:
        lines.append(
            "| {environment}/{agent} | {guard_activation_count} | {candidate_exposure_mean} | "
            "{guard_exposure_mean} | {exposure_reduction} | {high_exposure_cell} | {retention_ok} | "
            "{no_regression_ok} | {material_reduction_ok} | {cell_pass} |".format(**c)
        )
    lines += [
        "",
        "## Boundary",
        "",
        "- Post-MVP deterministic simulation only; opt-in guard; existing/frozen variants unchanged.",
        "- No metric/simulator/reward/action-space change; no exposure-neutrality, statistical-proof, real-HIL, calibration, production/OT, or frozen-paper claim. 'Generalizes' means only across the tested cells.",
        "",
    ]
    return "\n".join(lines)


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
