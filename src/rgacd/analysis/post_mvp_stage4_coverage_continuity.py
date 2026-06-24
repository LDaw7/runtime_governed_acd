"""Post-MVP Stage 4 coverage-continuity guard comparator analysis.

Compares the opt-in coverage-continuity guard against the v0/v1/candidate
low/low anchors over the two Stage 3 focus cells, reconciles exposed steps to the
frozen ``exposure_duration`` metric, counts guard activations, and evaluates the
preregistered thresholds from
``docs/POST_MVP_STAGE4_IMPLEMENTATION_DESIGN_REVIEW.md`` (§5).

Reads existing Stage 4 matrix outputs only. Changes no simulator/reward/shield/
metric behavior; the guard variant is an opt-in shield config already run.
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


DEFAULT_RESULT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_coverage_continuity_matrix"
)
DEFAULT_OUTPUT_DIR = DEFAULT_RESULT_DIR / "analysis"

COMPARATOR = "v0_low_low_comparator"
V1_ANCHOR = "v1_low_low_anchor"
CANDIDATE_ANCHOR = "candidate_low_low_tier_a_anchor"
GUARD = "stage4_coverage_continuity_guard"
VARIANT_ORDER = (COMPARATOR, V1_ANCHOR, CANDIDATE_ANCHOR, GUARD)

CELLS = (
    ("degraded_tier2", "heuristic_defender"),
    ("degraded_tier3", "risky_autonomous_stub"),
)

# Preregistered thresholds (design review §5), measured vs the candidate anchor.
EXPOSURE_MIN_REDUCTION = {"degraded_tier2": 2.0, "degraded_tier3": 1.0}
ATTACK_RETENTION_TOLERANCE = 0.05
LIFECYCLE_REGRESSION_TOLERANCE = 0.5


def run_stage4_coverage_continuity_analysis(
    *,
    result_dir: str | Path = DEFAULT_RESULT_DIR,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    result_root = Path(result_dir)
    target = Path(output_dir or DEFAULT_OUTPUT_DIR)
    target.mkdir(parents=True, exist_ok=True)

    assert_no_approval_file(project_root)
    assert_no_real_actuation(result_root)

    per_variant: list[dict[str, Any]] = []
    reconcile_mismatch = 0
    reconcile_total = 0
    inputs: list[Path] = []
    for environment, agent in CELLS:
        cell_dir = result_root / f"{environment}_{agent}"
        metrics_path = cell_dir / "metrics.csv"
        logs_dir = cell_dir / "logs"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing Stage 4 metrics: {metrics_path}")
        inputs.append(metrics_path)
        rows = _read_csv(metrics_path)
        for variant in VARIANT_ORDER:
            selected = [r for r in rows if r["shield_variant"] == variant]
            if not selected:
                raise ValueError(f"No rows for {environment}/{agent}/{variant}")
            exposed_steps: list[int] = []
            guard_activations = 0
            for r in selected:
                reconcile_total += 1
                events = parse_jsonl(logs_dir / f"{r['run_id']}.jsonl")
                feat = analyse_episode(events)
                expected = int(round(_float(r["security.exposure_duration"])))
                if feat["exposed_steps"] != expected:
                    reconcile_mismatch += 1
                exposed_steps.append(feat["exposed_steps"])
                guard_activations += _count_guard_activations(events)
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
                    "containment_time_mean": _round(
                        _mean([_float(r["security.containment_time"]) for r in selected])
                    ),
                    "delayed_high_regret_mean": _round(
                        _mean(
                            [_float(r["latency.delayed_high_regret_effects"]) for r in selected]
                        )
                    ),
                    "guard_activation_count": guard_activations,
                }
            )

    by_key = {(r["environment"], r["variant"]): r for r in per_variant}
    cell_evals: list[dict[str, Any]] = []
    for environment, agent in CELLS:
        v0 = by_key[(environment, COMPARATOR)]
        cand = by_key[(environment, CANDIDATE_ANCHOR)]
        guard = by_key[(environment, GUARD)]
        cand_attack_delta_vs_v0 = _round(
            cand["attack_success_rate_mean"] - v0["attack_success_rate_mean"]
        )
        guard_attack_delta_vs_v0 = _round(
            guard["attack_success_rate_mean"] - v0["attack_success_rate_mean"]
        )
        exposure_reduction_vs_candidate = _round(
            cand["exposure_duration_mean"] - guard["exposure_duration_mean"]
        )
        lifecycle_delta_vs_candidate = _round(
            guard["delayed_high_regret_mean"] - cand["delayed_high_regret_mean"]
        )
        retention_ok = (
            guard["attack_success_rate_mean"] - cand["attack_success_rate_mean"]
        ) <= ATTACK_RETENTION_TOLERANCE
        exposure_ok = exposure_reduction_vs_candidate >= EXPOSURE_MIN_REDUCTION[environment]
        lifecycle_ok = lifecycle_delta_vs_candidate <= LIFECYCLE_REGRESSION_TOLERANCE
        cell_evals.append(
            {
                "environment": environment,
                "agent": agent,
                "guard_activation_count": guard["guard_activation_count"],
                "candidate_attack_delta_vs_v0": cand_attack_delta_vs_v0,
                "guard_attack_delta_vs_v0": guard_attack_delta_vs_v0,
                "candidate_exposure_mean": cand["exposure_duration_mean"],
                "guard_exposure_mean": guard["exposure_duration_mean"],
                "exposure_reduction_vs_candidate": exposure_reduction_vs_candidate,
                "exposure_min_required": EXPOSURE_MIN_REDUCTION[environment],
                "lifecycle_delta_vs_candidate": lifecycle_delta_vs_candidate,
                "retention_ok": retention_ok,
                "exposure_ok": exposure_ok,
                "lifecycle_ok": lifecycle_ok,
                "cell_strict_pass": retention_ok and exposure_ok and lifecycle_ok,
            }
        )

    reconciliation_ok = reconcile_mismatch == 0
    all_strict = reconciliation_ok and all(c["cell_strict_pass"] for c in cell_evals)
    any_exposure_with_retention = any(
        c["exposure_ok"] and c["retention_ok"] for c in cell_evals
    )
    retention_lost = any(not c["retention_ok"] for c in cell_evals)
    if all_strict:
        verdict = "strict_pass"
        interpretation = (
            "Guard reduced exposure past the preregistered floor in both cells while "
            "retaining attack-success and without lifecycle regression. Candidate for "
            "Phase 4 confirmation only; not a frozen-paper or superiority claim."
        )
    elif any_exposure_with_retention and not retention_lost:
        verdict = "partial_followup"
        interpretation = (
            "Guard met the exposure floor with retention in at least one cell but not "
            "both. Mechanism plausible but not general; redesign or split by cell."
        )
    else:
        verdict = "fail_stop"
        interpretation = (
            "Guard did not reduce exposure past the preregistered floor in both cells "
            "(or eroded attack-success). Stop the coverage-continuity guard line and "
            "keep it as a bounded negative result."
        )

    summary = {
        "status": "stage4_coverage_continuity_analysis_complete",
        "result_root": str(result_root),
        "episode_count": reconcile_total,
        "reconciliation": {
            "total": reconcile_total,
            "mismatch_count": reconcile_mismatch,
            "all_reconcile": reconciliation_ok,
        },
        "preregistered_thresholds": {
            "exposure_min_reduction_vs_candidate": EXPOSURE_MIN_REDUCTION,
            "attack_retention_tolerance": ATTACK_RETENTION_TOLERANCE,
            "lifecycle_regression_tolerance": LIFECYCLE_REGRESSION_TOLERANCE,
        },
        "verdict": verdict,
        "interpretation": interpretation,
        "cell_evaluations": cell_evals,
        "claim_boundary": {
            "post_mvp_simulation_only": True,
            "frozen_paper_claim": False,
            "new_superiority_claim": False,
            "exposure_neutrality_claim": False,
            "real_hil": False,
            "completed_calibration": False,
            "metric_changed": False,
            "source_level_change_to_existing_variants": False,
        },
    }

    outputs = {
        "per_variant_csv": target / "stage4_per_variant_metrics.csv",
        "cell_eval_csv": target / "stage4_cell_pass_fail.csv",
        "summary_md": target / "stage4_coverage_continuity_summary.md",
        "summary_json": target / "stage4_coverage_continuity_summary.json",
        "claim_boundary_md": target / "stage4_claim_boundary.md",
    }
    _write_csv(per_variant, outputs["per_variant_csv"])
    _write_csv(cell_evals, outputs["cell_eval_csv"])
    outputs["summary_md"].write_text(_render_summary(summary, per_variant), encoding="utf-8")
    outputs["claim_boundary_md"].write_text(_render_claim_boundary(summary), encoding="utf-8")
    outputs["summary_json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    safety_scan = scan_result_tree_for_real_actuation(result_root)
    manifest = create_result_manifest(
        run_name="post_mvp_stage4_coverage_continuity_analysis",
        command=["python", "scripts/analyse_post_mvp_stage4_coverage_continuity.py"],
        config_path=Path("docs/POST_MVP_STAGE4_IMPLEMENTATION_DESIGN_REVIEW.md"),
        output_dir=target,
        inputs=inputs,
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
            "Post-MVP deterministic simulation comparison of an opt-in shield guard "
            "variant. No metric/simulator/reward change, no change to existing "
            "variants, and no HIL/calibration/production/superiority claim."
        ),
        notes=["Reconciles exposed steps to the frozen exposure_duration metric."],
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


def _render_summary(summary: dict[str, Any], per_variant: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 4 Coverage-Continuity Guard Comparator Summary",
        "",
        f"Status: `{summary['status']}`.",
        f"Verdict: `{summary['verdict']}`.",
        "",
        summary["interpretation"],
        "",
        "## Reconciliation",
        "",
        f"- Episodes: `{summary['episode_count']}`.",
        f"- Exposed-step vs frozen `exposure_duration` mismatches: `{summary['reconciliation']['mismatch_count']}`.",
        "",
        "## Per-Variant Means",
        "",
        "| Cell | Variant | Attack succ | Exposure | Delayed-HGR | Guard activations |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in per_variant:
        lines.append(
            "| {environment}/{agent} | {variant} | {attack_success_rate_mean} | "
            "{exposure_duration_mean} | {delayed_high_regret_mean} | {guard_activation_count} |".format(**r)
        )
    lines += [
        "",
        "## Cell Pass/Fail (vs candidate anchor; preregistered §5 thresholds)",
        "",
        "| Cell | Guard acts | Exposure reduction | Required | Attack retained | Lifecycle ok | Strict pass |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for c in summary["cell_evaluations"]:
        lines.append(
            "| {environment}/{agent} | {guard_activation_count} | {exposure_reduction_vs_candidate} | "
            "{exposure_min_required} | {retention_ok} | {lifecycle_ok} | {cell_strict_pass} |".format(**c)
        )
    lines += [
        "",
        "## Boundary",
        "",
        "- Post-MVP deterministic simulation only; opt-in guard variant; existing/frozen variants unchanged.",
        "- No metric/simulator/reward/action-space change; no real HIL, completed calibration, production/OT, exposure-neutrality, or universal-superiority claim; not folded into the frozen paper.",
        "",
    ]
    return "\n".join(lines)


def _render_claim_boundary(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 4 Coverage-Continuity Guard Claim Boundary",
            "",
            f"Verdict: `{summary['verdict']}`.",
            "",
            "Supported: a bounded post-MVP deterministic-simulation comparison of an opt-in",
            "shield guard against the v0/v1/candidate low/low anchors over two focus cells,",
            "with exposed-step counts reconciled to the frozen exposure_duration metric.",
            "",
            "Not supported: exposure-neutrality, universal candidate/guard superiority, a frozen-paper",
            "update, real HIL, completed digital-twin calibration, Pico quorum, production/OT deployment,",
            "PPO robustness, or formal safety proof. The guard changes no existing variant, metric,",
            "simulator, reward, or action-space behavior.",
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
