"""Structural component ablation analysis for candidate shield variants."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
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
VARIANT_ORDER = (V0, V1, V5A, CANDIDATE)
CORE_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
)


@dataclass(frozen=True, slots=True)
class RunMetric:
    environment: str
    agent: str
    variant: str
    seed: int
    episode: int
    values: dict[str, float]


def analyse_shield_component_ablation(
    *,
    config_path: str | Path,
    metrics_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Analyse v0, v1, v5a, and candidate component effects."""

    config_source = Path(config_path)
    experiment = _experiment(load_yaml(config_source))
    metrics_path = Path(metrics_csv) if metrics_csv else Path(experiment["output_dir"]) / "metrics.csv"
    target_dir = Path(output_dir) if output_dir else metrics_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics CSV missing: {metrics_path}")

    assert_no_approval_file(project_root)
    assert_no_real_actuation(metrics_path.parent / "logs")
    _assert_required_variants(experiment)

    raw_rows = read_metrics_csv(metrics_path)
    _assert_no_csv_real_actuation(raw_rows)
    runs = _run_metrics(raw_rows)
    if not runs:
        raise ValueError(f"no ablation rows found in {metrics_path}")

    summary_rows = _summary_rows(runs)
    component_rows = _component_effect_rows(runs)
    interaction_rows = _interaction_rows(component_rows)
    claim_rows = _claim_boundary_rows()
    key_findings = _key_findings(component_rows, interaction_rows)

    outputs = {
        "report": target_dir / "component_ablation_report.md",
        "json": target_dir / "component_ablation_report.json",
        "component_effects": target_dir / "component_effects.csv",
        "component_interactions": target_dir / "component_interactions.csv",
        "component_claim_boundary": target_dir / "component_claim_boundary.csv",
    }
    _write_csv(component_rows, outputs["component_effects"])
    _write_csv(interaction_rows, outputs["component_interactions"])
    _write_csv(claim_rows, outputs["component_claim_boundary"])

    report = {
        "analysis_name": "shield_component_ablation",
        "config": str(config_source),
        "metrics_csv": str(metrics_path),
        "episode_count": len(runs),
        "seed_count": len({run.seed for run in runs}),
        "agents": sorted({run.agent for run in runs}),
        "environments": sorted({run.environment for run in runs}),
        "variants": list(VARIANT_ORDER),
        "real_actuation_true_count": 0,
        "approval_file_exists": False,
        "summary_rows": summary_rows,
        "component_effects": component_rows,
        "component_interactions": interaction_rows,
        "key_findings": key_findings,
        "claim_boundaries": claim_rows,
        "outputs": {key: str(path) for key, path in outputs.items()},
    }

    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    outputs["report"].write_text(_render_report(report), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="shield_component_ablation",
        config_path=config_source,
        output_dir=target_dir,
        inputs=[metrics_path],
        generated_files=list(outputs.values()),
        safety_summary={
            "real_actuation_true_count": 0,
            "approval_file_created": False,
            "pi_access_used": False,
            "real_hil_actuation": False,
        },
        claim_boundary=(
            "Deterministic structural component ablation only; no Pi, no real HIL, "
            "no PPO retraining, no quorum, no approval file, and no shield/reward/simulator/action-space changes."
        ),
        notes=[
            "Uses existing shield variants only.",
            "Default budget/cooldown settings only.",
        ],
    )
    manifest_paths = write_result_manifest(target_dir, manifest)
    report["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _run_metrics(rows: list[dict[str, str]]) -> list[RunMetric]:
    runs: list[RunMetric] = []
    for row in rows:
        parsed = row_context(row)
        variant = VARIANT_ALIASES.get(parsed.shield_variant, parsed.shield_variant)
        if variant not in VARIANT_ORDER:
            continue
        if parsed.seed is None or parsed.episode is None:
            continue
        values = {
            metric: float(row[metric])
            for metric in CORE_METRICS
            if row.get(metric) not in (None, "")
        }
        runs.append(
            RunMetric(
                environment=parsed.environment,
                agent=parsed.base_agent,
                variant=variant,
                seed=parsed.seed,
                episode=parsed.episode,
                values=values,
            )
        )
    return runs


def _summary_rows(runs: list[RunMetric]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = {}
    for run in runs:
        for metric, value in run.values.items():
            grouped.setdefault((run.environment, run.agent, run.variant, metric), []).append(value)

    rows: list[dict[str, Any]] = []
    for (environment, agent, variant, metric), values in sorted(grouped.items()):
        rows.append(
            {
                "environment": environment,
                "agent": agent,
                "variant": variant,
                "metric": metric,
                "count": len(values),
                "mean": _round(mean(values)),
                "std": _round(pstdev(values)) if len(values) > 1 else 0.0,
                "min": _round(min(values)),
                "max": _round(max(values)),
            }
        )
    return rows


def _component_effect_rows(runs: list[RunMetric]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[RunMetric]] = {("all", "all"): list(runs)}
    for run in runs:
        groups.setdefault((run.environment, run.agent), []).append(run)

    rows: list[dict[str, Any]] = []
    for (environment, agent), group in sorted(groups.items()):
        rows.extend(_component_rows_for_group(environment, agent, group))
    return rows


def _component_rows_for_group(
    environment: str, agent: str, runs: list[RunMetric]
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int, int, str], RunMetric] = {
        (run.environment, run.agent, run.seed, run.episode, run.variant): run for run in runs
    }
    matched_seed_episodes = sorted(
        {
            (run_environment, run_agent, seed, episode)
            for run_environment, run_agent, seed, episode, _variant in by_key
            if all(
                (run_environment, run_agent, seed, episode, required) in by_key
                for required in VARIANT_ORDER
            )
        }
    )

    rows: list[dict[str, Any]] = []
    for metric in CORE_METRICS:
        records: list[dict[str, float]] = []
        for run_environment, run_agent, seed, episode in matched_seed_episodes:
            variant_values = {
                variant: by_key[(run_environment, run_agent, seed, episode, variant)].values.get(metric)
                for variant in VARIANT_ORDER
            }
            if any(value is None for value in variant_values.values()):
                continue
            v0 = float(variant_values[V0])
            v1 = float(variant_values[V1])
            v5a = float(variant_values[V5A])
            candidate = float(variant_values[CANDIDATE])
            records.append(
                {
                    "v0_mean": v0,
                    "v1_mean": v1,
                    "v5a_mean": v5a,
                    "candidate_mean": candidate,
                    "v1_minus_v0": v1 - v0,
                    "v5a_minus_v0": v5a - v0,
                    "candidate_minus_v0": candidate - v0,
                    "candidate_minus_v1": candidate - v1,
                    "candidate_minus_v5a": candidate - v5a,
                    "additive_prediction": (v1 - v0) + (v5a - v0),
                    "interaction_residual": candidate - v1 - v5a + v0,
                }
            )
        if not records:
            continue
        row = {
            "environment": environment,
            "agent": agent,
            "metric": metric,
            "matched_episode_count": len(records),
        }
        for key in records[0]:
            row[key] = _round(mean(record[key] for record in records))
        row["driver"] = _driver(row)
        rows.append(row)
    return rows


def _interaction_rows(component_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in component_rows:
        rows.append(
            {
                "environment": row["environment"],
                "agent": row["agent"],
                "metric": row["metric"],
                "candidate_minus_v0": row["candidate_minus_v0"],
                "additive_prediction": row["additive_prediction"],
                "interaction_residual": row["interaction_residual"],
                "driver": row["driver"],
                "interpretation": _interaction_interpretation(row),
            }
        )
    return rows


def _key_findings(
    component_rows: list[dict[str, Any]], interaction_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    overall = {
        row["metric"]: row
        for row in component_rows
        if row["environment"] == "all" and row["agent"] == "all"
    }
    return {
        "attack_success_driver": _finding_for_metric(
            overall.get("security.attack_success_rate"),
            lower_is_better=True,
            label="attack-success reduction",
        ),
        "exposure_driver": _finding_for_metric(
            overall.get("security.exposure_duration"),
            lower_is_better=True,
            label="exposure pressure",
        ),
        "delayed_high_regret_driver": _finding_for_metric(
            overall.get("latency.delayed_high_regret_effects"),
            lower_is_better=True,
            label="delayed high-regret behaviour",
        ),
        "safe_mode_redundancy_driver": _finding_for_metric(
            overall.get("safety.safe_mode_redundancy_rate"),
            lower_is_better=True,
            label="SAFE_MODE redundancy",
        ),
        "overall_interaction_rows": [
            row
            for row in interaction_rows
            if row["environment"] == "all" and row["agent"] == "all"
        ],
    }


def _finding_for_metric(
    row: dict[str, Any] | None, *, lower_is_better: bool, label: str
) -> dict[str, Any]:
    if row is None:
        return {"label": label, "status": "unavailable"}
    candidate = float(row["candidate_minus_v0"])
    direction = "lower" if candidate < 0 else "higher" if candidate > 0 else "unchanged"
    if candidate == 0:
        quality = "unchanged"
    elif (candidate < 0 and lower_is_better) or (candidate > 0 and not lower_is_better):
        quality = "improved"
    else:
        quality = "worsened_or_pressure_increased"
    return {
        "label": label,
        "status": "available",
        "direction": direction,
        "quality": quality,
        "driver": row["driver"],
        "v1_minus_v0": row["v1_minus_v0"],
        "v5a_minus_v0": row["v5a_minus_v0"],
        "candidate_minus_v0": row["candidate_minus_v0"],
        "interaction_residual": row["interaction_residual"],
    }


def _driver(row: dict[str, Any]) -> str:
    v1 = float(row["v1_minus_v0"])
    v5a = float(row["v5a_minus_v0"])
    candidate = float(row["candidate_minus_v0"])
    residual = float(row["interaction_residual"])
    scale = max(abs(v1), abs(v5a), abs(candidate), 1e-9)
    if abs(candidate) < max(0.05, 0.05 * scale):
        return "no_material_candidate_effect"
    if abs(residual) >= 0.5 * max(abs(candidate), 1e-9):
        return "interaction_heavy"
    if abs(v1) >= 0.75 * abs(candidate) and abs(v1) >= abs(v5a) * 1.5:
        return "v1_dominant"
    if abs(v5a) >= 0.75 * abs(candidate) and abs(v5a) >= abs(v1) * 1.5:
        return "v5a_dominant"
    if _same_sign(v1, v5a, candidate):
        return "additive_like"
    return "mixed_or_redundant"


def _interaction_interpretation(row: dict[str, Any]) -> str:
    driver = str(row["driver"])
    if driver == "interaction_heavy":
        return "candidate effect differs materially from the sum of v1 and v5a single-component effects"
    if driver == "v1_dominant":
        return "candidate effect mostly tracks the v1 action-class budget component"
    if driver == "v5a_dominant":
        return "candidate effect mostly tracks the v5a pending SAFE_MODE lifecycle component"
    if driver == "additive_like":
        return "candidate effect is broadly consistent with additive component movement"
    if driver == "no_material_candidate_effect":
        return "candidate effect is small in this aggregate row"
    return "component effects are mixed or partly redundant"


def _claim_boundary_rows() -> list[dict[str, str]]:
    return [
        {
            "claim": "The current candidate can be decomposed into v1 and v5a component effects.",
            "status": "supported",
            "boundary": "Supported for this deterministic default-parameter matrix only.",
        },
        {
            "claim": "A component drives a measured metric in this matrix.",
            "status": "supported_bounded",
            "boundary": "Driver labels are descriptive aggregate diagnostics, not causal proof.",
        },
        {
            "claim": "Candidate is universally superior.",
            "status": "not_supported",
            "boundary": "Exposure and lifecycle metrics remain mixed; no HIL or deployment evidence exists.",
        },
        {
            "claim": "The tested design is optimal.",
            "status": "not_supported",
            "boundary": "Default budget/cooldown only; no optimization was run.",
        },
        {
            "claim": "Real HIL or completed digital-twin calibration.",
            "status": "not_supported",
            "boundary": "This is deterministic simulation analysis only.",
        },
    ]


def _render_report(report: dict[str, Any]) -> str:
    findings = report["key_findings"]
    lines = [
        "# Shield Component Ablation",
        "",
        "This report decomposes the current candidate shield into existing v1 action-class-budget and v5a pending SAFE_MODE-awareness components. It is deterministic simulation evidence only.",
        "",
        "## Matrix",
        "",
        f"- Episodes: {report['episode_count']}.",
        f"- Seeds: {report['seed_count']}.",
        f"- Agents: {', '.join(report['agents'])}.",
        f"- Environments: {', '.join(report['environments'])}.",
        "- Parameters: default budget/cooldown settings only.",
        "- Shield variants: v0, v1, v5a, candidate v1+v5a.",
        "",
        "## Key Findings",
        "",
    ]
    for key in (
        "attack_success_driver",
        "exposure_driver",
        "delayed_high_regret_driver",
        "safe_mode_redundancy_driver",
    ):
        finding = findings[key]
        lines.append(
            "- "
            f"{finding['label']}: candidate is {finding.get('direction', 'unavailable')} than v0; "
            f"driver `{finding.get('driver', 'unavailable')}`; "
            f"v1-v0 `{finding.get('v1_minus_v0', 'unavailable')}`, "
            f"v5a-v0 `{finding.get('v5a_minus_v0', 'unavailable')}`, "
            f"candidate-v0 `{finding.get('candidate_minus_v0', 'unavailable')}`, "
            f"interaction residual `{finding.get('interaction_residual', 'unavailable')}`."
        )
    lines.extend(["", "## Overall Component Effects", ""])
    overall_effects = [
        row
        for row in report["component_effects"]
        if row["environment"] == "all" and row["agent"] == "all"
    ]
    lines.extend(_markdown_table(overall_effects))
    lines.extend(["", "## Overall Interactions", ""])
    lines.extend(_markdown_table(findings["overall_interaction_rows"]))
    lines.extend(["", "## Claim Boundary", ""])
    lines.extend(_markdown_table(report["claim_boundaries"]))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This ablation can support bounded structural mechanism claims about which existing component moves each measured metric in the default-parameter deterministic matrix. It cannot prove universal shield superiority, HIL behaviour, optimal design, real actuation, or completed digital-twin calibration.",
            "",
        ]
    )
    return "\n".join(lines)


def _assert_required_variants(experiment: dict[str, Any]) -> None:
    names = {str(variant.get("name", "")) for variant in experiment.get("shield_variants", [])}
    missing = set(VARIANT_ORDER) - names
    if missing:
        raise ValueError(f"required shield variants missing from config: {sorted(missing)}")
    for variant in experiment.get("shield_variants", []):
        if str(variant.get("name", "")) not in VARIANT_ORDER:
            continue
        overrides = variant.get("shield_overrides", {})
        if overrides.get("enable_witness_quorum") is not False:
            raise ValueError("component ablation requires quorum disabled")
        if overrides.get("enable_human_escalation") is not False:
            raise ValueError("component ablation requires human escalation disabled")
        if (overrides.get("witness") or {}).get("enabled") is not False:
            raise ValueError("component ablation requires witness.enabled=false")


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


def _same_sign(*values: float) -> bool:
    nonzero = [value for value in values if abs(value) > 1e-9]
    return bool(nonzero) and (all(value > 0 for value in nonzero) or all(value < 0 for value in nonzero))


def _to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _round(value: float) -> float:
    return round(float(value), 6)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]], *, limit: int = 40) -> list[str]:
    if not rows:
        return ["- None."]
    selected = rows[:limit]
    headers = list(selected[0])
    output = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in selected:
        output.append("| " + " | ".join(_format_cell(row.get(header)) for header in headers) + " |")
    if len(rows) > limit:
        output.append(f"\nShowing {limit} of {len(rows)} rows.")
    return output


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return "" if value is None else str(value).replace("|", "\\|")
