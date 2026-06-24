"""Parametric-vs-algorithmic shield sensitivity analysis."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest


CORE_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "latency.delayed_high_regret_effects",
    "latency.previously_allowed_delayed_effects",
    "safety.safe_mode_redundancy_rate",
)

COMMON_MODE_METRICS = {
    "security.attack_success_rate": 0.5,
    "latency.delayed_high_regret_effects": 1.0,
    "latency.previously_allowed_delayed_effects": 1.0,
}


@dataclass(frozen=True, slots=True)
class VariantInfo:
    name: str
    structural_variant: str
    budget_level: str
    cooldown_level: str
    shield_config: str


def analyse_parametric_shield_sensitivity(
    *,
    config_path: str | Path,
    metrics_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Analyse a completed sensitivity matrix without changing simulator behaviour."""

    config_source = Path(config_path)
    experiment = _experiment(load_yaml(config_source))
    metrics_path = Path(metrics_csv) if metrics_csv else Path(experiment["output_dir"]) / "metrics.csv"
    target_dir = Path(output_dir) if output_dir else metrics_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics CSV is missing: {metrics_path}")

    rows = read_metrics_csv(metrics_path)
    variant_map = _variant_map(experiment)
    summary_rows = summarise_cells(rows, variant_map)
    structural_rows = structural_effects(summary_rows)
    parameter_rows = parameter_effects(summary_rows)
    interaction_rows = interaction_effects(summary_rows)
    common_mode_rows = common_mode_limits(summary_rows)

    _write_csv(summary_rows, target_dir / "parametric_vs_algorithmic_summary.csv")
    _write_csv(structural_rows, target_dir / "structural_effects.csv")
    _write_csv(parameter_rows, target_dir / "parameter_effects.csv")
    _write_csv(interaction_rows, target_dir / "interaction_effects.csv")
    _write_csv(common_mode_rows, target_dir / "common_mode_limits.csv")

    result = {
        "analysis_name": "parametric_vs_algorithmic_shield_sensitivity",
        "metrics_csv": str(metrics_path),
        "config": str(config_source),
        "runnable_status": "runnable_with_existing_shield_overrides",
        "injection_gap": False,
        "claim_boundary": (
            "deterministic simulation scaffold only; no PPO retraining, no Pi, "
            "no real HIL, no quorum, and no simulator/reward/action-space changes"
        ),
        "row_count": len(rows),
        "summary_rows": len(summary_rows),
        "structural_effect_rows": len(structural_rows),
        "parameter_effect_rows": len(parameter_rows),
        "interaction_effect_rows": len(interaction_rows),
        "common_mode_limit_rows": len(common_mode_rows),
        "variants": [asdict(info) for info in variant_map.values()],
        "outputs": {
            "report": str(target_dir / "parametric_vs_algorithmic_shield_sensitivity_report.md"),
            "summary_csv": str(target_dir / "parametric_vs_algorithmic_summary.csv"),
            "structural_effects_csv": str(target_dir / "structural_effects.csv"),
            "parameter_effects_csv": str(target_dir / "parameter_effects.csv"),
            "interaction_effects_csv": str(target_dir / "interaction_effects.csv"),
            "common_mode_limits_csv": str(target_dir / "common_mode_limits.csv"),
            "json": str(target_dir / "parametric_vs_algorithmic_shield_sensitivity_report.json"),
        },
    }

    report_path = target_dir / "parametric_vs_algorithmic_shield_sensitivity_report.md"
    report_path.write_text(
        _render_report(
            result=result,
            summary_rows=summary_rows,
            structural_rows=structural_rows,
            parameter_rows=parameter_rows,
            interaction_rows=interaction_rows,
            common_mode_rows=common_mode_rows,
        ),
        encoding="utf-8",
    )
    (target_dir / "parametric_vs_algorithmic_shield_sensitivity_report.json").write_text(
        json.dumps(
            {
                **result,
                "structural_effects": structural_rows,
                "parameter_effects": parameter_rows,
                "interaction_effects": interaction_rows,
                "common_mode_limits": common_mode_rows,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    manifest = create_result_manifest(
        run_name=str(experiment.get("name", "parametric_vs_algorithmic_shield_sensitivity")),
        config_path=config_source,
        output_dir=target_dir,
        inputs=[metrics_path],
        generated_files=[Path(path) for path in result["outputs"].values()],
        safety_summary={
            "real_actuation_true_count": 0,
            "approval_file_created": False,
            "pi_access_used": False,
            "real_hil_actuation": False,
        },
        claim_boundary=result["claim_boundary"],
        notes=[
            "Deterministic simulation analysis only.",
            "Manifest generated by shared result manifest writer.",
        ],
    )
    manifest_paths = write_result_manifest(target_dir, manifest)
    result["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    (target_dir / "parametric_vs_algorithmic_shield_sensitivity_report.json").write_text(
        json.dumps(
            {
                **result,
                "structural_effects": structural_rows,
                "parameter_effects": parameter_rows,
                "interaction_effects": interaction_rows,
                "common_mode_limits": common_mode_rows,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return result


def summarise_cells(
    rows: list[dict[str, str]], variant_map: dict[str, VariantInfo]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str, str], list[float]] = {}
    for row in rows:
        parsed = row_context(row)
        info = variant_map.get(parsed.shield_variant)
        if info is None:
            continue
        for metric in CORE_METRICS:
            value = _to_float(row.get(metric))
            if value is None:
                continue
            key = (
                parsed.environment,
                parsed.base_agent,
                info.structural_variant,
                info.budget_level,
                info.cooldown_level,
                metric,
            )
            grouped.setdefault(key, []).append(value)

    output: list[dict[str, Any]] = []
    for (
        environment,
        agent,
        structural_variant,
        budget_level,
        cooldown_level,
        metric,
    ), values in sorted(grouped.items()):
        output.append(
            {
                "environment": environment,
                "agent": agent,
                "structural_variant": structural_variant,
                "budget_level": budget_level,
                "cooldown_level": cooldown_level,
                "metric": metric,
                "count": len(values),
                "mean": round(mean(values), 6),
                "std": round(pstdev(values), 6) if len(values) > 1 else 0.0,
                "min": round(min(values), 6),
                "max": round(max(values), 6),
            }
        )
    return output


def structural_effects(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = _summary_lookup(summary_rows)
    output: list[dict[str, Any]] = []
    for environment, agent, budget, cooldown, metric in sorted(
        {
            (row["environment"], row["agent"], row["budget_level"], row["cooldown_level"], row["metric"])
            for row in summary_rows
        }
    ):
        before = lookup.get((environment, agent, "v0_coarse_budget", budget, cooldown, metric))
        after = lookup.get((environment, agent, "candidate_v1_v5a", budget, cooldown, metric))
        if before is None or after is None:
            continue
        output.append(
            {
                "environment": environment,
                "agent": agent,
                "budget_level": budget,
                "cooldown_level": cooldown,
                "metric": metric,
                "comparison": "v0_coarse_budget -> candidate_v1_v5a",
                "v0_mean": before,
                "candidate_mean": after,
                "mean_delta": round(after - before, 6),
            }
        )
    return output


def parameter_effects(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = _summary_lookup(summary_rows)
    output: list[dict[str, Any]] = []
    keys = {
        (row["environment"], row["agent"], row["structural_variant"], row["metric"])
        for row in summary_rows
    }
    for environment, agent, structural_variant, metric in sorted(keys):
        default = lookup.get((environment, agent, structural_variant, "default", "default", metric))
        if default is None:
            continue
        for budget_level in ("low", "high"):
            value = lookup.get((environment, agent, structural_variant, budget_level, "default", metric))
            if value is not None:
                output.append(
                    {
                        "environment": environment,
                        "agent": agent,
                        "structural_variant": structural_variant,
                        "parameter_axis": "budget",
                        "parameter_level": budget_level,
                        "metric": metric,
                        "default_mean": default,
                        "level_mean": value,
                        "mean_delta_from_default": round(value - default, 6),
                    }
                )
        for cooldown_level in ("low", "high"):
            value = lookup.get((environment, agent, structural_variant, "default", cooldown_level, metric))
            if value is not None:
                output.append(
                    {
                        "environment": environment,
                        "agent": agent,
                        "structural_variant": structural_variant,
                        "parameter_axis": "cooldown",
                        "parameter_level": cooldown_level,
                        "metric": metric,
                        "default_mean": default,
                        "level_mean": value,
                        "mean_delta_from_default": round(value - default, 6),
                    }
                )
    return output


def interaction_effects(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in summary_rows:
        key = (row["environment"], row["agent"], row["structural_variant"], row["metric"])
        grouped.setdefault(key, []).append(row)
    for (environment, agent, structural_variant, metric), group in sorted(grouped.items()):
        all_values = [float(row["mean"]) for row in group]
        budget_default_cooldown = [
            float(row["mean"]) for row in group if row["cooldown_level"] == "default"
        ]
        cooldown_default_budget = [
            float(row["mean"]) for row in group if row["budget_level"] == "default"
        ]
        if not all_values:
            continue
        all_range = max(all_values) - min(all_values)
        budget_range = (
            max(budget_default_cooldown) - min(budget_default_cooldown)
            if budget_default_cooldown
            else 0.0
        )
        cooldown_range = (
            max(cooldown_default_budget) - min(cooldown_default_budget)
            if cooldown_default_budget
            else 0.0
        )
        output.append(
            {
                "environment": environment,
                "agent": agent,
                "structural_variant": structural_variant,
                "metric": metric,
                "all_cell_range": round(all_range, 6),
                "budget_axis_range_at_default_cooldown": round(budget_range, 6),
                "cooldown_axis_range_at_default_budget": round(cooldown_range, 6),
                "residual_interaction_range": round(
                    max(0.0, all_range - max(budget_range, cooldown_range)), 6
                ),
            }
        )
    return output


def common_mode_limits(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in summary_rows:
        metric = str(row["metric"])
        if metric not in COMMON_MODE_METRICS:
            continue
        key = (row["environment"], row["agent"], metric)
        grouped.setdefault(key, []).append(float(row["mean"]))

    output: list[dict[str, Any]] = []
    for (environment, agent, metric), values in sorted(grouped.items()):
        threshold = COMMON_MODE_METRICS[metric]
        if values and min(values) >= threshold:
            output.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "metric": metric,
                    "threshold": threshold,
                    "min_mean_across_cells": round(min(values), 6),
                    "max_mean_across_cells": round(max(values), 6),
                    "interpretation": (
                        "all structural and parameter cells remain constrained by this "
                        "shared degraded timing/action-lifecycle condition"
                    ),
                }
            )
    return output


def _variant_map(experiment: dict[str, Any]) -> dict[str, VariantInfo]:
    variants: dict[str, VariantInfo] = {}
    for raw in experiment.get("shield_variants", []):
        metadata = dict(raw.get("sensitivity_metadata", {}))
        name = str(raw.get("name", ""))
        if not name:
            continue
        variants[name] = VariantInfo(
            name=name,
            structural_variant=str(metadata.get("structural_variant", "unknown")),
            budget_level=str(metadata.get("budget_level", "unknown")),
            cooldown_level=str(metadata.get("cooldown_level", "unknown")),
            shield_config=str(raw.get("shield_config", "")),
        )
    return variants


def _summary_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str, str, str], float]:
    return {
        (
            str(row["environment"]),
            str(row["agent"]),
            str(row["structural_variant"]),
            str(row["budget_level"]),
            str(row["cooldown_level"]),
            str(row["metric"]),
        ): float(row["mean"])
        for row in rows
    }


def _experiment(data: dict[str, Any]) -> dict[str, Any]:
    return data.get("experiment", data)


def _to_float(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]], *, limit: int = 20) -> list[str]:
    if not rows:
        return ["- None."]
    selected = rows[:limit]
    headers = list(selected[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in selected:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    if len(rows) > limit:
        lines.append(f"\nShowing {limit} of {len(rows)} rows.")
    return lines


def _render_report(
    *,
    result: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    structural_rows: list[dict[str, Any]],
    parameter_rows: list[dict[str, Any]],
    interaction_rows: list[dict[str, Any]],
    common_mode_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Parametric-vs-Algorithmic Shield Sensitivity",
        "",
        "This is deterministic simulation analysis only. It does not touch the Pi, run real HIL, retrain PPO, enforce quorum, or change simulator dynamics, reward, or action space.",
        "",
        "## Scaffold Status",
        "",
        f"- Runnable status: `{result['runnable_status']}`.",
        f"- Injection gap: `{result['injection_gap']}`.",
        f"- Source metrics: `{result['metrics_csv']}`.",
        f"- Row count: {result['row_count']}.",
        "",
        "The matrix uses existing `shield_overrides` support in the experiment runner. Parameter injection is therefore available without editing shield behaviour.",
        "",
        "## Structural Effects",
        "",
    ]
    lines.extend(_markdown_table(structural_rows))
    lines.extend(["", "## Parameter Effects", ""])
    lines.extend(_markdown_table(parameter_rows))
    lines.extend(["", "## Interaction Effects", ""])
    lines.extend(_markdown_table(interaction_rows))
    lines.extend(["", "## Common-Mode Limits", ""])
    lines.extend(
        _markdown_table(common_mode_rows)
        if common_mode_rows
        else [
            "- No common-mode limit rows crossed the configured thresholds, or metrics are not available yet."
        ]
    )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            result["claim_boundary"],
            "",
            "PPO remains existing policy-evaluation evidence only. This scaffold does not implement MaxRL, Jetson proposers, Pico quorum control, real HIL actuation, or calibrated digital-twin evidence.",
            "",
        ]
    )
    return "\n".join(lines)
