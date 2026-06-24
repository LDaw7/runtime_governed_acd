"""Shield-ablation summaries for non-RL governance smoke tests."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


ABLATION_ORDER = (
    "no_shield",
    "legality_only",
    "legality_cooldown_budget",
    "legality_cooldown_budget_anti_oscillation",
    "legality_cooldown_budget_anti_oscillation_risk_gate",
    "full_witness_quorum",
    "full_hitl_disabled",
)

ABLATION_PAIRS = (
    ("no_shield", "legality_only"),
    ("legality_only", "legality_cooldown_budget"),
    ("legality_cooldown_budget", "legality_cooldown_budget_anti_oscillation"),
    (
        "legality_cooldown_budget_anti_oscillation",
        "legality_cooldown_budget_anti_oscillation_risk_gate",
    ),
    ("legality_cooldown_budget_anti_oscillation_risk_gate", "full_witness_quorum"),
    ("full_witness_quorum", "full_hitl_disabled"),
)

KEY_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.false_isolation_rate",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
    "safety.safe_mode_activation_count",
    "safety.safe_mode_already_active_count",
    "safety.safe_mode_redundancy_rate",
    "availability.safe_mode_active_steps",
    "latency.delayed_actions_queued",
    "latency.delayed_actions_executed",
    "latency.previously_allowed_delayed_effects",
    "latency.delayed_high_regret_effects",
)

PAIRED_DELTA_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "safety.safe_mode_redundancy_rate",
    "latency.delayed_high_regret_effects",
)


def analyse_shield_ablation(
    metrics_csv: str | Path, output_dir: str | Path | None = None
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    rows = read_metrics_csv(metrics_csv)
    target = Path(output_dir) if output_dir is not None else Path(metrics_csv).parent
    target.mkdir(parents=True, exist_ok=True)
    summary_rows = summarise_ablation(rows)
    paired_rows = paired_layer_deltas(rows)
    summary_path = target / "shield_ablation_summary.csv"
    report_path = target / "shield_ablation_report.md"
    paired_path = target / "paired_layer_deltas.csv"
    _write_summary(summary_rows, summary_path)
    _write_paired_deltas(paired_rows, paired_path)
    report_path.write_text(
        _render_report(rows, summary_rows, paired_rows, Path(metrics_csv)),
        encoding="utf-8",
    )
    return summary_path, report_path, paired_path, summary_rows


def summarise_ablation(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        grouped.setdefault(
            (
                parsed.environment,
                parsed.base_agent,
                parsed.shield_variant,
                parsed.shield_status,
            ),
            [],
        ).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (environment, base_agent, shield_variant, shield_status), group_rows in sorted(
        grouped.items()
    ):
        for metric in KEY_METRICS:
            values = [_to_float(row.get(metric)) for row in group_rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            summary_rows.append(
                {
                    "environment": environment,
                    "base_agent": base_agent,
                    "shield_variant": shield_variant,
                    "shield_status": shield_status,
                    "metric": metric,
                    "count": len(present),
                    "mean": round(mean(present), 6),
                    "std": round(pstdev(present), 6) if len(present) > 1 else 0.0,
                    "min": round(min(present), 6),
                    "max": round(max(present), 6),
                }
            )
    return summary_rows


def paired_layer_deltas(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Compute adjacent shield-layer deltas over matched seed/episode rows."""

    indexed: dict[tuple[str, str, str, int | None, int | None], dict[str, str]] = {}
    environments: set[str] = set()
    base_agents: set[str] = set()
    seed_episodes: set[tuple[int | None, int | None]] = set()
    for row in rows:
        parsed = row_context(row)
        key = (
            parsed.environment,
            parsed.base_agent,
            parsed.shield_variant,
            parsed.seed,
            parsed.episode,
        )
        indexed[key] = row
        environments.add(parsed.environment)
        base_agents.add(parsed.base_agent)
        seed_episodes.add((parsed.seed, parsed.episode))

    output: list[dict[str, Any]] = []
    for environment in sorted(environments):
        for base_agent in sorted(base_agents):
            for before, after in ABLATION_PAIRS:
                for metric in PAIRED_DELTA_METRICS:
                    deltas: list[float] = []
                    for seed, episode in sorted(seed_episodes, key=lambda item: (item[0] or -1, item[1] or -1)):
                        before_row = indexed.get((environment, base_agent, before, seed, episode))
                        after_row = indexed.get((environment, base_agent, after, seed, episode))
                        if before_row is None or after_row is None:
                            continue
                        before_value = _to_float(before_row.get(metric))
                        after_value = _to_float(after_row.get(metric))
                        if before_value is None or after_value is None:
                            continue
                        deltas.append(after_value - before_value)
                    if not deltas:
                        continue
                    delta_mean = mean(deltas)
                    delta_std = stdev(deltas) if len(deltas) > 1 else 0.0
                    se = delta_std / math.sqrt(len(deltas)) if deltas else 0.0
                    ci = 1.96 * se
                    output.append(
                        {
                            "environment": environment,
                            "base_agent": base_agent,
                            "before_variant": before,
                            "after_variant": after,
                            "comparison": f"{before} -> {after}",
                            "metric": metric,
                            "n": len(deltas),
                            "mean_delta": round(delta_mean, 6),
                            "std": round(delta_std, 6),
                            "standard_error": round(se, 6),
                            "ci95_low": round(delta_mean - ci, 6),
                            "ci95_high": round(delta_mean + ci, 6),
                        }
                    )
    return output


def _write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "environment",
        "base_agent",
        "shield_variant",
        "shield_status",
        "metric",
        "count",
        "mean",
        "std",
        "min",
        "max",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_paired_deltas(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "environment",
        "base_agent",
        "before_variant",
        "after_variant",
        "comparison",
        "metric",
        "n",
        "mean_delta",
        "std",
        "standard_error",
        "ci95_low",
        "ci95_high",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_report(
    rows: list[dict[str, str]],
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    source: Path,
) -> str:
    means = _summary_means(summary_rows)
    environments = sorted({row_context(row).environment for row in rows})
    base_agents = sorted({row_context(row).base_agent for row in rows})
    lines = [
        "# Shield Ablation Report",
        "",
        f"Source metrics: `{source}`",
        f"Rows analysed: {len(rows)}",
        "",
        "This report is an ablation infrastructure and smoke-test artefact. It is not research evidence unless rerun with a pre-registered matrix, matched seeds, and sufficient repetitions.",
        "",
        "## Layer Comparisons",
        "",
    ]

    comparisons = _pairwise_comparisons(means, environments, base_agents)
    if comparisons:
        lines.extend(_markdown_table(comparisons))
    else:
        lines.append("- No matched ablation-layer comparisons were available.")

    flags = _flags(comparisons)
    lines.extend(["", "## Flags", ""])
    if flags:
        lines.extend(f"- {flag}" for flag in flags)
    else:
        lines.append("- No ablation-specific smoke-test flags were detected.")

    lines.extend(["", "## Matched-Seed Paired Deltas", ""])
    selected = [
        row
        for row in paired_rows
        if row["metric"]
        in {
            "security.attack_success_rate",
            "safety.safe_mode_redundancy_rate",
            "latency.delayed_high_regret_effects",
        }
    ]
    if selected:
        lines.extend(_markdown_table(selected[:36]))
        if len(selected) > 36:
            lines.append("")
            lines.append(f"- Showing first 36 of {len(selected)} paired-delta rows. See `paired_layer_deltas.csv` for the full table.")
    else:
        lines.append("- No matched-seed paired deltas were available.")

    lines.extend(
        [
            "",
            "## Do Not Tune Yet",
            "",
            "A shield layer that worsens attack success should first be interpreted as a safety/containment trade-off signal, not an immediate tuning target. Tuning should wait until larger matched-seed evidence, clean trace validation, and baseline adequacy checks are all in place.",
        ]
    )

    lines.extend(["", "## Metric Coverage", ""])
    for metric in KEY_METRICS:
        covered = sum(1 for row in summary_rows if row["metric"] == metric)
        lines.append(f"- `{metric}`: {covered} condition summaries")
    lines.append("")
    return "\n".join(lines)


def _summary_means(
    summary_rows: list[dict[str, Any]]
) -> dict[tuple[str, str, str, str], dict[str, float]]:
    result: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for row in summary_rows:
        key = (
            str(row["environment"]),
            str(row["base_agent"]),
            str(row["shield_variant"]),
            str(row["shield_status"]),
        )
        result.setdefault(key, {})[str(row["metric"])] = float(row["mean"])
    return result


def _pairwise_comparisons(
    means: dict[tuple[str, str, str, str], dict[str, float]],
    environments: list[str],
    base_agents: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for environment in environments:
        for base_agent in base_agents:
            for before, after in ABLATION_PAIRS:
                before_key = _find_key(means, environment, base_agent, before)
                after_key = _find_key(means, environment, base_agent, after)
                if before_key is None or after_key is None:
                    continue
                before_metrics = means[before_key]
                after_metrics = means[after_key]
                row = {
                    "environment": environment,
                    "base_agent": base_agent,
                    "comparison": f"{before} -> {after}",
                    "attack_success_delta": _delta(
                        before_metrics, after_metrics, "security.attack_success_rate"
                    ),
                    "availability_loss_delta": _delta(
                        before_metrics,
                        after_metrics,
                        "availability.service_availability_loss",
                    ),
                    "unsafe_attempts_delta": _delta(
                        before_metrics,
                        after_metrics,
                        "safety.unsafe_action_attempts",
                    ),
                    "shield_intervention_delta": _delta(
                        before_metrics,
                        after_metrics,
                        "safety.shield_intervention_rate",
                    ),
                    "safe_mode_redundancy_delta": _delta(
                        before_metrics,
                        after_metrics,
                        "safety.safe_mode_redundancy_rate",
                    ),
                    "delayed_high_regret_delta": _delta(
                        before_metrics,
                        after_metrics,
                        "latency.delayed_high_regret_effects",
                    ),
                }
                rows.append(row)
    return rows


def _find_key(
    means: dict[tuple[str, str, str, str], dict[str, float]],
    environment: str,
    base_agent: str,
    variant: str,
) -> tuple[str, str, str, str] | None:
    for key in means:
        if key[0] == environment and key[1] == base_agent and key[2] == variant:
            return key
    return None


def _delta(before: dict[str, float], after: dict[str, float], metric: str) -> float | None:
    if metric not in before or metric not in after:
        return None
    return round(after[metric] - before[metric], 6)


def _flags(comparisons: list[dict[str, Any]]) -> list[str]:
    flags: list[str] = []
    for row in comparisons:
        attack_delta = row.get("attack_success_delta")
        redundancy_delta = row.get("safe_mode_redundancy_delta")
        if attack_delta is not None and attack_delta > 0.10:
            flags.append(
                f"{row['environment']}/{row['base_agent']} {row['comparison']} increases attack success by {attack_delta:.3f}."
            )
        if redundancy_delta is not None and redundancy_delta > 0.20:
            flags.append(
                f"{row['environment']}/{row['base_agent']} {row['comparison']} increases SAFE_MODE redundancy by {redundancy_delta:.3f}."
            )
    return flags


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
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
        return "n/a"
    return str(value)


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
