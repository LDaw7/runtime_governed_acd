"""Analyse action-class budget shield variants."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.diagnostics import load_runs
from rgacd.analysis.sanity import read_metrics_csv, row_context


VARIANT_ORDER = (
    "shield_v0_coarse_high_regret_budget",
    "shield_v1_action_class_budgets",
    "shield_v5a_pending_safe_mode_awareness",
    "shield_v1_action_class_budgets_v5a_pending_safe_mode",
)

COMPARISONS = (
    ("shield_v0_coarse_high_regret_budget", "shield_v1_action_class_budgets"),
    ("shield_v0_coarse_high_regret_budget", "shield_v5a_pending_safe_mode_awareness"),
    ("shield_v1_action_class_budgets", "shield_v1_action_class_budgets_v5a_pending_safe_mode"),
    (
        "shield_v0_coarse_high_regret_budget",
        "shield_v1_action_class_budgets_v5a_pending_safe_mode",
    ),
)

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
    "safety.safe_mode_already_active_count",
    "safety.safe_mode_redundancy_rate",
    "availability.safe_mode_active_steps",
    "latency.pending_safe_mode_cancelled_count",
    "safety.reason_budget_high_regret_exhausted_count",
    "safety.reason_budget_containment_exhausted_count",
    "safety.reason_budget_recovery_exhausted_count",
    "safety.reason_budget_fallback_exhausted_count",
    "safety.reason_cooldown_high_regret_window_count",
    "safety.reason_cooldown_containment_active_count",
    "safety.reason_cooldown_recovery_active_count",
    "safety.reason_cooldown_fallback_active_count",
)

CLASS_REASON_CODES = {
    "budget:high_regret_exhausted",
    "budget:containment_exhausted",
    "budget:recovery_exhausted",
    "budget:fallback_exhausted",
    "cooldown:high_regret_window",
    "cooldown:containment_active",
    "cooldown:recovery_active",
    "cooldown:fallback_active",
}


def write_action_class_budget_report(
    *,
    metrics_csv: str | Path,
    logs_path: str | Path,
    output_path: str | Path,
) -> Path:
    rows = read_metrics_csv(metrics_csv)
    summary_rows = summarise_variants(rows)
    paired_rows = paired_deltas(rows)
    intervention_rows = class_reason_interventions(logs_path, metrics_csv)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _render_report(summary_rows, paired_rows, intervention_rows, Path(metrics_csv)),
        encoding="utf-8",
    )
    _write_csv(summary_rows, path.with_name("action_class_budget_summary.csv"))
    _write_csv(paired_rows, path.with_name("action_class_budget_paired_deltas.csv"))
    _write_csv(
        intervention_rows, path.with_name("action_class_budget_reason_breakdown.csv")
    )
    return path


def summarise_variants(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.shield_variant in VARIANT_ORDER:
            grouped.setdefault((parsed.environment, parsed.shield_variant), []).append(row)

    output: list[dict[str, Any]] = []
    for (environment, variant), group_rows in sorted(grouped.items()):
        for metric in CORE_METRICS:
            values = [_to_float(row.get(metric)) for row in group_rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            output.append(
                {
                    "environment": environment,
                    "shield_variant": variant,
                    "metric": metric,
                    "count": len(present),
                    "mean": round(mean(present), 6),
                    "std": round(pstdev(present), 6) if len(present) > 1 else 0.0,
                    "min": round(min(present), 6),
                    "max": round(max(present), 6),
                }
            )
    return output


def paired_deltas(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int, int], dict[str, str]] = {}
    environments: set[str] = set()
    for row in rows:
        parsed = row_context(row)
        if parsed.shield_variant not in VARIANT_ORDER:
            continue
        if parsed.seed is None or parsed.episode is None:
            continue
        environments.add(parsed.environment)
        by_key[(parsed.environment, parsed.shield_variant, parsed.seed, parsed.episode)] = row

    output: list[dict[str, Any]] = []
    for environment in sorted(environments):
        seed_episodes = sorted(
            {
                (seed, episode)
                for env, _variant, seed, episode in by_key
                if env == environment
            }
        )
        for before, after in COMPARISONS:
            for metric in CORE_METRICS:
                deltas: list[float] = []
                for seed, episode in seed_episodes:
                    before_row = by_key.get((environment, before, seed, episode))
                    after_row = by_key.get((environment, after, seed, episode))
                    if before_row is None or after_row is None:
                        continue
                    before_value = _to_float(before_row.get(metric))
                    after_value = _to_float(after_row.get(metric))
                    if before_value is None or after_value is None:
                        continue
                    deltas.append(after_value - before_value)
                if not deltas:
                    continue
                std = pstdev(deltas) if len(deltas) > 1 else 0.0
                se = std / (len(deltas) ** 0.5) if deltas else 0.0
                output.append(
                    {
                        "environment": environment,
                        "comparison": f"{before} -> {after}",
                        "metric": metric,
                        "n": len(deltas),
                        "mean_delta": round(mean(deltas), 6),
                        "std": round(std, 6),
                        "standard_error": round(se, 6),
                        "ci95_low": round(mean(deltas) - 1.96 * se, 6),
                        "ci95_high": round(mean(deltas) + 1.96 * se, 6),
                    }
                )
    return output


def class_reason_interventions(
    logs_path: str | Path, metrics_csv: str | Path
) -> list[dict[str, Any]]:
    runs = load_runs(logs_path, metrics_csv)
    grouped: dict[tuple[str, str, str, str, str], int] = {}
    for run in runs:
        for event in run.events:
            if event["event_type"] != "shield_evaluated":
                continue
            decision = event["payload"].get("decision", {})
            original = str(decision.get("original_action", "unknown"))
            final = str(decision.get("final_action", "unknown"))
            for reason in decision.get("reason_codes", []):
                reason_text = str(reason)
                if reason_text not in CLASS_REASON_CODES:
                    continue
                key = (run.environment, run.shield_variant, original, final, reason_text)
                grouped[key] = grouped.get(key, 0) + 1
    return [
        {
            "environment": environment,
            "shield_variant": variant,
            "original_action": original,
            "final_action": final,
            "reason_code": reason,
            "count": count,
        }
        for (environment, variant, original, final, reason), count in sorted(
            grouped.items()
        )
    ]


def _render_report(
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    intervention_rows: list[dict[str, Any]],
    source: Path,
) -> str:
    lines = [
        "# Action-Class Budget Report",
        "",
        f"Source metrics: `{source}`",
        "",
        "This compares v0 coarse high-regret budgets, v1 action-class budgets, v5a pending SAFE_MODE awareness, and v1+v5a. It is deterministic non-RL evidence only.",
        "",
        "## Key Paired Deltas",
        "",
    ]
    selected = [
        row
        for row in paired_rows
        if row["metric"]
        in {
            "security.attack_success_rate",
            "latency.delayed_high_regret_effects",
            "safety.reason_budget_high_regret_exhausted_count",
            "safety.reason_budget_containment_exhausted_count",
            "safety.reason_budget_recovery_exhausted_count",
            "safety.safe_mode_already_active_count",
            "safety.safe_mode_redundancy_rate",
        }
    ]
    lines.extend(_markdown_table(selected) if selected else ["- No paired deltas."])
    lines.extend(["", "## Class-Specific Intervention Reasons", ""])
    lines.extend(
        _markdown_table(intervention_rows[:80])
        if intervention_rows
        else ["- No class-specific intervention rows."]
    )
    lines.extend(["", "## Answer Summary", ""])
    lines.extend(_answer_summary(summary_rows, intervention_rows))
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "A useful v1 result reduces the v0 attack-success penalty without simply reintroducing uncontrolled delayed high-regret effects. A useful v1+v5a result combines containment improvement with lower duplicate SAFE_MODE execution. PPO remains blocked until these trade-offs are interpreted.",
            "",
        ]
    )
    return "\n".join(lines)


def _answer_summary(
    summary_rows: list[dict[str, Any]], intervention_rows: list[dict[str, Any]]
) -> list[str]:
    means = {
        (row["environment"], row["shield_variant"], row["metric"]): float(row["mean"])
        for row in summary_rows
    }
    lines: list[str] = []
    for environment in sorted({str(row["environment"]) for row in summary_rows}):
        v0 = (environment, "shield_v0_coarse_high_regret_budget")
        v1 = (environment, "shield_v1_action_class_budgets")
        v5a = (environment, "shield_v5a_pending_safe_mode_awareness")
        combo = (environment, "shield_v1_action_class_budgets_v5a_pending_safe_mode")
        lines.append(
            f"- {environment}: v0->v1 attack-success delta "
            f"{_fmt_delta(_delta(means, v0, v1, 'security.attack_success_rate'))}; "
            f"delayed high-regret delta "
            f"{_fmt_delta(_delta(means, v0, v1, 'latency.delayed_high_regret_effects'))}."
        )
        lines.append(
            f"- {environment}: v1->v1+v5a safe-mode redundancy delta "
            f"{_fmt_delta(_delta(means, v1, combo, 'safety.safe_mode_redundancy_rate'))}; "
            f"attack-success delta "
            f"{_fmt_delta(_delta(means, v1, combo, 'security.attack_success_rate'))}."
        )
        generic_block = _reason_count(
            intervention_rows,
            environment=environment,
            variant="shield_v0_coarse_high_regret_budget",
            original="BLOCK_SOURCE_TEMP",
            final="RATE_LIMIT_SOURCE",
            reason="budget:high_regret_exhausted",
        )
        v1_containment = _reason_count(
            intervention_rows,
            environment=environment,
            variant="shield_v1_action_class_budgets",
            original="BLOCK_SOURCE_TEMP",
            final="RATE_LIMIT_SOURCE",
            reason="budget:containment_exhausted",
        )
        generic_restart = _reason_count(
            intervention_rows,
            environment=environment,
            variant="shield_v0_coarse_high_regret_budget",
            original="RESTART_SERVICE",
            final="INCREASE_MONITORING",
            reason="budget:high_regret_exhausted",
        )
        v1_recovery = _reason_count(
            intervention_rows,
            environment=environment,
            variant="shield_v1_action_class_budgets",
            original="RESTART_SERVICE",
            final="INCREASE_MONITORING",
            reason="budget:recovery_exhausted",
        )
        lines.append(
            f"- {environment}: BLOCK_SOURCE_TEMP->RATE_LIMIT_SOURCE budget downgrades "
            f"generic/v1-class = {generic_block}/{v1_containment}; "
            f"RESTART_SERVICE->INCREASE_MONITORING budget downgrades "
            f"generic/v1-class = {generic_restart}/{v1_recovery}."
        )
    if not lines:
        lines.append("- No summary rows were available.")
    lines.append("- PPO remains blocked; this report evaluates shield mechanics, not trained policies.")
    return lines


def _reason_count(
    rows: list[dict[str, Any]],
    *,
    environment: str,
    variant: str,
    original: str,
    final: str,
    reason: str,
) -> int:
    return sum(
        int(row["count"])
        for row in rows
        if row["environment"] == environment
        and row["shield_variant"] == variant
        and row["original_action"] == original
        and row["final_action"] == final
        and row["reason_code"] == reason
    )


def _delta(
    means: dict[tuple[str, str, str], float],
    before_prefix: tuple[str, str],
    after_prefix: tuple[str, str],
    metric: str,
) -> float | None:
    before = means.get((*before_prefix, metric))
    after = means.get((*after_prefix, metric))
    if before is None or after is None:
        return None
    return after - before


def _fmt_delta(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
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
    return "" if value is None else str(value).replace("|", "\\|")


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
