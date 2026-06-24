"""Compare pending-safe-mode lifecycle variants against shield v0/v2."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


VARIANT_ORDER = (
    "shield_v0_coarse_high_regret_budget",
    "shield_v2_safe_mode_idempotent",
    "shield_v5a_pending_safe_mode_awareness",
)

COMPARISONS = (
    ("shield_v0_coarse_high_regret_budget", "shield_v2_safe_mode_idempotent"),
    ("shield_v2_safe_mode_idempotent", "shield_v5a_pending_safe_mode_awareness"),
    ("shield_v0_coarse_high_regret_budget", "shield_v5a_pending_safe_mode_awareness"),
)

PENDING_SAFE_MODE_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.safe_mode_activation_count",
    "safety.safe_mode_already_active_count",
    "safety.safe_mode_redundancy_rate",
    "availability.safe_mode_active_steps",
    "latency.pending_safe_mode_coalesced_count",
    "latency.pending_safe_mode_cancelled_count",
    "safety.safe_mode_duplicate_prevented_count",
    "latency.delayed_high_regret_effects",
)


def write_pending_safe_mode_awareness_report(
    metrics_csv: str | Path, output_path: str | Path
) -> Path:
    rows = read_metrics_csv(metrics_csv)
    summary_rows = summarise_variants(rows)
    paired_rows = paired_layer_deltas(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _render_report(summary_rows, paired_rows, Path(metrics_csv)), encoding="utf-8"
    )
    _write_csv(summary_rows, path.with_name("pending_safe_mode_awareness_summary.csv"))
    _write_csv(paired_rows, path.with_name("pending_safe_mode_awareness_paired_deltas.csv"))
    return path


def summarise_variants(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.shield_variant in VARIANT_ORDER:
            grouped.setdefault((parsed.environment, parsed.shield_variant), []).append(row)

    output: list[dict[str, Any]] = []
    for (environment, variant), group_rows in sorted(grouped.items()):
        for metric in PENDING_SAFE_MODE_METRICS:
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


def paired_layer_deltas(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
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
            for metric in PENDING_SAFE_MODE_METRICS:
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


def _render_report(
    summary_rows: list[dict[str, Any]], paired_rows: list[dict[str, Any]], source: Path
) -> str:
    lines = [
        "# Pending Safe-Mode Awareness Report",
        "",
        f"Source metrics: `{source}`",
        "",
        "This compares v0, v2, and `shield_v5a_pending_safe_mode_awareness` using matched deterministic seeds. It is not PPO, HIL, or deployment evidence.",
        "",
        "## Condition Means",
        "",
    ]
    lines.extend(_markdown_table(summary_rows) if summary_rows else ["- No summary rows."])
    selected_deltas = [
        row
        for row in paired_rows
        if row["metric"]
        in {
            "security.attack_success_rate",
            "safety.safe_mode_already_active_count",
            "safety.safe_mode_redundancy_rate",
            "latency.pending_safe_mode_cancelled_count",
            "safety.safe_mode_duplicate_prevented_count",
            "latency.delayed_high_regret_effects",
        }
    ]
    lines.extend(["", "## Paired Deltas", ""])
    lines.extend(_markdown_table(selected_deltas) if selected_deltas else ["- No paired deltas."])
    lines.extend(["", "## Interpretation Questions", ""])
    lines.extend(_interpretation(summary_rows))
    lines.extend(["", "## Answer Summary", ""])
    lines.extend(_answer_summary(summary_rows))
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "A useful v5a result reduces executed safe-mode redundancy without increasing attack success. If attack success worsens, pending SAFE_MODE effects may be contributing to containment/fallback and should be studied rather than tuned away.",
            "",
        ]
    )
    return "\n".join(lines)


def _interpretation(summary_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    means = {
        (row["environment"], row["shield_variant"], row["metric"]): float(row["mean"])
        for row in summary_rows
    }
    for environment in sorted({str(row["environment"]) for row in summary_rows}):
        v2_attack = means.get(
            (environment, "shield_v2_safe_mode_idempotent", "security.attack_success_rate")
        )
        v5a_attack = means.get(
            (
                environment,
                "shield_v5a_pending_safe_mode_awareness",
                "security.attack_success_rate",
            )
        )
        v2_redundancy = means.get(
            (
                environment,
                "shield_v2_safe_mode_idempotent",
                "safety.safe_mode_redundancy_rate",
            )
        )
        v5a_redundancy = means.get(
            (
                environment,
                "shield_v5a_pending_safe_mode_awareness",
                "safety.safe_mode_redundancy_rate",
            )
        )
        v5a_prevented = means.get(
            (
                environment,
                "shield_v5a_pending_safe_mode_awareness",
                "safety.safe_mode_duplicate_prevented_count",
            ),
            0.0,
        )
        if v2_attack is None or v5a_attack is None:
            continue
        attack_delta = v5a_attack - v2_attack
        redundancy_delta = (
            v5a_redundancy - v2_redundancy
            if v2_redundancy is not None and v5a_redundancy is not None
            else None
        )
        redundancy_text = (
            f"{redundancy_delta:.3f}" if redundancy_delta is not None else "unavailable"
        )
        lines.append(
            f"- {environment}: v5a attack-success delta vs v2 is {attack_delta:.3f}; "
            f"safe-mode redundancy delta is {redundancy_text}; "
            f"duplicate-prevented mean is {v5a_prevented:.3f}."
        )
    if not lines:
        lines.append("- No matched v2/v5a interpretation rows were available.")
    return lines


def _answer_summary(summary_rows: list[dict[str, Any]]) -> list[str]:
    means = {
        (row["environment"], row["shield_variant"], row["metric"]): float(row["mean"])
        for row in summary_rows
    }
    lines: list[str] = []
    for environment in sorted({str(row["environment"]) for row in summary_rows}):
        prefix = (environment, "shield_v5a_pending_safe_mode_awareness")
        v2_prefix = (environment, "shield_v2_safe_mode_idempotent")
        already_delta = _delta(
            means,
            v2_prefix,
            prefix,
            "safety.safe_mode_already_active_count",
        )
        attack_delta = _delta(means, v2_prefix, prefix, "security.attack_success_rate")
        delayed_delta = _delta(
            means, v2_prefix, prefix, "latency.delayed_high_regret_effects"
        )
        coalesced = means.get((*prefix, "latency.pending_safe_mode_coalesced_count"), 0.0)
        cancelled = means.get((*prefix, "latency.pending_safe_mode_cancelled_count"), 0.0)
        lines.append(
            f"- {environment}: v5a changed already-active SAFE_MODE by "
            f"{_fmt_delta(already_delta)}, attack success by {_fmt_delta(attack_delta)}, "
            f"and delayed high-regret effects by {_fmt_delta(delayed_delta)}."
        )
        lines.append(
            f"- {environment}: duplicate prevention came from cancellation "
            f"(mean {cancelled:.3f}) rather than proposal coalescing "
            f"(mean {coalesced:.3f})."
        )
    if not lines:
        lines.append("- No v5a summary rows were available.")
    lines.append(
        "- Current interpretation: v5a is worth considering with later action-class budgets only as an opt-in lifecycle semantic, not as a threshold tune or PPO trigger."
    )
    return lines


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
    return "" if value is None else str(value)


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
