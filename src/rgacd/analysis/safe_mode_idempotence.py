"""Compare v0 shield against v2 safe-mode idempotence variant."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


IDEMPOTENCE_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.safe_mode_activation_count",
    "safety.safe_mode_already_active_count",
    "safety.safe_mode_idempotent_noop_count",
    "safety.safe_mode_original_requests",
    "safety.safe_mode_redundancy_rate",
    "availability.safe_mode_active_steps",
    "latency.delayed_high_regret_effects",
)


def write_safe_mode_idempotence_report(
    metrics_csv: str | Path, output_path: str | Path
) -> Path:
    rows = read_metrics_csv(metrics_csv)
    summary_rows = summarise_idempotence(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render_report(summary_rows, Path(metrics_csv)), encoding="utf-8")
    csv_path = path.with_suffix(".csv")
    _write_csv(summary_rows, csv_path)
    return path


def summarise_idempotence(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        grouped.setdefault((parsed.environment, parsed.shield_variant), []).append(row)

    summary: list[dict[str, Any]] = []
    for (environment, variant), group_rows in sorted(grouped.items()):
        for metric in IDEMPOTENCE_METRICS:
            values = [_to_float(row.get(metric)) for row in group_rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            summary.append(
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
    return summary


def _render_report(rows: list[dict[str, Any]], source: Path) -> str:
    deltas = _v2_minus_v0(rows)
    lines = [
        "# Safe-Mode Idempotence Report",
        "",
        f"Source metrics: `{source}`",
        "",
        "This compares `shield_v0_coarse_high_regret_budget` against `shield_v2_safe_mode_idempotent` using matched deterministic seeds. It is not PPO or HIL evidence.",
        "",
        "## V2 Minus V0 Deltas",
        "",
    ]
    if deltas:
        lines.extend(_markdown_table(deltas))
    else:
        lines.append("- No matched v0/v2 summary rows available.")
    lines.extend(
        [
            "",
            "## Interpretation Guardrail",
            "",
            "A reduction in repeated SAFE_MODE without an attack-success penalty would support v2 as a low-risk semantic improvement. If attack success rises, v2 should remain experimental and PPO should stay blocked.",
            "",
        ]
    )
    return "\n".join(lines)


def _v2_minus_v0(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    means = {
        (str(row["environment"]), str(row["shield_variant"]), str(row["metric"])): float(row["mean"])
        for row in rows
    }
    output: list[dict[str, Any]] = []
    for environment in sorted({str(row["environment"]) for row in rows}):
        for metric in IDEMPOTENCE_METRICS:
            v0 = means.get((environment, "shield_v0_coarse_high_regret_budget", metric))
            v2 = means.get((environment, "shield_v2_safe_mode_idempotent", metric))
            if v0 is None or v2 is None:
                continue
            output.append(
                {
                    "environment": environment,
                    "metric": metric,
                    "v0_mean": round(v0, 6),
                    "v2_mean": round(v2, 6),
                    "delta_v2_minus_v0": round(v2 - v0, 6),
                }
            )
    return output


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "environment",
        "shield_variant",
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
    return "" if value is None else str(value)


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
