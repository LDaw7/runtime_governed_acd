"""Generate compact, publication-readable CSV and Markdown tables."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


CORE_METRICS = {
    "attack success mean": "security.attack_success_rate",
    "containment time mean": "security.containment_time",
    "containment time std": "security.containment_time",
    "exposure duration mean": "security.exposure_duration",
    "exposure duration std": "security.exposure_duration",
    "availability loss mean": "availability.service_availability_loss",
    "availability loss std": "availability.service_availability_loss",
    "false isolation mean": "safety.false_isolation_rate",
    "unsafe action attempts mean": "safety.unsafe_action_attempts",
    "shield intervention mean": "safety.shield_intervention_rate",
    "safe-mode active steps mean": "availability.safe_mode_active_steps",
    "delayed high-regret effects mean": "latency.delayed_high_regret_effects",
}

TRADEOFF_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.false_isolation_rate",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "availability.safe_mode_active_steps",
    "latency.delayed_high_regret_effects",
)

PREFERRED_SHIELDED_VARIANTS = (
    "full_hitl_disabled",
    "full_witness_quorum",
    "default",
)


def make_paper_tables(
    metrics_csv: str | Path,
    condition_deltas_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    rows = read_metrics_csv(metrics_csv)
    target = Path(output_dir) if output_dir is not None else Path(metrics_csv).parent / "tables"
    target.mkdir(parents=True, exist_ok=True)

    core_rows = core_metrics_table(rows)
    tradeoff_rows = shield_tradeoff_table(rows)

    core_csv = target / "core_metrics_by_condition.csv"
    core_md = target / "core_metrics_by_condition.md"
    tradeoff_csv = target / "shield_tradeoff_table.csv"
    tradeoff_md = target / "shield_tradeoff_table.md"
    _write_csv(core_rows, core_csv)
    _write_csv(tradeoff_rows, tradeoff_csv)
    core_md.write_text(
        _render_markdown("Core Metrics By Condition", core_rows, condition_deltas_csv),
        encoding="utf-8",
    )
    tradeoff_md.write_text(
        _render_markdown("Shield Trade-Off Table", tradeoff_rows, condition_deltas_csv),
        encoding="utf-8",
    )
    return core_csv, core_md, tradeoff_csv, tradeoff_md


def core_metrics_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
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

    table: list[dict[str, Any]] = []
    for (environment, base_agent, shield_variant, shield_status), group_rows in sorted(
        grouped.items()
    ):
        output: dict[str, Any] = {
            "environment": environment,
            "base_agent": base_agent,
            "shield_variant": shield_variant,
            "shield_status": shield_status,
        }
        for label, metric in CORE_METRICS.items():
            values = _metric_values(group_rows, metric)
            if not values:
                output[label] = ""
            elif label.endswith("std"):
                output[label] = round(pstdev(values), 6) if len(values) > 1 else 0.0
            else:
                output[label] = round(mean(values), 6)
        table.append(output)
    return table


def shield_tradeoff_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    core_rows = core_metrics_table(rows)
    indexed: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in core_rows:
        indexed.setdefault((str(row["environment"]), str(row["base_agent"])), []).append(row)

    tradeoffs: list[dict[str, Any]] = []
    for (environment, base_agent), group_rows in sorted(indexed.items()):
        unshielded = _select_unshielded(group_rows)
        shielded = _select_shielded(group_rows)
        if unshielded is None or shielded is None:
            continue
        for metric in TRADEOFF_METRICS:
            label = _metric_label(metric)
            unshielded_value = _row_mean(unshielded, label)
            shielded_value = _row_mean(shielded, label)
            if unshielded_value is None or shielded_value is None:
                continue
            tradeoffs.append(
                {
                    "environment": environment,
                    "base_agent": base_agent,
                    "unshielded_variant": unshielded["shield_variant"],
                    "shielded_variant": shielded["shield_variant"],
                    "metric": metric,
                    "unshielded_mean": round(unshielded_value, 6),
                    "shielded_mean": round(shielded_value, 6),
                    "delta_shielded_minus_unshielded": round(
                        shielded_value - unshielded_value, 6
                    ),
                }
            )
    return tradeoffs


def _select_unshielded(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in rows:
        if row.get("shield_variant") == "no_shield":
            return row
    for row in rows:
        if row.get("shield_status") == "unshielded":
            return row
    return None


def _select_shielded(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for variant in PREFERRED_SHIELDED_VARIANTS:
        for row in rows:
            if row.get("shield_status") == "shielded" and row.get("shield_variant") == variant:
                return row
    for row in rows:
        if row.get("shield_status") == "shielded":
            return row
    return None


def _metric_label(metric: str) -> str:
    mapping = {
        "security.attack_success_rate": "attack success mean",
        "security.containment_time": "containment time mean",
        "security.exposure_duration": "exposure duration mean",
        "availability.service_availability_loss": "availability loss mean",
        "safety.false_isolation_rate": "false isolation mean",
        "safety.unsafe_action_attempts": "unsafe action attempts mean",
        "safety.shield_intervention_rate": "shield intervention mean",
        "availability.safe_mode_active_steps": "safe-mode active steps mean",
        "latency.delayed_high_regret_effects": "delayed high-regret effects mean",
    }
    return mapping[metric]


def _row_mean(row: dict[str, Any], label: str) -> float | None:
    value = row.get(label)
    if value in (None, ""):
        return None
    return float(value)


def _metric_values(rows: list[dict[str, str]], metric: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(metric)
        if value in (None, ""):
            continue
        try:
            values.append(float(value))
        except ValueError:
            continue
    return values


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = ["message"]
        rows = [{"message": "No matched rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown(
    title: str, rows: list[dict[str, Any]], condition_deltas_csv: str | Path | None
) -> str:
    lines = [
        f"# {title}",
        "",
        "This table is a reporting aid for deterministic simulator outputs. It should not be read as trained-RL, HIL, or real-world evidence.",
        "",
    ]
    if condition_deltas_csv is not None:
        lines.append(f"Condition deltas source: `{condition_deltas_csv}`")
        lines.append("")
    if not rows:
        lines.append("No matched rows available.")
        return "\n".join(lines)
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_format_cell(row.get(header)) for header in headers) + " |")
    lines.append("")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return ""
    return str(value)
