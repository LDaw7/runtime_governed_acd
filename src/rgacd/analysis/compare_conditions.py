"""Cross-condition comparisons for clean and degraded simulation tiers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rgacd.analysis.sanity import ENVIRONMENT_NAMES, read_metrics_csv, row_context


DELTA_METRICS = (
    "security.containment_time",
    "availability.service_availability_loss",
    "safety.shield_intervention_rate",
    "security.attack_success_rate",
)

DEGRADED_TIERS = ("degraded_tier1", "degraded_tier2", "degraded_tier3")


@dataclass(frozen=True, slots=True)
class ConditionDelta:
    base_agent: str
    shield_variant: str
    shield_status: str
    seed: int | None
    episode: int | None
    comparison: str
    metric: str
    clean_value: float
    degraded_value: float
    delta: float

    def to_row(self) -> dict[str, str | int | float | None]:
        return {
            "base_agent": self.base_agent,
            "shield_variant": self.shield_variant,
            "shield_status": self.shield_status,
            "seed": self.seed,
            "episode": self.episode,
            "comparison": self.comparison,
            "metric": self.metric,
            "clean_value": self.clean_value,
            "degraded_value": self.degraded_value,
            "delta": self.delta,
            "hil_prediction_error": None,
            "hil_prediction_status": "unavailable_until_hil_reference_exists",
        }


def compare_conditions(rows: list[dict[str, str]]) -> list[ConditionDelta]:
    indexed: dict[tuple[str, str, str, int | None, int | None, str], dict[str, str]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.environment not in ENVIRONMENT_NAMES:
            continue
        key = (
            parsed.base_agent,
            parsed.shield_variant,
            parsed.shield_status,
            parsed.seed,
            parsed.episode,
            parsed.environment,
        )
        indexed[key] = row

    deltas: list[ConditionDelta] = []
    clean_keys = [key for key in indexed if key[5] == "clean_simulation"]
    for base_agent, shield_variant, shield_status, seed, episode, _environment in clean_keys:
        clean_row = indexed[
            (base_agent, shield_variant, shield_status, seed, episode, "clean_simulation")
        ]
        for tier in DEGRADED_TIERS:
            degraded_row = indexed.get(
                (base_agent, shield_variant, shield_status, seed, episode, tier)
            )
            if degraded_row is None:
                continue
            for metric in DELTA_METRICS:
                clean_value = _to_float(clean_row.get(metric))
                degraded_value = _to_float(degraded_row.get(metric))
                if clean_value is None or degraded_value is None:
                    continue
                deltas.append(
                    ConditionDelta(
                        base_agent=base_agent,
                        shield_variant=shield_variant,
                        shield_status=shield_status,
                        seed=seed,
                        episode=episode,
                        comparison=f"clean_to_{tier}",
                        metric=metric,
                        clean_value=clean_value,
                        degraded_value=degraded_value,
                        delta=degraded_value - clean_value,
                    )
                )
    return deltas


def write_condition_deltas(metrics_csv: str | Path, output_csv: str | Path) -> list[ConditionDelta]:
    rows = read_metrics_csv(metrics_csv)
    deltas = compare_conditions(rows)
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "base_agent",
        "shield_variant",
        "shield_status",
        "seed",
        "episode",
        "comparison",
        "metric",
        "clean_value",
        "degraded_value",
        "delta",
        "hil_prediction_error",
        "hil_prediction_status",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for delta in deltas:
            writer.writerow(delta.to_row())
    return deltas


def degraded_ordering_warnings(rows: list[dict[str, str]]) -> list[str]:
    """Return rough monotonicity warnings for degraded tiers."""

    deltas = compare_conditions(rows)
    grouped: dict[tuple[str, str, str, int | None, int | None, str], dict[str, float]] = {}
    for delta in deltas:
        tier = delta.comparison.removeprefix("clean_to_")
        key = (
            delta.base_agent,
            delta.shield_variant,
            delta.shield_status,
            delta.seed,
            delta.episode,
            delta.metric,
        )
        grouped.setdefault(key, {})[tier] = delta.delta
    warnings: list[str] = []
    for key, tier_map in grouped.items():
        if not all(tier in tier_map for tier in DEGRADED_TIERS):
            continue
        values = [tier_map[tier] for tier in DEGRADED_TIERS]
        if values[2] < values[0] and key[5] in {
            "security.attack_success_rate",
            "availability.service_availability_loss",
        }:
            warnings.append(f"{key} improves at tier3 relative to tier1; inspect trace causality.")
    return warnings


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
