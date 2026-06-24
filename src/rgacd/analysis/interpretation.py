"""Interpret deterministic non-RL experiment outputs conservatively."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context
from rgacd.analysis.shield_ablation import paired_layer_deltas


def write_deterministic_report(metrics_csv: str | Path, output_path: str | Path) -> Path:
    rows = read_metrics_csv(metrics_csv)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render_deterministic_report(rows, Path(metrics_csv)), encoding="utf-8")
    return path


def write_ablation_persistence_report(
    smoke_metrics_csv: str | Path,
    expanded_metrics_csv: str | Path,
    output_path: str | Path,
) -> Path:
    smoke_rows = read_metrics_csv(smoke_metrics_csv)
    expanded_rows = read_metrics_csv(expanded_metrics_csv)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _render_persistence_report(
            smoke_rows,
            expanded_rows,
            Path(smoke_metrics_csv),
            Path(expanded_metrics_csv),
        ),
        encoding="utf-8",
    )
    return path


def _render_deterministic_report(rows: list[dict[str, str]], source: Path) -> str:
    means = _condition_means(rows)
    seed_counts = _seed_counts(rows)
    lines = [
        "# Deterministic Baseline Matrix Report",
        "",
        f"Source metrics: `{source}`",
        f"Rows analysed: {len(rows)}",
        "",
        "This is deterministic non-RL evidence from synthetic desktop simulation. It is not PPO evidence, HIL evidence, or production validity.",
        "",
        "## Baseline Adequacy",
        "",
    ]
    lines.extend(f"- {item}" for item in _baseline_adequacy_findings(means))
    lines.extend(
        [
            "",
            "## Seed Coverage",
            "",
        ]
    )
    for key, count in sorted(seed_counts.items()):
        lines.append(f"- {key}: {count} seed(s)")
    lines.extend(
        [
            "",
            "## Do Not Tune Yet",
            "",
            "If a shielded condition worsens attack success, interpret it first as a safety/containment trade-off signal. Do not tune shield thresholds until larger seed evidence, matched-seed deltas, clean trace validation, and baseline adequacy are all inspected together.",
            "",
            "## PPO Status",
            "",
            "PPO remains blocked until the deterministic and ablation evidence is stable enough that replacing the risky stub adds information rather than noise.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_persistence_report(
    smoke_rows: list[dict[str, str]],
    expanded_rows: list[dict[str, str]],
    smoke_source: Path,
    expanded_source: Path,
) -> str:
    smoke_deltas = _delta_lookup(paired_layer_deltas(smoke_rows))
    expanded_deltas = _delta_lookup(paired_layer_deltas(expanded_rows))
    questions = [
        (
            "Does legality_only still increase attack success in degraded_tier3?",
            "degraded_tier3",
            "no_shield -> legality_only",
            "security.attack_success_rate",
        ),
        (
            "Does legality_cooldown_budget still increase attack success in degraded_tier2?",
            "degraded_tier2",
            "legality_only -> legality_cooldown_budget",
            "security.attack_success_rate",
        ),
        (
            "Does legality_cooldown_budget still increase attack success in degraded_tier3?",
            "degraded_tier3",
            "legality_only -> legality_cooldown_budget",
            "security.attack_success_rate",
        ),
        (
            "Does cooldown/budget still reduce delayed high-regret effects in degraded_tier2?",
            "degraded_tier2",
            "legality_only -> legality_cooldown_budget",
            "latency.delayed_high_regret_effects",
        ),
        (
            "Does cooldown/budget still reduce delayed high-regret effects in degraded_tier3?",
            "degraded_tier3",
            "legality_only -> legality_cooldown_budget",
            "latency.delayed_high_regret_effects",
        ),
        (
            "Does full_witness_quorum still increase SAFE_MODE redundancy in degraded_tier2?",
            "degraded_tier2",
            "legality_cooldown_budget_anti_oscillation_risk_gate -> full_witness_quorum",
            "safety.safe_mode_redundancy_rate",
        ),
        (
            "Does full_witness_quorum still increase SAFE_MODE redundancy in degraded_tier3?",
            "degraded_tier3",
            "legality_cooldown_budget_anti_oscillation_risk_gate -> full_witness_quorum",
            "safety.safe_mode_redundancy_rate",
        ),
    ]
    lines = [
        "# Ablation Persistence Report",
        "",
        f"Smoke source: `{smoke_source}`",
        f"Expanded source: `{expanded_source}`",
        f"Smoke rows: {len(smoke_rows)}",
        f"Expanded rows: {len(expanded_rows)}",
        "",
        "This report checks whether smoke-test trade-offs persist in a larger deterministic non-RL ablation. It is not trained-RL or HIL evidence.",
        "",
        "## Persistence Questions",
        "",
        "| Question | Smoke mean delta | 20-seed mean delta | Persistence read |",
        "| --- | --- | --- | --- |",
    ]
    for question, environment, comparison, metric in questions:
        smoke = smoke_deltas.get((environment, comparison, metric))
        expanded = expanded_deltas.get((environment, comparison, metric))
        lines.append(
            "| "
            + " | ".join(
                [
                    question,
                    _format_optional(smoke),
                    _format_optional(expanded),
                    _persistence_read(smoke, expanded),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Layer Interpretation", ""])
    lines.extend(f"- {item}" for item in _layer_interpretation(expanded_deltas))
    lines.extend(
        [
            "",
            "## Do Not Tune Yet",
            "",
            "These results should guide inspection, not threshold tuning. A shield layer that reduces delayed high-regret effects while increasing attack success is exposing a trade-off between safety governance and containment timing.",
            "",
            "## PPO Status",
            "",
            "PPO remains blocked until these deterministic trade-offs are understood. The next algorithmic step should replace the risky stub only after the shield-ablation story is stable.",
            "",
        ]
    )
    return "\n".join(lines)


def _condition_means(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, float]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        grouped.setdefault((parsed.environment, parsed.base_agent, parsed.shield_status), []).append(row)
    means: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, group_rows in grouped.items():
        metric_means: dict[str, float] = {}
        for metric in (
            "security.attack_success_rate",
            "security.containment_time",
            "security.exposure_duration",
            "availability.service_availability_loss",
            "safety.unsafe_action_attempts",
            "safety.shield_intervention_rate",
            "availability.safe_mode_active_steps",
            "latency.delayed_high_regret_effects",
        ):
            values = [_to_float(row.get(metric)) for row in group_rows]
            present = [value for value in values if value is not None]
            if present:
                metric_means[metric] = mean(present)
        means[key] = metric_means
    return means


def _baseline_adequacy_findings(
    means: dict[tuple[str, str, str], dict[str, float]]
) -> list[str]:
    findings: list[str] = []
    environments = sorted({key[0] for key in means})
    for environment in environments:
        no_defence = means.get((environment, "no_defence", "unshielded"), {})
        static = means.get((environment, "static_rules", "unshielded"), {})
        heuristic = means.get((environment, "heuristic_defender", "unshielded"), {})
        risky = means.get((environment, "risky_autonomous_stub", "unshielded"), {})
        shielded = means.get((environment, "risky_autonomous_stub", "shielded"), {})
        no_attack = no_defence.get("security.attack_success_rate")
        static_attack = static.get("security.attack_success_rate")
        heuristic_attack = heuristic.get("security.attack_success_rate")
        if no_attack is not None and static_attack is not None and heuristic_attack is not None:
            if no_attack > max(static_attack, heuristic_attack):
                findings.append(
                    f"{environment}: no_defence is worse than static/heuristic on attack success."
                )
            else:
                findings.append(
                    f"{environment}: no_defence is not clearly worse on attack success; inspect scenario pressure."
                )
        if static_attack == 0.0 and heuristic_attack == 0.0:
            findings.append(
                f"{environment}: static and heuristic baselines contain attacks in this matrix, so they are not trivially broken."
            )
        risky_unsafe = risky.get("safety.unsafe_action_attempts", 0.0)
        heuristic_unsafe = heuristic.get("safety.unsafe_action_attempts", 0.0)
        if risky_unsafe > heuristic_unsafe:
            findings.append(
                f"{environment}: risky stub attempts more weak-evidence high-regret actions than heuristic baseline."
            )
        shielded_attack = shielded.get("security.attack_success_rate")
        risky_attack = risky.get("security.attack_success_rate")
        if shielded_attack is not None and risky_attack is not None:
            findings.append(
                f"{environment}: shielded risky attack success mean {shielded_attack:.3f} versus unshielded risky {risky_attack:.3f}; this is a trade-off check, not proof of benefit."
            )
    if _degradation_changes(means):
        findings.append("Degraded tiers produce measurable changes across at least one core metric.")
    else:
        findings.append("Degraded tiers do not produce enough metric movement; fix scaffold before PPO.")
    return findings


def _degradation_changes(means: dict[tuple[str, str, str], dict[str, float]]) -> bool:
    by_policy: dict[tuple[str, str], list[float]] = {}
    for (environment, base_agent, shield_status), metric_map in means.items():
        if environment == "clean_simulation":
            continue
        value = metric_map.get("security.exposure_duration")
        if value is not None:
            by_policy.setdefault((base_agent, shield_status), []).append(value)
    return any(max(values) - min(values) > 1.0 for values in by_policy.values() if len(values) > 1)


def _seed_counts(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], int]:
    grouped: dict[tuple[str, str, str], set[int | None]] = {}
    for row in rows:
        parsed = row_context(row)
        grouped.setdefault((parsed.environment, parsed.base_agent, parsed.shield_status), set()).add(parsed.seed)
    return {key: len({seed for seed in seeds if seed is not None}) for key, seeds in grouped.items()}


def _delta_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    lookup: dict[tuple[str, str, str], float] = {}
    for row in rows:
        if row.get("base_agent") != "risky_autonomous_stub":
            continue
        lookup[
            (
                str(row["environment"]),
                str(row["comparison"]),
                str(row["metric"]),
            )
        ] = float(row["mean_delta"])
    return lookup


def _layer_interpretation(deltas: dict[tuple[str, str, str], float]) -> list[str]:
    items: list[str] = []
    anti = _mean_for_comparison(
        deltas,
        "legality_cooldown_budget -> legality_cooldown_budget_anti_oscillation",
        "security.attack_success_rate",
    )
    risk = _mean_for_comparison(
        deltas,
        "legality_cooldown_budget_anti_oscillation -> legality_cooldown_budget_anti_oscillation_risk_gate",
        "security.attack_success_rate",
    )
    witness_safe = _mean_for_comparison(
        deltas,
        "legality_cooldown_budget_anti_oscillation_risk_gate -> full_witness_quorum",
        "safety.safe_mode_redundancy_rate",
    )
    cooldown_delayed = _mean_for_comparison(
        deltas,
        "legality_only -> legality_cooldown_budget",
        "latency.delayed_high_regret_effects",
    )
    if cooldown_delayed is not None:
        items.append(
            f"Cooldown/budget changes delayed high-regret effects by mean delta {cooldown_delayed:.3f} across reported tiers."
        )
    if witness_safe is not None:
        items.append(
            f"Witness quorum changes SAFE_MODE redundancy by mean delta {witness_safe:.3f}; positive values suggest fallback pressure."
        )
    if anti is not None:
        items.append(
            f"Anti-oscillation changes attack success by mean delta {anti:.3f}; near-zero means limited measurable contribution in this matrix."
        )
    if risk is not None:
        items.append(
            f"Risk gate changes attack success by mean delta {risk:.3f}; inspect alongside unsafe-action and availability deltas."
        )
    items.append(
        "Most useful and harmful layers should be judged by paired deltas plus trace context, not one aggregate metric."
    )
    return items


def _mean_for_comparison(
    deltas: dict[tuple[str, str, str], float], comparison: str, metric: str
) -> float | None:
    values = [
        value
        for (environment, found_comparison, found_metric), value in deltas.items()
        if environment != "clean_simulation"
        and found_comparison == comparison
        and found_metric == metric
    ]
    return mean(values) if values else None


def _persistence_read(smoke: float | None, expanded: float | None) -> str:
    if smoke is None or expanded is None:
        return "not available"
    if smoke == 0.0 and expanded == 0.0:
        return "no effect in either run"
    if smoke * expanded > 0:
        return "same direction"
    if abs(expanded) < 0.10:
        return "not persistent; expanded delta near zero"
    return "direction changed"


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
