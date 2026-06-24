"""Consolidated deterministic shield-selection reporting."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


ConditionKey = tuple[str, str]

RISKY = "risky_autonomous_stub"
HEURISTIC = "heuristic_defender"
NO_SHIELD = "no_shield"
V0 = "shield_v0_coarse_high_regret_budget"
V1 = "shield_v1_action_class_budgets"
V5A = "shield_v5a_pending_safe_mode_awareness"
V1_V5A = "shield_v1_action_class_budgets_v5a_pending_safe_mode"

FRONTIER_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
    "safety.safe_mode_already_active_count",
    "safety.reason_budget_high_regret_exhausted_count",
    "safety.reason_budget_containment_exhausted_count",
    "safety.reason_budget_recovery_exhausted_count",
    "safety.reason_budget_fallback_exhausted_count",
    "safety.reason_cooldown_high_regret_window_count",
    "safety.reason_cooldown_containment_active_count",
    "safety.reason_cooldown_recovery_active_count",
    "safety.reason_cooldown_fallback_active_count",
)

PAIRED_METRICS = (
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
    "safety.safe_mode_already_active_count",
)

PAIRED_COMPARISONS: tuple[tuple[str, ConditionKey, ConditionKey], ...] = (
    ("unshielded risky -> v0", (RISKY, NO_SHIELD), (RISKY, V0)),
    ("v0 -> v1", (RISKY, V0), (RISKY, V1)),
    ("v0 -> v5a", (RISKY, V0), (RISKY, V5A)),
    ("v1 -> v1+v5a", (RISKY, V1), (RISKY, V1_V5A)),
    ("v0 -> v1+v5a", (RISKY, V0), (RISKY, V1_V5A)),
    ("heuristic -> v1+v5a", (HEURISTIC, NO_SHIELD), (RISKY, V1_V5A)),
)


def write_shield_selection_report(
    metrics_csv: str | Path, output_path: str | Path
) -> Path:
    rows = read_metrics_csv(metrics_csv)
    summary_rows = summarise_frontier(rows)
    paired_rows = paired_shield_deltas(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _render_report(rows, summary_rows, paired_rows, Path(metrics_csv)),
        encoding="utf-8",
    )
    _write_csv(paired_rows, path.with_name("paired_shield_deltas.csv"))
    path.with_name("paired_shield_deltas.md").write_text(
        _render_markdown_table(
            "Paired Shield Deltas",
            paired_rows,
            "Matched-seed deltas. Positive means the after condition is larger.",
        ),
        encoding="utf-8",
    )
    _write_csv(summary_rows, path.with_name("shield_selection_frontier.csv"))
    return path


def summarise_frontier(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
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

    output: list[dict[str, Any]] = []
    for (environment, base_agent, shield_variant, shield_status), group_rows in sorted(
        grouped.items()
    ):
        item: dict[str, Any] = {
            "environment": environment,
            "base_agent": base_agent,
            "shield_variant": shield_variant,
            "shield_status": shield_status,
            "runs": len(group_rows),
        }
        for metric in FRONTIER_METRICS:
            values = _metric_values(group_rows, metric)
            item[f"{metric}.mean"] = round(mean(values), 6) if values else ""
            item[f"{metric}.std"] = (
                round(pstdev(values), 6) if len(values) > 1 else (0.0 if values else "")
            )
        output.append(item)
    return output


def paired_shield_deltas(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, str, int, int], dict[str, str]] = {}
    environments: set[str] = set()
    for row in rows:
        parsed = row_context(row)
        if parsed.seed is None or parsed.episode is None:
            continue
        environments.add(parsed.environment)
        by_key[
            (
                parsed.environment,
                parsed.base_agent,
                parsed.shield_variant,
                parsed.seed,
                parsed.episode,
            )
        ] = row

    output: list[dict[str, Any]] = []
    for environment in sorted(environments):
        seed_episodes = sorted(
            {
                (seed, episode)
                for env, _agent, _variant, seed, episode in by_key
                if env == environment
            }
        )
        for comparison, before_key, after_key in PAIRED_COMPARISONS:
            for metric in PAIRED_METRICS:
                deltas: list[float] = []
                for seed, episode in seed_episodes:
                    before_row = by_key.get((environment, *before_key, seed, episode))
                    after_row = by_key.get((environment, *after_key, seed, episode))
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
                std = pstdev(deltas) if len(deltas) > 1 else 0.0
                se = std / (len(deltas) ** 0.5) if deltas else 0.0
                output.append(
                    {
                        "environment": environment,
                        "comparison": comparison,
                        "before_base_agent": before_key[0],
                        "before_shield_variant": before_key[1],
                        "after_base_agent": after_key[0],
                        "after_shield_variant": after_key[1],
                        "metric": metric,
                        "n": len(deltas),
                        "mean_delta": round(delta_mean, 6),
                        "std": round(std, 6),
                        "standard_error": round(se, 6),
                        "ci95_low": round(delta_mean - 1.96 * se, 6),
                        "ci95_high": round(delta_mean + 1.96 * se, 6),
                    }
                )
    return output


def _render_report(
    rows: list[dict[str, str]],
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    source: Path,
) -> str:
    recommendation, readiness = _recommendation_and_readiness(summary_rows, paired_rows)
    lines = [
        "# Shield Selection Report",
        "",
        f"Source metrics: `{source}`",
        f"Rows analysed: {len(rows)}",
        "",
        "This is synthetic deterministic non-RL evidence. It is not trained-RL evidence, HIL evidence, or deployment validity.",
        "",
        "## A. Baseline Adequacy",
        "",
    ]
    lines.extend(f"- {item}" for item in _baseline_adequacy(summary_rows))
    lines.extend(["", "## B. V0 Versus Redesigned Shields", ""])
    selected_deltas = [
        row
        for row in paired_rows
        if row["comparison"]
        in {"v0 -> v1", "v0 -> v5a", "v1 -> v1+v5a", "v0 -> v1+v5a"}
        and row["metric"]
        in {
            "security.attack_success_rate",
            "latency.delayed_high_regret_effects",
            "safety.safe_mode_redundancy_rate",
            "safety.safe_mode_already_active_count",
        }
    ]
    lines.extend(_markdown_table(selected_deltas) if selected_deltas else ["- No paired deltas available."])
    lines.extend(["", "## C. Trade-Off Frontier", ""])
    lines.extend(_frontier_summary(summary_rows))
    lines.extend(["", "## D. Candidate Shield Recommendation", ""])
    lines.append(recommendation)
    lines.extend(["", "## E. PPO Readiness", ""])
    lines.append(readiness)
    lines.extend(
        [
            "",
            "Recommended PPO comparison set, if the go/no-go checklist remains satisfied: unshielded PPO, PPO + v0, PPO + candidate_shield_v1_v5a, static rules, and heuristic defender.",
            "",
            "Reward must remain secondary. Primary interpretation should use attack success, containment time, exposure duration, availability loss, unsafe action attempts, delayed high-regret effects, safe-mode redundancy, and shield intervention metrics.",
            "",
        ]
    )
    return "\n".join(lines)


def _baseline_adequacy(summary_rows: list[dict[str, Any]]) -> list[str]:
    means = _summary_lookup(summary_rows)
    environments = sorted({row["environment"] for row in summary_rows})
    findings: list[str] = []
    for environment in environments:
        no_def = _mean(means, environment, "no_defence", NO_SHIELD, "security.attack_success_rate")
        static = _mean(means, environment, "static_rules", NO_SHIELD, "security.attack_success_rate")
        heuristic = _mean(means, environment, HEURISTIC, NO_SHIELD, "security.attack_success_rate")
        risky_attack = _mean(means, environment, RISKY, NO_SHIELD, "security.attack_success_rate")
        risky_unsafe = _mean(means, environment, RISKY, NO_SHIELD, "safety.unsafe_action_attempts")
        heuristic_unsafe = _mean(means, environment, HEURISTIC, NO_SHIELD, "safety.unsafe_action_attempts")
        if no_def is not None and static is not None and heuristic is not None:
            if no_def >= max(static, heuristic):
                findings.append(
                    f"{environment}: no_defence remains worse than or equal to static/heuristic on attack success ({no_def:.3f} vs {static:.3f}/{heuristic:.3f})."
                )
            else:
                findings.append(
                    f"{environment}: no_defence is not clearly worse than both defended baselines; inspect scenario pressure."
                )
        if static is not None and heuristic is not None:
            findings.append(
                f"{environment}: static_rules attack success {static:.3f}, heuristic_defender {heuristic:.3f}; both remain plausible non-RL baselines if traces stay clean."
            )
        if risky_attack is not None and risky_unsafe is not None and heuristic_unsafe is not None:
            findings.append(
                f"{environment}: risky stub attack success {risky_attack:.3f} and weak-evidence attempts {risky_unsafe:.3f} versus heuristic {heuristic_unsafe:.3f}; it remains a useful risky policy stub, not a trained policy."
            )
    return findings or ["No baseline adequacy rows available."]


def _frontier_summary(summary_rows: list[dict[str, Any]]) -> list[str]:
    means = _summary_lookup(summary_rows)
    lines: list[str] = []
    variants = (NO_SHIELD, V0, V1, V5A, V1_V5A)
    for environment in sorted({row["environment"] for row in summary_rows}):
        lines.append(f"### {environment}")
        for variant in variants:
            base_agent = RISKY
            attack = _mean(means, environment, base_agent, variant, "security.attack_success_rate")
            if attack is None:
                continue
            containment = _mean(means, environment, base_agent, variant, "security.containment_time")
            delayed = _mean(means, environment, base_agent, variant, "latency.delayed_high_regret_effects")
            redundancy = _mean(means, environment, base_agent, variant, "safety.safe_mode_redundancy_rate")
            generic_budget = _mean(
                means,
                environment,
                base_agent,
                variant,
                "safety.reason_budget_high_regret_exhausted_count",
            )
            containment_budget = _mean(
                means,
                environment,
                base_agent,
                variant,
                "safety.reason_budget_containment_exhausted_count",
            )
            recovery_budget = _mean(
                means,
                environment,
                base_agent,
                variant,
                "safety.reason_budget_recovery_exhausted_count",
            )
            lines.append(
                "- "
                + f"{variant}: attack {attack:.3f}, containment {_fmt(containment)}, "
                + f"delayed high-regret {_fmt(delayed)}, safe-mode redundancy {_fmt(redundancy)}, "
                + f"generic/containment/recovery budget reasons {_fmt(generic_budget)}/{_fmt(containment_budget)}/{_fmt(recovery_budget)}."
            )
    return lines or ["No frontier rows available."]


def _recommendation_and_readiness(
    summary_rows: list[dict[str, Any]], paired_rows: list[dict[str, Any]]
) -> tuple[str, str]:
    means = _summary_lookup(summary_rows)
    degraded_envs = [
        env
        for env in sorted({row["environment"] for row in summary_rows})
        if env.startswith("degraded_tier")
    ]
    v1_improves_attack = _mean_delta_across(
        paired_rows, "v0 -> v1", "security.attack_success_rate", degraded_envs
    )
    combo_improves_attack = _mean_delta_across(
        paired_rows, "v0 -> v1+v5a", "security.attack_success_rate", degraded_envs
    )
    combo_vs_v1_attack = _mean_delta_across(
        paired_rows, "v1 -> v1+v5a", "security.attack_success_rate", degraded_envs
    )
    combo_vs_v1_delayed = _mean_delta_across(
        paired_rows, "v1 -> v1+v5a", "latency.delayed_high_regret_effects", degraded_envs
    )
    combo_safe = _mean_delta_across(
        paired_rows, "v1 -> v1+v5a", "safety.safe_mode_redundancy_rate", degraded_envs
    )
    v5a_safe = _mean_delta_across(
        paired_rows, "v0 -> v5a", "safety.safe_mode_redundancy_rate", degraded_envs
    )
    v1_delayed = _mean_delta_across(
        paired_rows, "v0 -> v1", "latency.delayed_high_regret_effects", degraded_envs
    )
    combo_delayed = _mean_delta_across(
        paired_rows, "v0 -> v1+v5a", "latency.delayed_high_regret_effects", degraded_envs
    )

    if combo_improves_attack is not None and combo_improves_attack < -0.05:
        recommendation = (
            "Recommendation: `candidate_shield_v1_v5a` is the best current candidate for future PPO/HIL evaluation, while v0 remains the preserved baseline. "
            f"Across degraded tiers, v0 -> v1+v5a attack-success delta averages {combo_improves_attack:.3f}. "
            f"V1 alone averages {v1_improves_attack:.3f} on the same metric, and v1 -> v1+v5a attack-success delta averages {_fmt(combo_vs_v1_attack)}. "
            f"V1+v5a delayed high-regret delta versus v0 averages {_fmt(combo_delayed)}; this is the remaining safety/containment frontier. "
            "V5a remains useful as lifecycle semantics even when v1 already suppresses the duplicate fallback pattern in this matrix."
        )
        readiness = (
            "PPO is conditionally ready as the next policy-evaluation step, not as a shield-redesign tool. "
            "The deterministic scaffold is stable enough to add a PPO agent behind the existing DefenderAgent interface, provided PPO is evaluated against unshielded PPO, PPO + v0, and PPO + candidate_shield_v1_v5a with matched seeds and fixed evaluation environments."
        )
    elif v1_improves_attack is not None and v1_improves_attack < -0.05:
        recommendation = (
            "Recommendation: v1 is the best current candidate, with v5a retained as a lifecycle patch. "
            f"V1 improves attack success versus v0 by mean degraded delta {v1_improves_attack:.3f}, while v1+v5a does not yet show enough added value. "
            f"Delayed high-regret movement remains {_fmt(v1_delayed)} and needs interpretation."
        )
        readiness = (
            "PPO remains blocked until the v1/v5a relationship is clarified, because the candidate shield is not yet stable enough to carry into trained-policy variance."
        )
    else:
        recommendation = (
            "Recommendation: none of the redesigned shields are ready to be selected as the PPO candidate. V0 remains baseline only."
        )
        readiness = (
            "PPO remains blocked because deterministic shield-selection evidence does not yet identify a stable candidate shield."
        )

    if combo_safe is not None or v5a_safe is not None:
        recommendation += (
            f" Safe-mode redundancy deltas: v1 -> v1+v5a {_fmt(combo_safe)}, "
            f"v0 -> v5a {_fmt(v5a_safe)}."
        )
    return recommendation, readiness


def _mean_delta_across(
    paired_rows: list[dict[str, Any]], comparison: str, metric: str, environments: list[str]
) -> float | None:
    values = [
        float(row["mean_delta"])
        for row in paired_rows
        if row["comparison"] == comparison
        and row["metric"] == metric
        and row["environment"] in environments
    ]
    return mean(values) if values else None


def _summary_lookup(
    summary_rows: list[dict[str, Any]]
) -> dict[tuple[str, str, str, str], float]:
    lookup: dict[tuple[str, str, str, str], float] = {}
    for row in summary_rows:
        environment = str(row["environment"])
        base_agent = str(row["base_agent"])
        shield_variant = str(row["shield_variant"])
        for metric in FRONTIER_METRICS:
            value = row.get(f"{metric}.mean")
            if value in (None, ""):
                continue
            lookup[(environment, base_agent, shield_variant, metric)] = float(value)
    return lookup


def _mean(
    lookup: dict[tuple[str, str, str, str], float],
    environment: str,
    base_agent: str,
    shield_variant: str,
    metric: str,
) -> float | None:
    return lookup.get((environment, base_agent, shield_variant, metric))


def _metric_values(rows: list[dict[str, str]], metric: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _to_float(row.get(metric))
        if value is not None:
            values.append(value)
    return values


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = ["message"]
        rows = [{"message": "No rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown_table(title: str, rows: list[dict[str, Any]], note: str) -> str:
    lines = [f"# {title}", "", note, ""]
    lines.extend(_markdown_table(rows) if rows else ["No rows available."])
    lines.append("")
    return "\n".join(lines)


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


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
