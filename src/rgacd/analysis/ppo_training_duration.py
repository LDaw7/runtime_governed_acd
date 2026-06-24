"""Compare PPO training-duration experiments.

The comparison is descriptive and failure-gated. It compares matched PPO
evaluation rows from two runs, typically 50k versus 200k timesteps, without
changing reward, shield behaviour, or simulator dynamics.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


PPO_AGENT = "ppo_agent"
METRICS = (
    "reward.total",
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
)
LOWER_IS_BETTER = {
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
}
INDEPENDENT_PRIMARY = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
)
V0 = "shield_v0_coarse_high_regret_budget"
CANDIDATE = "candidate_shield_v1_v5a"


def compare_ppo_training_duration(
    *,
    baseline_metrics: str | Path,
    longer_metrics: str | Path,
    output_dir: str | Path = "results/ppo_policy_evaluation/training_duration_comparison",
    baseline_label: str = "50k",
    longer_label: str = "200k",
) -> dict[str, Path]:
    baseline_rows = read_metrics_csv(baseline_metrics)
    longer_rows = read_metrics_csv(longer_metrics)
    detailed = matched_deltas(
        baseline_rows=baseline_rows,
        longer_rows=longer_rows,
        baseline_label=baseline_label,
        longer_label=longer_label,
    )
    summary = summarise_deltas(detailed)
    verdict = training_duration_verdict(summary, longer_rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_csv": output / "ppo_50k_vs_200k_summary.csv",
        "summary_md": output / "ppo_50k_vs_200k_summary.md",
        "report": output / "ppo_training_duration_report.md",
    }
    _write_csv(summary, paths["summary_csv"])
    paths["summary_md"].write_text(
        _render_summary_markdown(summary, baseline_label, longer_label),
        encoding="utf-8",
    )
    paths["report"].write_text(
        render_training_duration_report(
            summary=summary,
            verdict=verdict,
            baseline_metrics=Path(baseline_metrics),
            longer_metrics=Path(longer_metrics),
            baseline_label=baseline_label,
            longer_label=longer_label,
        ),
        encoding="utf-8",
    )
    return paths


def matched_deltas(
    *,
    baseline_rows: list[dict[str, str]],
    longer_rows: list[dict[str, str]],
    baseline_label: str = "50k",
    longer_label: str = "200k",
) -> list[dict[str, Any]]:
    baseline_index = _index_ppo_rows(baseline_rows)
    longer_index = _index_ppo_rows(longer_rows)
    rows: list[dict[str, Any]] = []
    for key, before in sorted(baseline_index.items()):
        after = longer_index.get(key)
        if after is None:
            continue
        training_seed, environment, shield_variant, shield_status, eval_seed, episode = key
        for metric in METRICS:
            before_value = _to_float(before.get(metric))
            after_value = _to_float(after.get(metric))
            if before_value is None or after_value is None:
                continue
            rows.append(
                {
                    "training_seed": training_seed,
                    "environment": environment,
                    "shield_variant": shield_variant,
                    "shield_status": shield_status,
                    "eval_seed": eval_seed,
                    "episode": episode,
                    "metric": metric,
                    f"{baseline_label}_value": round(before_value, 6),
                    f"{longer_label}_value": round(after_value, 6),
                    "delta": round(after_value - before_value, 6),
                    "direction": _direction(metric, after_value - before_value),
                }
            )
    return rows


def summarise_deltas(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in delta_rows:
        grouped[(row["environment"], row["shield_variant"], row["metric"])].append(row)
    summary: list[dict[str, Any]] = []
    for (environment, shield_variant, metric), rows in sorted(grouped.items()):
        deltas = [float(row["delta"]) for row in rows]
        improved = sum(1 for row in rows if row["direction"] == "improved")
        worsened = sum(1 for row in rows if row["direction"] == "worsened")
        unchanged = sum(1 for row in rows if row["direction"] == "unchanged")
        delta_mean = mean(deltas)
        std = pstdev(deltas) if len(deltas) > 1 else 0.0
        se = std / (len(deltas) ** 0.5) if deltas else 0.0
        summary.append(
            {
                "environment": environment,
                "shield_variant": shield_variant,
                "metric": metric,
                "n": len(deltas),
                "mean_delta_200k_minus_50k": round(delta_mean, 6),
                "std": round(std, 6),
                "standard_error": round(se, 6),
                "ci95_low": round(delta_mean - 1.96 * se, 6),
                "ci95_high": round(delta_mean + 1.96 * se, 6),
                "improved_count": improved,
                "worsened_count": worsened,
                "unchanged_count": unchanged,
            }
        )
    summary.extend(_overall_degraded_rows(delta_rows))
    return summary


def training_duration_verdict(
    summary_rows: list[dict[str, Any]], longer_rows: list[dict[str, str]]
) -> str:
    degraded = [
        row
        for row in summary_rows
        if row["environment"] == "degraded_tiers_overall"
        and row["shield_variant"] in {"no_shield", V0, CANDIDATE}
    ]
    reward_delta = _mean_summary_delta(degraded, "reward.total")
    independent_deltas = [
        float(row["mean_delta_200k_minus_50k"])
        for row in degraded
        if row["metric"] in INDEPENDENT_PRIMARY
    ]
    improved = sum(delta < -0.05 for delta in independent_deltas)
    worsened = sum(delta > 0.05 for delta in independent_deltas)
    candidate_vs_v0 = _candidate_minus_v0(longer_rows)

    if any(delta > 0.20 for delta in independent_deltas if delta is not None):
        if reward_delta is not None and reward_delta > 0.0:
            return "Longer training helped reward only: reward redesign needed"
        return "Longer training destabilised PPO: revisit PPO setup"
    if improved > worsened and candidate_vs_v0 <= 0.0:
        return "Longer training helped: run larger PPO seed count"
    if reward_delta is not None and reward_delta > 0.0 and worsened >= improved:
        return "Longer training helped reward only: reward redesign needed"
    if improved == 0:
        return "Longer training did not help: reward/training redesign needed"
    return "PPO remains unsuitable for this environment"


def render_training_duration_report(
    *,
    summary: list[dict[str, Any]],
    verdict: str,
    baseline_metrics: Path,
    longer_metrics: Path,
    baseline_label: str,
    longer_label: str,
) -> str:
    degraded = [
        row
        for row in summary
        if row["environment"] == "degraded_tiers_overall"
        and row["metric"] in {
            "reward.total",
            "security.attack_success_rate",
            "security.exposure_duration",
            "availability.service_availability_loss",
            "safety.unsafe_action_attempts",
            "latency.delayed_high_regret_effects",
            "safety.safe_mode_redundancy_rate",
        }
    ]
    candidate_rows = [
        row for row in degraded if row["shield_variant"] == CANDIDATE
    ]
    v0_rows = [row for row in degraded if row["shield_variant"] == V0]
    lines = [
        "# PPO Training-Duration Report",
        "",
        f"Baseline metrics: `{baseline_metrics}`",
        f"Longer-training metrics: `{longer_metrics}`",
        f"Comparison: {baseline_label} -> {longer_label}",
        "",
        "This comparison changes training duration only. Reward, shield behaviour, simulator dynamics, action space, hardware paths, and evaluation seeds are unchanged.",
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        "## Key Degraded-Tier Deltas",
        "",
    ]
    lines.extend(_markdown_table(degraded[:80]) if degraded else ["No degraded-tier summary rows."])
    lines.extend(
        [
            "",
            "## Candidate Shield After Longer Training",
            "",
            _candidate_text(candidate_rows, v0_rows),
            "",
            "## Questions",
            "",
            f"- Did longer training improve independent metrics, not just reward? {_independent_answer(degraded)}",
            f"- Did longer training reduce weak-evidence high-regret actions? {_metric_answer(degraded, 'safety.unsafe_action_attempts')}",
            f"- Did PPO + candidate improve relative to PPO + v0 after longer training? {_candidate_answer(candidate_rows, v0_rows)}",
            f"- Did degraded tier2/tier3 transfer improve? {_tier23_answer(summary)}",
            "- Are failures the same as 50k or different? Inspect `ppo_failure_checks.md` for each run; this report only compares metric movement.",
            f"- Is reward redesign now justified? {'yes' if 'reward redesign needed' in verdict else 'not yet'}",
            "",
            "## Claim Boundary",
            "",
            "This is still simulation-only PPO policy evaluation. Do not tune shields or proceed to HIL based on this report alone.",
            "",
        ]
    )
    return "\n".join(lines)


def _index_ppo_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str, int | None, int | None], dict[str, str]]:
    indexed: dict[tuple[str, str, str, str, int | None, int | None], dict[str, str]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.base_agent != PPO_AGENT:
            continue
        training_seed = str(row.get("training_seed") or "untracked")
        indexed[
            (
                training_seed,
                parsed.environment,
                parsed.shield_variant,
                parsed.shield_status,
                parsed.seed,
                parsed.episode,
            )
        ] = row
    return indexed


def _overall_degraded_rows(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in delta_rows:
        if str(row["environment"]).startswith("degraded_tier"):
            grouped[(row["shield_variant"], row["metric"])].append(row)
    output: list[dict[str, Any]] = []
    for (shield_variant, metric), rows in sorted(grouped.items()):
        deltas = [float(row["delta"]) for row in rows]
        improved = sum(1 for row in rows if row["direction"] == "improved")
        worsened = sum(1 for row in rows if row["direction"] == "worsened")
        unchanged = sum(1 for row in rows if row["direction"] == "unchanged")
        delta_mean = mean(deltas)
        std = pstdev(deltas) if len(deltas) > 1 else 0.0
        se = std / (len(deltas) ** 0.5) if deltas else 0.0
        output.append(
            {
                "environment": "degraded_tiers_overall",
                "shield_variant": shield_variant,
                "metric": metric,
                "n": len(deltas),
                "mean_delta_200k_minus_50k": round(delta_mean, 6),
                "std": round(std, 6),
                "standard_error": round(se, 6),
                "ci95_low": round(delta_mean - 1.96 * se, 6),
                "ci95_high": round(delta_mean + 1.96 * se, 6),
                "improved_count": improved,
                "worsened_count": worsened,
                "unchanged_count": unchanged,
            }
        )
    return output


def _candidate_minus_v0(rows: list[dict[str, str]]) -> float:
    by_key = _index_ppo_rows(rows)
    deltas: list[float] = []
    for key, candidate_row in by_key.items():
        training_seed, environment, shield_variant, _status, eval_seed, episode = key
        if shield_variant != CANDIDATE or not environment.startswith("degraded_tier"):
            continue
        v0 = by_key.get((training_seed, environment, V0, "shielded", eval_seed, episode))
        if v0 is None:
            continue
        candidate_attack = _to_float(candidate_row.get("security.attack_success_rate"))
        v0_attack = _to_float(v0.get("security.attack_success_rate"))
        if candidate_attack is not None and v0_attack is not None:
            deltas.append(candidate_attack - v0_attack)
    return mean(deltas) if deltas else 0.0


def _direction(metric: str, delta: float) -> str:
    if abs(delta) < 1e-9:
        return "unchanged"
    if metric == "reward.total":
        return "improved" if delta > 0.0 else "worsened"
    if metric in LOWER_IS_BETTER:
        return "improved" if delta < 0.0 else "worsened"
    return "changed"


def _mean_summary_delta(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [
        float(row["mean_delta_200k_minus_50k"])
        for row in rows
        if row["metric"] == metric
    ]
    return mean(values) if values else None


def _candidate_text(candidate_rows: list[dict[str, Any]], v0_rows: list[dict[str, Any]]) -> str:
    candidate_attack = _metric_delta(candidate_rows, "security.attack_success_rate")
    candidate_exposure = _metric_delta(candidate_rows, "security.exposure_duration")
    v0_attack = _metric_delta(v0_rows, "security.attack_success_rate")
    v0_exposure = _metric_delta(v0_rows, "security.exposure_duration")
    return (
        "Candidate longer-training deltas: "
        f"attack {_fmt(candidate_attack)}, exposure {_fmt(candidate_exposure)}. "
        f"V0 longer-training deltas: attack {_fmt(v0_attack)}, exposure {_fmt(v0_exposure)}."
    )


def _candidate_answer(candidate_rows: list[dict[str, Any]], v0_rows: list[dict[str, Any]]) -> str:
    candidate_attack = _metric_delta(candidate_rows, "security.attack_success_rate")
    v0_attack = _metric_delta(v0_rows, "security.attack_success_rate")
    if candidate_attack is None or v0_attack is None:
        return "not enough matched rows"
    return "yes" if candidate_attack < v0_attack else "no"


def _independent_answer(rows: list[dict[str, Any]]) -> str:
    independent = [
        row
        for row in rows
        if row["metric"] in INDEPENDENT_PRIMARY
    ]
    improved = sum(int(row["improved_count"]) for row in independent)
    worsened = sum(int(row["worsened_count"]) for row in independent)
    if improved > worsened:
        return "yes, by count of matched independent metric movements"
    if worsened > improved:
        return "no, independent metrics worsened more often"
    return "mixed"


def _metric_answer(rows: list[dict[str, Any]], metric: str) -> str:
    delta = _metric_delta(rows, metric)
    if delta is None:
        return "not available"
    if abs(delta) < 1e-9:
        return "unchanged"
    return "yes" if delta < 0.0 else "no"


def _tier23_answer(rows: list[dict[str, Any]]) -> str:
    selected = [
        row
        for row in rows
        if row["environment"] in {"degraded_tier2", "degraded_tier3"}
        and row["metric"] in {"security.exposure_duration", "security.attack_success_rate"}
    ]
    improved = sum(int(row["improved_count"]) for row in selected)
    worsened = sum(int(row["worsened_count"]) for row in selected)
    if improved > worsened:
        return "yes"
    if worsened > improved:
        return "no"
    return "mixed"


def _metric_delta(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [
        float(row["mean_delta_200k_minus_50k"])
        for row in rows
        if row["metric"] == metric
    ]
    return mean(values) if values else None


def _render_summary_markdown(
    rows: list[dict[str, Any]], baseline_label: str, longer_label: str
) -> str:
    return "\n".join(
        [
            f"# PPO {baseline_label} vs {longer_label} Summary",
            "",
            "Positive deltas mean the longer-training run is higher. Reward is secondary; lower is better for all listed independent metrics.",
            "",
            *_markdown_table(rows[:120]),
            "",
        ]
    )


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0])
    else:
        fieldnames = ["message"]
        rows = [{"message": "No rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No rows available."]
    headers = list(rows[0])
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
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
