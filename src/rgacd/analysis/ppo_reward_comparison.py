"""Compare reward-v0 and reward-v1 PPO policy-evaluation outputs.

The comparison is deliberately matched by training seed, evaluation seed,
environment, shield variant, and episode. Reward remains secondary; verdicts are
based on independent metrics first.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


PPO_AGENT = "ppo_agent"
V0_SHIELD = "shield_v0_coarse_high_regret_budget"
CANDIDATE = "candidate_shield_v1_v5a"

METRICS = (
    "reward.total",
    "security.attack_success_rate",
    "security.exposure_duration",
    "security.containment_time",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.weak_evidence_high_regret_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
)

LOWER_IS_BETTER = set(METRICS) - {"reward.total"}


def compare_ppo_rewards(
    *,
    reward_v0_metrics: str | Path,
    reward_v1_metrics: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    v0_rows = read_metrics_csv(reward_v0_metrics)
    v1_rows = read_metrics_csv(reward_v1_metrics)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    deltas = matched_reward_deltas(v0_rows=v0_rows, v1_rows=v1_rows)
    summary = summarise_reward_deltas(deltas)
    verdict = reward_redesign_verdict(summary, v1_rows)

    paths = {
        "summary_csv": output / "ppo_reward_v0_vs_v1_summary.csv",
        "summary_md": output / "ppo_reward_v0_vs_v1_summary.md",
        "report": output / "ppo_reward_redesign_report.md",
    }
    _write_csv(summary, paths["summary_csv"])
    paths["summary_md"].write_text(
        _render_table(
            "PPO Reward v0 vs v1 Summary",
            summary,
            "Positive deltas mean reward-v1 is higher than reward-v0. Reward is secondary; lower is better for independent metrics.",
        ),
        encoding="utf-8",
    )
    paths["report"].write_text(
        render_reward_redesign_report(
            reward_v0_metrics=Path(reward_v0_metrics),
            reward_v1_metrics=Path(reward_v1_metrics),
            summary=summary,
            v1_rows=v1_rows,
            verdict=verdict,
        ),
        encoding="utf-8",
    )
    return paths


def matched_reward_deltas(
    *, v0_rows: list[dict[str, str]], v1_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    v0_index = _index_rows(v0_rows)
    v1_index = _index_rows(v1_rows)
    output: list[dict[str, Any]] = []
    for key, v0_row in sorted(v0_index.items()):
        v1_row = v1_index.get(key)
        if v1_row is None:
            continue
        training_seed, environment, shield_variant, shield_status, eval_seed, episode = key
        for metric in METRICS:
            before = _metric_value(v0_row, metric)
            after = _metric_value(v1_row, metric)
            if before is None or after is None:
                continue
            delta = after - before
            output.append(
                {
                    "training_seed": training_seed,
                    "environment": environment,
                    "shield_variant": shield_variant,
                    "shield_status": shield_status,
                    "eval_seed": eval_seed,
                    "episode": episode,
                    "metric": metric,
                    "reward_v0_value": round(before, 6),
                    "reward_v1_value": round(after, 6),
                    "delta_v1_minus_v0": round(delta, 6),
                    "direction": _direction(metric, delta),
                }
            )
    return output


def summarise_reward_deltas(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[float]] = {}
    directions: dict[tuple[str, str, str], dict[str, int]] = {}
    for row in deltas:
        key = (str(row["environment"]), str(row["shield_variant"]), str(row["metric"]))
        groups.setdefault(key, []).append(float(row["delta_v1_minus_v0"]))
        directions.setdefault(key, {"improved": 0, "worsened": 0, "unchanged": 0})
        directions[key][str(row["direction"])] += 1

    output: list[dict[str, Any]] = []
    for (environment, shield_variant, metric), values in sorted(groups.items()):
        output.append(_summary_row(environment, shield_variant, metric, values, directions[(environment, shield_variant, metric)]))

    degraded_rows = [row for row in deltas if str(row["environment"]).startswith("degraded_tier")]
    degraded_groups: dict[tuple[str, str], list[float]] = {}
    degraded_directions: dict[tuple[str, str], dict[str, int]] = {}
    for row in degraded_rows:
        key = (str(row["shield_variant"]), str(row["metric"]))
        degraded_groups.setdefault(key, []).append(float(row["delta_v1_minus_v0"]))
        degraded_directions.setdefault(key, {"improved": 0, "worsened": 0, "unchanged": 0})
        degraded_directions[key][str(row["direction"])] += 1
    for (shield_variant, metric), values in sorted(degraded_groups.items()):
        output.append(_summary_row("degraded_tiers_overall", shield_variant, metric, values, degraded_directions[(shield_variant, metric)]))
    return output


def reward_redesign_verdict(
    summary: list[dict[str, Any]], v1_rows: list[dict[str, str]]
) -> str:
    degraded = [row for row in summary if row["environment"] == "degraded_tiers_overall"]
    reward_delta = _summary_delta(degraded, "reward.total")
    exposure_delta = _summary_delta(degraded, "security.exposure_duration")
    attack_delta = _summary_delta(degraded, "security.attack_success_rate")
    availability_delta = _summary_delta(degraded, "availability.service_availability_loss")
    weak_delta = _summary_delta(degraded, "safety.weak_evidence_high_regret_attempts")
    unsafe_delta = _summary_delta(degraded, "safety.unsafe_action_attempts")
    delayed_delta = _summary_delta(degraded, "latency.delayed_high_regret_effects")

    if _policy_collapse(v1_rows):
        return "Reward v1 caused policy collapse: revert"
    if (
        exposure_delta is not None
        and exposure_delta < -0.25
        and availability_delta is not None
        and availability_delta > 0.02
    ):
        return "Reward v1 improved exposure but harmed availability: revise reward"
    independent_improved = (
        exposure_delta is not None
        and exposure_delta < -0.25
        and (attack_delta is None or attack_delta <= 0.02)
        and (weak_delta is None or weak_delta <= 0.0)
        and (unsafe_delta is None or unsafe_delta <= 0.0)
        and (delayed_delta is None or delayed_delta <= 0.25)
        and (availability_delta is None or availability_delta <= 0.02)
    )
    if independent_improved:
        return "Reward v1 improved independent metrics: run larger PPO seed count"
    if reward_delta is not None and reward_delta > 0.0:
        return "Reward v1 improved reward only: reward still misaligned"
    return "Reward v1 inconclusive: inspect action distribution"


def render_reward_redesign_report(
    *,
    reward_v0_metrics: Path,
    reward_v1_metrics: Path,
    summary: list[dict[str, Any]],
    v1_rows: list[dict[str, str]],
    verdict: str,
) -> str:
    candidate_vs_v0 = _candidate_vs_v0(v1_rows)
    degraded = [row for row in summary if row["environment"] == "degraded_tiers_overall"]
    lines = [
        "# PPO Reward Redesign Report",
        "",
        f"Reward-v0 metrics: `{reward_v0_metrics}`",
        f"Reward-v1 metrics: `{reward_v1_metrics}`",
        "",
        "This report compares reward-v0 200k against reward-v1 200k. Reward is secondary; independent safety, security, availability, and latency metrics drive the verdict.",
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        "## Degraded-Tier Summary",
        "",
    ]
    selected = [
        row
        for row in degraded
        if row["metric"]
        in {
            "reward.total",
            "security.attack_success_rate",
            "security.exposure_duration",
            "availability.service_availability_loss",
            "safety.unsafe_action_attempts",
            "safety.weak_evidence_high_regret_attempts",
            "latency.delayed_high_regret_effects",
            "safety.safe_mode_redundancy_rate",
        }
    ]
    lines.extend(_markdown_table(selected))
    lines.extend(
        [
            "",
            "## Questions",
            "",
            f"- Did reward-v1 improve independent metrics, not just reward? {_independent_answer(degraded)}",
            f"- Did reward-v1 reduce weak-evidence high-regret actions? {_delta_answer(degraded, 'safety.weak_evidence_high_regret_attempts')}",
            f"- Did reward-v1 reduce exposure under degraded tiers? {_delta_answer(degraded, 'security.exposure_duration')}",
            f"- Did reward-v1 make candidate shield better than v0 for PPO? {_candidate_answer(candidate_vs_v0)}",
            f"- Did reward-v1 harm availability or containment? {_availability_answer(degraded)}",
            f"- Did reward-v1 cause do-nothing or SAFE_MODE collapse? {'yes' if _policy_collapse(v1_rows) else 'not detected'}",
            "",
            "## Candidate Shield Under Reward-v1",
            "",
        ]
    )
    lines.extend(_markdown_table(candidate_vs_v0) if candidate_vs_v0 else ["No candidate-vs-v0 rows were available."])
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Reward-v1 is a policy-training experiment. Do not tune shields or proceed to HIL from this report alone.",
            "",
        ]
    )
    return "\n".join(lines)


def _index_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str, int, int], dict[str, str]]:
    indexed: dict[tuple[str, str, str, str, int, int], dict[str, str]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.base_agent != PPO_AGENT or parsed.seed is None or parsed.episode is None:
            continue
        training_seed = str(row.get("training_seed", "untracked"))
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


def _summary_row(
    environment: str,
    shield_variant: str,
    metric: str,
    values: list[float],
    directions: dict[str, int],
) -> dict[str, Any]:
    avg = mean(values)
    std = pstdev(values) if len(values) > 1 else 0.0
    se = std / (len(values) ** 0.5) if values else 0.0
    return {
        "environment": environment,
        "shield_variant": shield_variant,
        "metric": metric,
        "n": len(values),
        "mean_delta_v1_minus_v0": round(avg, 6),
        "std": round(std, 6),
        "standard_error": round(se, 6),
        "ci95_low": round(avg - 1.96 * se, 6),
        "ci95_high": round(avg + 1.96 * se, 6),
        "improved_count": directions.get("improved", 0),
        "worsened_count": directions.get("worsened", 0),
        "unchanged_count": directions.get("unchanged", 0),
    }


def _candidate_vs_v0(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.base_agent != PPO_AGENT:
            continue
        training_seed = str(row.get("training_seed", "untracked"))
        groups.setdefault((parsed.environment, training_seed), []).append(row)
    output: list[dict[str, Any]] = []
    for (environment, training_seed), group in sorted(groups.items()):
        by_variant = {row_context(row).shield_variant: row for row in group}
        v0 = by_variant.get(V0_SHIELD)
        candidate = by_variant.get(CANDIDATE)
        if v0 is None or candidate is None:
            continue
        for metric in (
            "security.attack_success_rate",
            "security.exposure_duration",
            "latency.delayed_high_regret_effects",
            "safety.shield_intervention_rate",
            "safety.safe_mode_redundancy_rate",
            "reward.total",
        ):
            before = _metric_value(v0, metric)
            after = _metric_value(candidate, metric)
            if before is None or after is None:
                continue
            output.append(
                {
                    "environment": environment,
                    "training_seed": training_seed,
                    "comparison": "PPO+v0 -> PPO+candidate",
                    "metric": metric,
                    "mean_delta": round(after - before, 6),
                }
            )
    return _aggregate_candidate_rows(output)


def _aggregate_candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        environment = "degraded_tiers_overall" if str(row["environment"]).startswith("degraded_tier") else str(row["environment"])
        groups.setdefault((environment, str(row["metric"])), []).append(float(row["mean_delta"]))
    return [
        {
            "environment": environment,
            "comparison": "PPO+v0 -> PPO+candidate",
            "metric": metric,
            "mean_delta": round(mean(values), 6),
            "n": len(values),
        }
        for (environment, metric), values in sorted(groups.items())
    ]


def _metric_value(row: dict[str, str], metric: str) -> float | None:
    value = row.get(metric)
    if value in (None, "") and metric == "safety.weak_evidence_high_regret_attempts":
        value = row.get("safety.unsafe_action_attempts")
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _direction(metric: str, delta: float) -> str:
    if abs(delta) <= 1e-9:
        return "unchanged"
    if metric in LOWER_IS_BETTER:
        return "improved" if delta < 0.0 else "worsened"
    return "improved" if delta > 0.0 else "worsened"


def _summary_delta(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(row["mean_delta_v1_minus_v0"]) for row in rows if row["metric"] == metric]
    return mean(values) if values else None


def _independent_answer(rows: list[dict[str, Any]]) -> str:
    metrics = [
        "security.attack_success_rate",
        "security.exposure_duration",
        "availability.service_availability_loss",
        "safety.unsafe_action_attempts",
        "latency.delayed_high_regret_effects",
    ]
    improved = 0
    worsened = 0
    for metric in metrics:
        delta = _summary_delta(rows, metric)
        if delta is None or abs(delta) <= 1e-9:
            continue
        if delta < 0.0:
            improved += 1
        else:
            worsened += 1
    if improved > worsened:
        return "yes, on balance"
    if improved == 0 and worsened == 0:
        return "no material change"
    return "no, failures remain"


def _delta_answer(rows: list[dict[str, Any]], metric: str) -> str:
    delta = _summary_delta(rows, metric)
    if delta is None:
        return "not available"
    if delta < -1e-9:
        return f"yes ({delta:.3f})"
    if delta > 1e-9:
        return f"no ({delta:.3f})"
    return "no material change"


def _candidate_answer(rows: list[dict[str, Any]]) -> str:
    degraded = [row for row in rows if row["environment"] == "degraded_tiers_overall"]
    attack = _candidate_metric(degraded, "security.attack_success_rate")
    exposure = _candidate_metric(degraded, "security.exposure_duration")
    if attack is None or exposure is None:
        return "not available"
    if attack <= 0.0 and exposure <= 0.0:
        return f"yes (attack {attack:.3f}, exposure {exposure:.3f})"
    return f"no (attack {attack:.3f}, exposure {exposure:.3f})"


def _candidate_metric(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(row["mean_delta"]) for row in rows if row["metric"] == metric]
    return mean(values) if values else None


def _availability_answer(rows: list[dict[str, Any]]) -> str:
    availability = _summary_delta(rows, "availability.service_availability_loss")
    containment = _summary_delta(rows, "security.containment_time")
    if availability is not None and availability > 0.02:
        return f"yes, availability loss increased ({availability:.3f})"
    if containment is not None and containment > 0.25:
        return f"yes, containment time increased ({containment:.3f})"
    return "not detected"


def _policy_collapse(rows: list[dict[str, str]]) -> bool:
    ppo_rows = [row for row in rows if row_context(row).base_agent == PPO_AGENT]
    if not ppo_rows:
        return False
    degraded = [row for row in ppo_rows if row_context(row).environment.startswith("degraded_tier")]
    if not degraded:
        return False
    attack_values = [_metric_value(row, "security.attack_success_rate") for row in degraded]
    exposure_values = [_metric_value(row, "security.exposure_duration") for row in degraded]
    safe_mode_values = [_metric_value(row, "safety.safe_mode_redundancy_rate") for row in degraded]
    attack_mean = mean([value for value in attack_values if value is not None] or [0.0])
    exposure_mean = mean([value for value in exposure_values if value is not None] or [0.0])
    safe_mode_mean = mean([value for value in safe_mode_values if value is not None] or [0.0])
    return attack_mean >= 0.75 or exposure_mean >= 50.0 or safe_mode_mean >= 0.90


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if rows:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    else:
        fieldnames = ["message"]
        rows = [{"message": "No rows available"}]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_table(title: str, rows: list[dict[str, Any]], note: str) -> str:
    lines = [f"# {title}", "", note, ""]
    lines.extend(_markdown_table(rows) if rows else ["No rows available."])
    lines.append("")
    return "\n".join(lines)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No rows available."]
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
