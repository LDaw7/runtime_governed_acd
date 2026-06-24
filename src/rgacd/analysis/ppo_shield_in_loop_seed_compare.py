"""Compare 3-seed and 5-seed shield-in-loop PPO replications."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean
from typing import Any

from rgacd.analysis.ppo_shield_in_loop import CANDIDATE, V0, cross_deltas
from rgacd.analysis.sanity import read_metrics_csv, row_context


PPO = "ppo_agent"
NO_SHIELD = "no_shield"
ALIGNMENT_COMPARISON = "unshielded-trained+candidate -> candidate-trained+candidate"
PATH_COMPARISON = "v0-trained+v0 -> candidate-trained+candidate"


def compare_shield_in_loop_seed_counts(
    *,
    baseline_metrics: str | Path,
    expanded_metrics: str | Path,
    output_dir: str | Path = "results/ppo_policy_evaluation/shield_in_loop_seed_count_comparison",
    baseline_label: str = "3seed",
    expanded_label: str = "5seed",
    output_prefix: str | None = None,
    report_name: str = "shield_in_loop_seed_count_report.md",
    seed_groups: dict[str, set[str]] | None = None,
    verdict_mode: str = "5seed",
) -> dict[str, Path]:
    baseline_rows = _ppo_rows(read_metrics_csv(baseline_metrics))
    expanded_rows = _ppo_rows(read_metrics_csv(expanded_metrics))
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    summary_rows = [
        _dataset_summary(baseline_label, baseline_rows),
        _dataset_summary(expanded_label, expanded_rows),
    ]
    seed_group_rows = _seed_group_rows(
        expanded_rows,
        seed_groups
        or {
            "5seed_existing_101_103": {"101", "102", "103"},
            "5seed_new_104_105": {"104", "105"},
        },
    )
    verdict = _verdict(
        summary_rows,
        seed_group_rows,
        expanded_label=expanded_label,
        verdict_mode=verdict_mode,
    )
    prefix = output_prefix or f"shield_in_loop_{baseline_label}_vs_{expanded_label}_summary"

    paths = {
        "summary_csv": target / f"{prefix}.csv",
        "summary_md": target / f"{prefix}.md",
        "report": target / report_name,
    }
    _write_csv(summary_rows + seed_group_rows, paths["summary_csv"])
    paths["summary_md"].write_text(
        _render_table(
            f"Shield-In-Loop {baseline_label} vs {expanded_label} Summary",
            summary_rows + seed_group_rows,
        ),
        encoding="utf-8",
    )
    paths["report"].write_text(
        _render_report(
            summary_rows,
            seed_group_rows,
            verdict,
            baseline_metrics,
            expanded_metrics,
            baseline_label=baseline_label,
            expanded_label=expanded_label,
        ),
        encoding="utf-8",
    )
    return paths


def _dataset_summary(label: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    deltas = cross_deltas(rows)
    seeds = sorted({_training_seed(row) for row in rows if _training_seed(row) != "untracked"})
    return {
        "scope": label,
        "training_seeds": ",".join(seeds),
        "training_seed_count": len(seeds),
        "ppo_episode_rows": len(rows),
        "candidate_alignment_exposure_delta": _mean_delta(
            deltas, ALIGNMENT_COMPARISON, "security.exposure_duration", degraded_only=True
        ),
        "candidate_alignment_attack_delta": _mean_delta(
            deltas, ALIGNMENT_COMPARISON, "security.attack_success_rate", degraded_only=True
        ),
        "candidate_alignment_delayed_high_regret_delta": _mean_delta(
            deltas, ALIGNMENT_COMPARISON, "latency.delayed_high_regret_effects", degraded_only=True
        ),
        "candidate_path_vs_v0_path_exposure_delta": _mean_delta(
            deltas, PATH_COMPARISON, "security.exposure_duration", degraded_only=True
        ),
        "candidate_path_vs_v0_path_attack_delta": _mean_delta(
            deltas, PATH_COMPARISON, "security.attack_success_rate", degraded_only=True
        ),
        "candidate_path_vs_v0_path_delayed_high_regret_delta": _mean_delta(
            deltas, PATH_COMPARISON, "latency.delayed_high_regret_effects", degraded_only=True
        ),
        "candidate_vs_v0_exposure_gap_tier23": _variant_gap(
            rows, "security.exposure_duration", envs={"degraded_tier2", "degraded_tier3"}
        ),
        "candidate_vs_v0_intervention_gap_tier23": _variant_gap(
            rows, "safety.shield_intervention_rate", envs={"degraded_tier2", "degraded_tier3"}
        ),
        "candidate_vs_v0_delayed_high_regret_gap_tier23": _variant_gap(
            rows, "latency.delayed_high_regret_effects", envs={"degraded_tier2", "degraded_tier3"}
        ),
        "candidate_trained_candidate_exposure_tier23": _condition_mean(
            rows,
            metric="security.exposure_duration",
            training_mode="train_with_candidate",
            shield_variant=CANDIDATE,
            envs={"degraded_tier2", "degraded_tier3"},
        ),
        "v0_trained_v0_exposure_tier23": _condition_mean(
            rows,
            metric="security.exposure_duration",
            training_mode="train_with_v0",
            shield_variant=V0,
            envs={"degraded_tier2", "degraded_tier3"},
        ),
    }


def _seed_group_rows(
    rows: list[dict[str, str]], groups: dict[str, set[str]]
) -> list[dict[str, Any]]:
    output = []
    for label, seeds in groups.items():
        group_rows = [row for row in rows if _training_seed(row) in seeds]
        if not group_rows:
            continue
        output.append(
            {
                "scope": label,
                "training_seeds": ",".join(sorted(seeds)),
                "training_seed_count": len({_training_seed(row) for row in group_rows}),
                "ppo_episode_rows": len(group_rows),
                "candidate_alignment_exposure_delta": _condition_mean(
                    group_rows,
                    metric="security.exposure_duration",
                    training_mode="train_with_candidate",
                    shield_variant=CANDIDATE,
                    degraded_only=True,
                )
                - _condition_mean(
                    group_rows,
                    metric="security.exposure_duration",
                    training_mode="unshielded",
                    shield_variant=CANDIDATE,
                    degraded_only=True,
                ),
                "candidate_alignment_attack_delta": _condition_mean(
                    group_rows,
                    metric="security.attack_success_rate",
                    training_mode="train_with_candidate",
                    shield_variant=CANDIDATE,
                    degraded_only=True,
                )
                - _condition_mean(
                    group_rows,
                    metric="security.attack_success_rate",
                    training_mode="unshielded",
                    shield_variant=CANDIDATE,
                    degraded_only=True,
                ),
                "candidate_vs_v0_exposure_gap_tier23": _variant_gap(
                    group_rows,
                    "security.exposure_duration",
                    envs={"degraded_tier2", "degraded_tier3"},
                ),
                "candidate_vs_v0_intervention_gap_tier23": _variant_gap(
                    group_rows,
                    "safety.shield_intervention_rate",
                    envs={"degraded_tier2", "degraded_tier3"},
                ),
                "candidate_vs_v0_delayed_high_regret_gap_tier23": _variant_gap(
                    group_rows,
                    "latency.delayed_high_regret_effects",
                    envs={"degraded_tier2", "degraded_tier3"},
                ),
            }
        )
    return output


def _verdict(
    summary_rows: list[dict[str, Any]],
    seed_group_rows: list[dict[str, Any]],
    *,
    expanded_label: str,
    verdict_mode: str,
) -> str:
    expanded = next(row for row in summary_rows if row["scope"] == expanded_label)
    new_seed = seed_group_rows[-1] if seed_group_rows else None
    alignment = _to_float(expanded.get("candidate_alignment_exposure_delta"))
    path_exposure = _to_float(expanded.get("candidate_path_vs_v0_path_exposure_delta"))
    path_attack = _to_float(expanded.get("candidate_path_vs_v0_path_attack_delta"))
    aggregate_gap = _to_float(expanded.get("candidate_vs_v0_exposure_gap_tier23"))
    new_alignment = _to_float(new_seed.get("candidate_alignment_exposure_delta")) if new_seed else None
    if alignment is not None and alignment < -0.5 and path_exposure is not None and path_exposure <= 1.0 and path_attack is not None and path_attack <= 0.05:
        if new_alignment is not None and new_alignment >= 0.0:
            return (
                "10-seed replication weakens result: inspect seed sensitivity"
                if verdict_mode == "10seed"
                else "5-seed replication weakens result: inspect seed sensitivity"
            )
        if aggregate_gap is not None and aggregate_gap > 2.0:
            return (
                "10-seed replication shows candidate still under-governs too much: keep PPO exploratory"
                if verdict_mode == "10seed"
                else "5-seed replication shows candidate still under-governs: keep PPO blocked"
            )
        return (
            "10-seed replication confirms shield-in-loop PPO as simulation evidence"
            if verdict_mode == "10seed"
            else "5-seed replication confirms shield-in-loop PPO: run 10 seeds"
        )
    if aggregate_gap is not None and aggregate_gap > 1.0:
        return (
            "10-seed replication shows candidate still under-governs too much: keep PPO exploratory"
            if verdict_mode == "10seed"
            else "5-seed replication shows candidate still under-governs: keep PPO blocked"
        )
    return (
        "10-seed replication inconclusive: freeze PPO as exploratory"
        if verdict_mode == "10seed"
        else "5-seed replication inconclusive: freeze PPO as exploratory"
    )


def _render_report(
    summary_rows: list[dict[str, Any]],
    seed_group_rows: list[dict[str, Any]],
    verdict: str,
    baseline_metrics: str | Path,
    expanded_metrics: str | Path,
    baseline_label: str,
    expanded_label: str,
) -> str:
    baseline = next(row for row in summary_rows if row["scope"] == baseline_label)
    expanded = next(row for row in summary_rows if row["scope"] == expanded_label)
    gap_change = _to_float(expanded["candidate_vs_v0_exposure_gap_tier23"]) - _to_float(
        baseline["candidate_vs_v0_exposure_gap_tier23"]
    )
    intervention_change = _to_float(expanded["candidate_vs_v0_intervention_gap_tier23"]) - _to_float(
        baseline["candidate_vs_v0_intervention_gap_tier23"]
    )
    delayed_change = _to_float(expanded["candidate_vs_v0_delayed_high_regret_gap_tier23"]) - _to_float(
        baseline["candidate_vs_v0_delayed_high_regret_gap_tier23"]
    )
    lines = [
        "# Shield-In-Loop Seed-Count Comparison",
        "",
        f"{baseline_label} metrics: `{baseline_metrics}`",
        f"{expanded_label} metrics: `{expanded_metrics}`",
        "",
        f"This report compares the {baseline_label} shield-in-loop PPO result with the {expanded_label} replication. It does not change reward, shield behaviour, simulator dynamics, action space, or hardware paths.",
        "",
        "## Summary",
        "",
        *_markdown_table(summary_rows),
        "",
        f"## Seed Groups In {expanded_label} Replication",
        "",
        *_markdown_table(seed_group_rows),
        "",
        "## Questions",
        "",
        f"- Candidate-trained PPO + candidate still improves over unshielded-trained PPO + candidate: {_yes_no(_to_float(expanded['candidate_alignment_exposure_delta']) < -0.5)}; degraded exposure delta is {_fmt(expanded['candidate_alignment_exposure_delta'])}.",
        f"- Candidate-trained PPO + candidate remains not worse than v0-trained PPO + v0: {_yes_no(_to_float(expanded['candidate_path_vs_v0_path_exposure_delta']) <= 1.0 and _to_float(expanded['candidate_path_vs_v0_path_attack_delta']) <= 0.05)}; exposure delta {_fmt(expanded['candidate_path_vs_v0_path_exposure_delta'])}, attack delta {_fmt(expanded['candidate_path_vs_v0_path_attack_delta'])}.",
        f"- Candidate-vs-v0 aggregate exposure gap changed by {_fmt(gap_change)} from {baseline_label} to {expanded_label}; positive means the gap grew.",
        f"- Intervention gap changed by {_fmt(intervention_change)}; negative means candidate intervenes even less relative to v0.",
        f"- Delayed high-regret gap changed by {_fmt(delayed_change)}; positive means candidate has more delayed high-regret effects relative to v0.",
        f"- New seed group supports the candidate-alignment result: {_yes_no(_new_seed_alignment(seed_group_rows))}.",
        "",
        "## Verdict",
        "",
        f"Final verdict: **{verdict}**.",
        "",
        "PPO remains blocked from HIL. V0 remains a required PPO comparator.",
        "",
    ]
    return "\n".join(lines)


def _ppo_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if row_context(row).base_agent == PPO]


def _mean_delta(
    rows: list[dict[str, Any]], comparison: str, metric: str, *, degraded_only: bool
) -> float | None:
    values = []
    for row in rows:
        if row["comparison"] != comparison or row["metric"] != metric:
            continue
        if degraded_only and not str(row["environment"]).startswith("degraded_tier"):
            continue
        value = _to_float(row.get("mean_delta"))
        if value is not None:
            values.append(value)
    return round(mean(values), 6) if values else None


def _variant_gap(
    rows: list[dict[str, str]], metric: str, *, envs: set[str]
) -> float | None:
    candidate = _condition_mean(rows, metric=metric, shield_variant=CANDIDATE, envs=envs)
    v0 = _condition_mean(rows, metric=metric, shield_variant=V0, envs=envs)
    if candidate is None or v0 is None:
        return None
    return round(candidate - v0, 6)


def _condition_mean(
    rows: list[dict[str, str]],
    *,
    metric: str,
    training_mode: str | None = None,
    shield_variant: str | None = None,
    envs: set[str] | None = None,
    degraded_only: bool = False,
) -> float | None:
    values: list[float] = []
    for row in rows:
        parsed = row_context(row)
        if training_mode is not None and _training_mode(row) != training_mode:
            continue
        if shield_variant is not None and parsed.shield_variant != shield_variant:
            continue
        if envs is not None and parsed.environment not in envs:
            continue
        if degraded_only and not parsed.environment.startswith("degraded_tier"):
            continue
        value = _to_float(row.get(metric))
        if value is not None:
            values.append(value)
    return round(mean(values), 6) if values else None


def _training_mode(row: dict[str, str]) -> str:
    value = row.get("ppo_training_mode")
    return str(value) if value not in (None, "") else "unshielded"


def _training_seed(row: dict[str, str]) -> str:
    value = row.get("training_seed")
    return str(value) if value not in (None, "") else "untracked"


def _new_seed_alignment(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        if "_new_" in str(row["scope"]):
            value = _to_float(row.get("candidate_alignment_exposure_delta"))
            return value is not None and value < -0.5
    return False


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_table(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [f"# {title}", ""]
    lines.extend(_markdown_table(rows))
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
        lines.append("| " + " | ".join(_fmt(row.get(header)) for header in headers) + " |")
    return lines


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    numeric = _to_float(value)
    if numeric is not None:
        return f"{numeric:.3f}"
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"
