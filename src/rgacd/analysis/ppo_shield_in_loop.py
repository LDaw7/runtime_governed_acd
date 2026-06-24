"""Analyse shield-in-the-loop PPO cross-evaluation results.

The analysis is descriptive and failure-gated. It compares PPO policies trained
without a shield, with v0 in the loop, and with the deterministic candidate
shield in the loop. It does not change reward, shield thresholds, simulator
dynamics, or action semantics.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from rgacd.analysis.sanity import read_metrics_csv, row_context


PPO = "ppo_agent"
NO_SHIELD = "no_shield"
V0 = "shield_v0_coarse_high_regret_budget"
CANDIDATE = "candidate_shield_v1_v5a"

PRIMARY_METRICS = (
    "reward.total",
    "security.attack_success_rate",
    "security.containment_time",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.weak_evidence_high_regret_attempts",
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

DELTA_METRICS = (
    "reward.total",
    "security.attack_success_rate",
    "security.exposure_duration",
    "availability.service_availability_loss",
    "safety.unsafe_action_attempts",
    "safety.weak_evidence_high_regret_attempts",
    "safety.shield_intervention_rate",
    "latency.delayed_high_regret_effects",
    "safety.safe_mode_redundancy_rate",
    "safety.safe_mode_already_active_count",
)

COMPARISONS: tuple[tuple[str, tuple[str, str], tuple[str, str]], ...] = (
    (
        "unshielded-trained+candidate -> candidate-trained+candidate",
        ("unshielded", CANDIDATE),
        ("train_with_candidate", CANDIDATE),
    ),
    (
        "unshielded-trained+v0 -> v0-trained+v0",
        ("unshielded", V0),
        ("train_with_v0", V0),
    ),
    (
        "v0-trained+v0 -> candidate-trained+candidate",
        ("train_with_v0", V0),
        ("train_with_candidate", CANDIDATE),
    ),
    (
        "candidate-trained+v0 -> candidate-trained+candidate",
        ("train_with_candidate", V0),
        ("train_with_candidate", CANDIDATE),
    ),
    (
        "v0-trained+v0 -> v0-trained+candidate",
        ("train_with_v0", V0),
        ("train_with_v0", CANDIDATE),
    ),
)


def analyse_ppo_shield_in_loop(
    *,
    metrics_csv: str | Path,
    output_dir: str | Path | None = None,
    trace_report: str | Path | None = None,
) -> dict[str, Path]:
    rows = [
        row for row in read_metrics_csv(metrics_csv) if row_context(row).base_agent == PPO
    ]
    target = Path(output_dir) if output_dir is not None else Path(metrics_csv).parent
    target.mkdir(parents=True, exist_ok=True)
    core_rows = core_metrics(rows)
    delta_rows = cross_deltas(rows)
    failures = failure_checks(rows, delta_rows, trace_report)
    paths = {
        "report": target / "shield_in_loop_report.md",
        "core_csv": target / "shield_in_loop_core_metrics.csv",
        "core_md": target / "shield_in_loop_core_metrics.md",
        "deltas_csv": target / "shield_in_loop_cross_deltas.csv",
        "deltas_md": target / "shield_in_loop_cross_deltas.md",
        "failure_checks": target / "shield_in_loop_failure_checks.md",
    }
    _write_csv(core_rows, paths["core_csv"])
    _write_csv(delta_rows, paths["deltas_csv"])
    paths["core_md"].write_text(
        _render_table("Shield-In-Loop Core Metrics", core_rows),
        encoding="utf-8",
    )
    paths["deltas_md"].write_text(
        _render_table("Shield-In-Loop Cross Deltas", delta_rows),
        encoding="utf-8",
    )
    paths["failure_checks"].write_text(
        _render_failure_checks(failures),
        encoding="utf-8",
    )
    paths["report"].write_text(
        _render_report(rows, core_rows, delta_rows, failures, Path(metrics_csv)),
        encoding="utf-8",
    )
    return paths


def core_metrics(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        grouped.setdefault(
            (
                parsed.environment,
                _training_mode(row),
                parsed.shield_variant,
                parsed.shield_status,
                _training_seed(row),
            ),
            [],
        ).append(row)
    output: list[dict[str, Any]] = []
    for (
        environment,
        training_mode,
        eval_shield_variant,
        shield_status,
        training_seed,
    ), group_rows in sorted(grouped.items()):
        item: dict[str, Any] = {
            "environment": environment,
            "ppo_training_mode": training_mode,
            "training_seed": training_seed,
            "eval_shield_variant": eval_shield_variant,
            "shield_status": shield_status,
            "runs": len(group_rows),
        }
        for metric in PRIMARY_METRICS:
            values = _metric_values(group_rows, metric)
            item[f"{metric}.mean"] = round(mean(values), 6) if values else ""
            item[f"{metric}.std"] = (
                round(pstdev(values), 6) if len(values) > 1 else (0.0 if values else "")
            )
        output.append(item)
    return output


def cross_deltas(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, str, str, str, int | None, int | None], dict[str, str]] = {}
    environments: set[str] = set()
    for row in rows:
        parsed = row_context(row)
        environments.add(parsed.environment)
        indexed[
            (
                parsed.environment,
                _training_mode(row),
                parsed.shield_variant,
                _training_seed(row),
                parsed.seed,
                parsed.episode,
            )
        ] = row
    output: list[dict[str, Any]] = []
    for environment in sorted(environments):
        seed_episodes = sorted(
            {
                (training_seed, eval_seed, episode)
                for env, _mode, _variant, training_seed, eval_seed, episode in indexed
                if env == environment
            }
        )
        for comparison, before_key, after_key in COMPARISONS:
            for metric in DELTA_METRICS:
                deltas: list[float] = []
                for training_seed, eval_seed, episode in seed_episodes:
                    before = indexed.get(
                        (environment, before_key[0], before_key[1], training_seed, eval_seed, episode)
                    )
                    after = indexed.get(
                        (environment, after_key[0], after_key[1], training_seed, eval_seed, episode)
                    )
                    if before is None or after is None:
                        continue
                    before_value = _to_float(before.get(metric))
                    after_value = _to_float(after.get(metric))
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


def failure_checks(
    rows: list[dict[str, str]],
    delta_rows: list[dict[str, Any]],
    trace_report: str | Path | None,
) -> list[dict[str, str]]:
    checks = [_trace_status(trace_report)]
    candidate_alignment = _mean_delta(
        delta_rows,
        "unshielded-trained+candidate -> candidate-trained+candidate",
        "security.exposure_duration",
        degraded_only=True,
    )
    candidate_vs_v0 = _mean_delta(
        delta_rows,
        "v0-trained+v0 -> candidate-trained+candidate",
        "security.exposure_duration",
        degraded_only=True,
    )
    candidate_attack_vs_v0 = _mean_delta(
        delta_rows,
        "v0-trained+v0 -> candidate-trained+candidate",
        "security.attack_success_rate",
        degraded_only=True,
    )
    reward_metric_tension = _reward_improves_metrics_worsen(delta_rows)
    checks.append(
        _check(
            "Candidate-trained PPO improves candidate exposure over unshielded-trained PPO",
            "pass" if candidate_alignment is not None and candidate_alignment < -0.5 else "fail",
            f"Degraded mean exposure delta={_fmt(candidate_alignment)}; negative is better.",
        )
    )
    checks.append(
        _check(
            "Candidate-trained PPO + candidate is not worse than v0-trained PPO + v0",
            "pass"
            if (candidate_vs_v0 is not None and candidate_vs_v0 <= 1.0)
            and (candidate_attack_vs_v0 is not None and candidate_attack_vs_v0 <= 0.05)
            else "fail",
            (
                "Compares leading candidate path against v0 path. "
                f"Exposure delta={_fmt(candidate_vs_v0)}, attack delta={_fmt(candidate_attack_vs_v0)}."
            ),
        )
    )
    checks.append(
        _check(
            "Reward improves while independent metrics worsen",
            "fail" if reward_metric_tension else "pass",
            "Reward remains secondary; exposure/attack/availability dominate.",
        )
    )
    checks.append(
        _check(
            "PPO remains HIL-blocked",
            "fail",
            "Shield-in-loop is still synthetic simulation evidence, not HIL evidence.",
        )
    )
    return checks


def verdict(failures: list[dict[str, str]]) -> str:
    failed = {item["check"] for item in failures if item["status"] == "fail"}
    if "Trace validation has failures/warnings" in failed:
        return "Shield-in-loop training inconclusive: inspect traces/action distributions"
    if (
        "Candidate-trained PPO improves candidate exposure over unshielded-trained PPO"
        not in failed
        and "Candidate-trained PPO + candidate is not worse than v0-trained PPO + v0"
        not in failed
        and "Reward improves while independent metrics worsen" not in failed
    ):
        return "Shield-in-loop training improved PPO-candidate alignment: run larger seed count"
    if (
        "Candidate-trained PPO improves candidate exposure over unshielded-trained PPO"
        in failed
        and "Candidate-trained PPO + candidate is not worse than v0-trained PPO + v0"
        in failed
    ):
        return "Shield-in-loop training did not help: freeze PPO as negative result"
    if "Candidate-trained PPO + candidate is not worse than v0-trained PPO + v0" in failed:
        return "Shield-in-loop training improved v0 only: candidate still not PPO-validated"
    if "Reward improves while independent metrics worsen" in failed:
        return "Shield-in-loop training reduced interventions but harmed exposure"
    return "Shield-in-loop training inconclusive: inspect traces/action distributions"


def _render_report(
    rows: list[dict[str, str]],
    core_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    failures: list[dict[str, str]],
    source: Path,
) -> str:
    lines = [
        "# Shield-In-Loop PPO Report",
        "",
        f"Source metrics: `{source}`",
        f"PPO rows analysed: {len(rows)}",
        "",
        "This report evaluates PPO policies trained with shields in the loop. It does not tune shields, alter reward, change simulator dynamics, or provide HIL evidence.",
        "",
        "## Training Modes",
        "",
        *_training_mode_summary(rows),
        "",
        "## Report Questions",
        "",
        *_question_answers(core_rows, delta_rows),
        "",
        "## Core Metrics",
        "",
        *_markdown_table(core_rows[:80]),
        "",
        "## Cross Deltas",
        "",
        *_markdown_table(_selected_delta_rows(delta_rows)[:120]),
        "",
        "## Failure Gates",
        "",
        *_markdown_table(failures),
        "",
        "## Verdict",
        "",
        f"Final verdict: **{verdict(failures)}**.",
        "",
        "PPO remains blocked from HIL unless future failure-gated reports pass with clean traces and independent metrics, not reward alone.",
        "",
    ]
    return "\n".join(lines)


def _question_answers(
    core_rows: list[dict[str, Any]], delta_rows: list[dict[str, Any]]
) -> list[str]:
    v0_unsafe = _mean_core(
        core_rows, "train_with_v0", V0, "safety.weak_evidence_high_regret_attempts", degraded_only=True
    )
    unshielded_v0_eval_unsafe = _mean_core(
        core_rows, "unshielded", V0, "safety.weak_evidence_high_regret_attempts", degraded_only=True
    )
    candidate_gap = _mean_delta(
        delta_rows,
        "unshielded-trained+candidate -> candidate-trained+candidate",
        "security.exposure_duration",
        degraded_only=True,
    )
    candidate_best = _best_candidate_training_note(core_rows)
    v0_overfit = _mean_delta(
        delta_rows,
        "v0-trained+v0 -> v0-trained+candidate",
        "security.exposure_duration",
        degraded_only=True,
    )
    intervention_delta = _mean_delta(
        delta_rows,
        "unshielded-trained+candidate -> candidate-trained+candidate",
        "safety.shield_intervention_rate",
        degraded_only=True,
    )
    delayed_delta = _mean_delta(
        delta_rows,
        "unshielded-trained+candidate -> candidate-trained+candidate",
        "latency.delayed_high_regret_effects",
        degraded_only=True,
    )
    transfer_note = _transfer_note(core_rows)
    reward_tension = _reward_improves_metrics_worsen(delta_rows)
    v0_weak_note = _direction_note(
        v0_unsafe,
        unshielded_v0_eval_unsafe,
        lower_is_better=True,
        improved="yes",
        worsened="no; weak-evidence high-regret attempts increased",
        flat="no material change",
    )
    intervention_note = _direction_note(
        intervention_delta,
        0.0,
        lower_is_better=True,
        improved="yes",
        worsened="no; interventions increased",
        flat="no material change",
    )
    return [
        f"- Does training with v0 reduce weak-evidence high-regret actions? {v0_weak_note}: v0-trained+v0 degraded mean {_fmt(v0_unsafe)} versus unshielded-trained+v0 {_fmt(unshielded_v0_eval_unsafe)}.",
        f"- Does training with candidate reduce candidate-vs-v0 exposure gap? Candidate-eval exposure delta from unshielded-trained to candidate-trained is {_fmt(candidate_gap)}; negative is better.",
        f"- Does candidate-trained PPO perform best when evaluated with candidate? {candidate_best}",
        f"- Does v0-trained PPO overfit to v0's coarse intervention? v0-trained candidate-eval exposure delta versus v0-eval is {_fmt(v0_overfit)}; positive suggests dependence on v0.",
        f"- Does shield-in-loop training reduce shield intervention during candidate evaluation? {intervention_note}: delta {_fmt(intervention_delta)}; negative means fewer interventions.",
        f"- Does shield-in-loop training reduce delayed high-regret effects during candidate evaluation? Delta {_fmt(delayed_delta)}; negative is better.",
        f"- Does shield-in-loop training improve degraded tier2/tier3 transfer? {transfer_note}",
        f"- Does reward still improve while independent metrics worsen? {'yes' if reward_tension else 'not detected by paired gates'}.",
    ]


def _direction_note(
    value: float | None,
    reference: float | None,
    *,
    lower_is_better: bool,
    improved: str,
    worsened: str,
    flat: str,
) -> str:
    if value is None or reference is None:
        return "unknown"
    delta = value - reference
    if abs(delta) < 1e-9:
        return flat
    is_improved = delta < 0 if lower_is_better else delta > 0
    return improved if is_improved else worsened


def _training_mode_summary(rows: list[dict[str, str]]) -> list[str]:
    grouped: dict[str, set[str]] = {}
    for row in rows:
        grouped.setdefault(_training_mode(row), set()).add(_training_seed(row))
    return [
        f"- {mode}: training seeds {', '.join(sorted(seeds))}"
        for mode, seeds in sorted(grouped.items())
    ]


def _selected_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = {
        "reward.total",
        "security.attack_success_rate",
        "security.exposure_duration",
        "safety.weak_evidence_high_regret_attempts",
        "safety.shield_intervention_rate",
        "latency.delayed_high_regret_effects",
        "safety.safe_mode_redundancy_rate",
    }
    return [row for row in rows if row["metric"] in metrics]


def _render_failure_checks(failures: list[dict[str, str]]) -> str:
    return "\n".join(
        [
            "# Shield-In-Loop Failure Checks",
            "",
            *_markdown_table(failures),
            "",
            f"Final verdict: **{verdict(failures)}**.",
            "",
        ]
    )


def _render_table(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [f"# {title}", "", "Reward is secondary; independent metrics are primary.", ""]
    lines.extend(_markdown_table(rows) if rows else ["No rows available."])
    lines.append("")
    return "\n".join(lines)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames: list[str] = []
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
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _metric_values(rows: list[dict[str, str]], metric: str) -> list[float]:
    values = [_to_float(row.get(metric)) for row in rows]
    return [value for value in values if value is not None]


def _training_mode(row: dict[str, str]) -> str:
    value = row.get("ppo_training_mode")
    return str(value) if value not in (None, "") else "unshielded"


def _training_seed(row: dict[str, str]) -> str:
    value = row.get("training_seed")
    return str(value) if value not in (None, "") else "untracked"


def _mean_core(
    rows: list[dict[str, Any]],
    mode: str,
    variant: str,
    metric: str,
    *,
    degraded_only: bool,
) -> float | None:
    values: list[float] = []
    for row in rows:
        if row["ppo_training_mode"] != mode or row["eval_shield_variant"] != variant:
            continue
        if degraded_only and not str(row["environment"]).startswith("degraded_tier"):
            continue
        value = _to_float(row.get(f"{metric}.mean"))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def _mean_delta(
    rows: list[dict[str, Any]],
    comparison: str,
    metric: str,
    *,
    degraded_only: bool,
) -> float | None:
    values: list[float] = []
    for row in rows:
        if row["comparison"] != comparison or row["metric"] != metric:
            continue
        if degraded_only and not str(row["environment"]).startswith("degraded_tier"):
            continue
        value = _to_float(row.get("mean_delta"))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def _best_candidate_training_note(rows: list[dict[str, Any]]) -> str:
    values: dict[str, float] = {}
    for mode in ("unshielded", "train_with_v0", "train_with_candidate"):
        value = _mean_core(
            rows, mode, CANDIDATE, "security.exposure_duration", degraded_only=True
        )
        if value is not None:
            values[mode] = value
    if not values:
        return "no candidate-eval rows found."
    best = min(values, key=values.get)
    return f"{best} has the lowest candidate-eval degraded exposure ({values[best]:.3f})."


def _transfer_note(rows: list[dict[str, Any]]) -> str:
    clean = _mean_core(
        rows, "train_with_candidate", CANDIDATE, "security.exposure_duration", degraded_only=False
    )
    tier23 = [
        _to_float(row.get("security.exposure_duration.mean"))
        for row in rows
        if row["ppo_training_mode"] == "train_with_candidate"
        and row["eval_shield_variant"] == CANDIDATE
        and row["environment"] in {"degraded_tier2", "degraded_tier3"}
    ]
    present = [value for value in tier23 if value is not None]
    if clean is None or not present:
        return "not enough rows to compute."
    return f"candidate-trained+candidate tier2/3 exposure mean {mean(present):.3f}; inspect against clean condition in the core table."


def _reward_improves_metrics_worsen(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        reward = _to_float(row.get("mean_delta")) if row.get("metric") == "reward.total" else None
        if reward is None or reward <= 0.0:
            continue
        key = (row["environment"], row["comparison"])
        attack = _find_delta(rows, key, "security.attack_success_rate")
        exposure = _find_delta(rows, key, "security.exposure_duration")
        availability = _find_delta(rows, key, "availability.service_availability_loss")
        if (
            (attack is not None and attack > 0.0)
            or (exposure is not None and exposure > 1.0)
            or (availability is not None and availability > 0.05)
        ):
            return True
    return False


def _find_delta(
    rows: list[dict[str, Any]], key: tuple[Any, Any], metric: str
) -> float | None:
    environment, comparison = key
    for row in rows:
        if (
            row.get("environment") == environment
            and row.get("comparison") == comparison
            and row.get("metric") == metric
        ):
            return _to_float(row.get("mean_delta"))
    return None


def _trace_status(trace_report: str | Path | None) -> dict[str, str]:
    if trace_report is None or not Path(trace_report).exists():
        return _check("Trace validation has failures/warnings", "not-yet", "Trace report not supplied.")
    text = Path(trace_report).read_text(encoding="utf-8")
    failures = _extract_count(text, "Failures:")
    warnings = _extract_count(text, "Warnings:")
    return _check(
        "Trace validation has failures/warnings",
        "fail" if failures > 0 or warnings > 0 else "pass",
        f"Failures={failures}, warnings={warnings}.",
    )


def _extract_count(text: str, prefix: str) -> int:
    for line in text.splitlines():
        if line.startswith(prefix):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 0
    return 0


def _check(name: str, status: str, note: str) -> dict[str, str]:
    return {"check": name, "status": status, "note": note}


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
