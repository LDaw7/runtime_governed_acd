"""Sanity auditing for MVP metric CSV files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ENVIRONMENT_NAMES = (
    "clean_simulation",
    "degraded_tier1",
    "degraded_tier2",
    "degraded_tier3",
)

BASE_AGENT_NAMES = (
    "shielded_risky_autonomous_stub",
    "risky_autonomous_stub",
    "heuristic_defender",
    "static_rules",
    "no_defence",
    "rl_stub",
    "heuristic",
)

PLACEHOLDER_METRIC_PREFIXES = ("transfer.",)
PLACEHOLDER_METRICS = {
    "hardware.measured_action_latency",
    "hardware.measured_action_latency_ms",
    "latency.cancelled_pending_actions",
}
METADATA_COLUMNS = {
    "run_id",
    "episode_id",
    "experiment",
    "condition",
    "environment",
    "environment_tier",
    "agent",
    "base_agent",
    "shielded",
    "shield_enabled",
    "shield_status",
    "shield_variant",
    "seed",
    "episode",
}


@dataclass(frozen=True, slots=True)
class ParsedRunId:
    run_id: str
    experiment: str
    environment: str
    agent: str
    base_agent: str
    shield_variant: str
    shield_status: str
    shield_enabled: bool
    seed: int | None
    episode: int | None


@dataclass(frozen=True, slots=True)
class SanityFinding:
    severity: str
    title: str
    detail: str
    expected_placeholder: bool = False

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "expected_placeholder": self.expected_placeholder,
        }


def read_metrics_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_run_id(run_id: str) -> ParsedRunId:
    """Parse current and MVP smoke-test run IDs.

    Expected shape:
    `<experiment>_<environment>_<agent>_<shield_status>_<seed>_<episode>_<hash>`.
    The parser is deliberately tolerant so old smoke-test logs continue to work.
    """

    parts = run_id.split("_")
    environment = "unknown"
    env_index = -1
    env_len = 0
    for candidate in ENVIRONMENT_NAMES:
        candidate_parts = candidate.split("_")
        for index in range(0, max(0, len(parts) - len(candidate_parts) + 1)):
            if parts[index : index + len(candidate_parts)] == candidate_parts:
                environment = candidate
                env_index = index
                env_len = len(candidate_parts)
                break
        if environment != "unknown":
            break

    experiment = "_".join(parts[:env_index]) if env_index > 0 else "unknown"
    tail = parts[env_index + env_len :] if env_index >= 0 else parts
    seed = _parse_int(tail[-3]) if len(tail) >= 4 else None
    episode = _parse_int(tail[-2]) if len(tail) >= 3 else None
    shield_status = tail[-4] if len(tail) >= 4 else "unknown"
    agent_and_variant = "_".join(tail[:-4]) if len(tail) >= 4 else "_".join(tail)
    agent, shield_variant = _split_agent_variant(agent_and_variant)
    shield_enabled = shield_status == "shielded" or agent.startswith("shielded_")
    base_agent = agent.removeprefix("shielded_")
    return ParsedRunId(
        run_id=run_id,
        experiment=experiment,
        environment=environment,
        agent=agent,
        base_agent=base_agent,
        shield_variant=shield_variant,
        shield_status="shielded" if shield_enabled else shield_status,
        shield_enabled=shield_enabled,
        seed=seed,
        episode=episode,
    )


def row_context(row: dict[str, Any]) -> ParsedRunId:
    """Return condition metadata, preferring explicit CSV columns over run_id parsing."""

    parsed = parse_run_id(str(row.get("run_id", "")))
    environment = _first_text(row, ("environment", "environment_tier", "condition")) or parsed.environment
    agent = _first_text(row, ("agent",)) or parsed.agent
    base_agent = _first_text(row, ("base_agent",)) or agent.removeprefix("shielded_")
    shield_variant = _first_text(row, ("shield_variant",)) or parsed.shield_variant
    shield_enabled = _parse_bool(row.get("shield_enabled"))
    if shield_enabled is None:
        shield_enabled = _parse_bool(row.get("shielded"))
    if shield_enabled is None:
        shield_enabled = parsed.shield_enabled
    shield_status = _first_text(row, ("shield_status",))
    if shield_status is None:
        shield_status = "shielded" if shield_enabled else parsed.shield_status
    seed = _parse_int(str(row.get("seed"))) if row.get("seed") not in (None, "") else parsed.seed
    episode = (
        _parse_int(str(row.get("episode"))) if row.get("episode") not in (None, "") else parsed.episode
    )
    return ParsedRunId(
        run_id=parsed.run_id,
        experiment=_first_text(row, ("experiment",)) or parsed.experiment,
        environment=environment,
        agent=agent,
        base_agent=base_agent,
        shield_variant=shield_variant,
        shield_status=shield_status,
        shield_enabled=shield_enabled,
        seed=seed,
        episode=episode,
    )


def audit_metrics_csv(
    metrics_csv: str | Path, output_dir: str | Path | None = None
) -> tuple[Path, Path, list[SanityFinding]]:
    source = Path(metrics_csv)
    rows = read_metrics_csv(source)
    target_dir = Path(output_dir) if output_dir is not None else source.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    summary_path = target_dir / "summary_by_condition.csv"
    report_path = target_dir / "sanity_report.md"

    summary_rows = summarise_by_condition(rows)
    write_summary(summary_rows, summary_path)
    findings = generate_findings(rows)
    write_report(rows, summary_rows, findings, report_path, source)
    return summary_path, report_path, findings


def summarise_by_condition(rows: list[dict[str, str]]) -> list[dict[str, str | float | int]]:
    numeric_columns = _numeric_columns(rows)
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        key = (
            parsed.environment,
            parsed.agent,
            parsed.base_agent,
            parsed.shield_variant,
            parsed.shield_status,
        )
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, str | float | int]] = []
    for (
        environment,
        agent,
        base_agent,
        shield_variant,
        shield_status,
    ), group_rows in sorted(grouped.items()):
        for metric in numeric_columns:
            values = [_to_float(row.get(metric)) for row in group_rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            summary_rows.append(
                {
                    "environment": environment,
                    "agent": agent,
                    "base_agent": base_agent,
                    "shield_variant": shield_variant,
                    "shield_status": shield_status,
                    "metric": metric,
                    "count": len(present),
                    "mean": round(mean(present), 6),
                    "std": round(pstdev(present), 6) if len(present) > 1 else 0.0,
                    "min": round(min(present), 6),
                    "max": round(max(present), 6),
                }
            )
    return summary_rows


def write_summary(rows: list[dict[str, str | float | int]], path: str | Path) -> None:
    fieldnames = [
        "environment",
        "agent",
        "base_agent",
        "shield_variant",
        "shield_status",
        "metric",
        "count",
        "mean",
        "std",
        "min",
        "max",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    findings: list[SanityFinding] = []
    numeric_columns = _numeric_columns(rows)
    column_values = {
        column: [_to_float(row.get(column)) for row in rows if _to_float(row.get(column)) is not None]
        for column in numeric_columns
    }

    for column, values in column_values.items():
        if values and all(value == 0.0 for value in values):
            expected = (
                column.startswith(PLACEHOLDER_METRIC_PREFIXES)
                or column.startswith("hitl.")
                or column in PLACEHOLDER_METRICS
            )
            findings.append(
                SanityFinding(
                    severity="info" if expected else "warning",
                    title=f"All-zero metric column: {column}",
                    detail="All parsed values are zero. Confirm this is expected for the MVP condition.",
                    expected_placeholder=expected,
                )
            )

    all_columns = list(rows[0].keys()) if rows else []
    transfer_columns = [column for column in all_columns if column.startswith("transfer.")]
    if transfer_columns and all(_column_zero_or_empty(rows, column) for column in transfer_columns):
        findings.append(
            SanityFinding(
                severity="info",
                title="Transfer metrics are unavailable in single-run rows",
                detail=(
                    "Transfer and prediction-error metrics require matched cross-condition "
                    "comparisons or HIL references. They should be blank or explicitly reported "
                    "as unavailable in single-run metrics."
                ),
                expected_placeholder=True,
            )
        )

    hitl_columns = [column for column in all_columns if column.startswith("hitl.")]
    if hitl_columns and all(_column_zero_or_empty(rows, column) for column in hitl_columns):
        findings.append(
            SanityFinding(
                severity="info",
                title="HiTL metrics are all zero",
                detail="Expected for the default MVP matrix because synthetic HiTL is disabled.",
                expected_placeholder=True,
            )
        )

    for legacy_column in ("hardware.measured_action_latency", "hardware.measured_action_latency_ms"):
        values = column_values.get(legacy_column, [])
        if any(value > 0.0 for value in values):
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="Hardware latency populated in non-HIL results",
                    detail=(
                        f"{legacy_column} contains positive values. Desktop degraded simulation "
                        "latency should be reported as simulated latency, not measured hardware latency."
                    ),
                )
            )

    dwell_values = column_values.get("security.attack_dwell_time", [])
    containment_values = column_values.get("security.containment_time", [])
    if len(dwell_values) > 1 and len(containment_values) > 1:
        dwell_spread = max(dwell_values) - min(dwell_values)
        containment_spread = max(containment_values) - min(containment_values)
        if dwell_spread <= 5.0 and containment_spread >= 20.0:
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="Attack dwell time nearly constant while containment time varies",
                    detail=(
                        "This is expected if dwell time means total attack-active window, but it "
                        "should not be interpreted as time-to-containment."
                    ),
                )
            )

    grouped = _group_rows(rows)
    for key, group_rows in grouped.items():
        shield_rate = _mean_metric(group_rows, "safety.shield_intervention_rate")
        attack_success = _mean_metric(group_rows, "security.attack_success_rate")
        if shield_rate is not None and attack_success is not None and shield_rate > 0.35 and attack_success > 0.50:
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="High shield intervention rate with high attack success",
                    detail=f"{key} has mean shield intervention {shield_rate:.3f} and attack success {attack_success:.3f}.",
                )
            )

    if _has_shielded_name_pairs(rows):
        findings.append(
            SanityFinding(
                severity="warning",
                title="Shielded condition encoded in agent name",
                detail=(
                    "Existing MVP run IDs include shielded_risky_autonomous_stub. Reports should "
                    "normalise this to base_agent=risky_autonomous_stub plus shield_status=shielded."
                ),
            )
        )

    findings.extend(_degradation_findings(rows))

    false_isolation_values = column_values.get("safety.false_isolation_rate", [])
    if false_isolation_values and max(false_isolation_values) <= 0.01:
        findings.append(
            SanityFinding(
                severity="warning",
                title="False isolation is always near zero",
                detail="Confirm whether the stub and alert model produce enough false-positive pressure for shield evaluation.",
            )
        )

    findings.extend(_safe_mode_findings(rows))
    findings.extend(_delayed_action_findings(rows))
    findings.extend(_seed_count_findings(rows))
    findings.extend(_ablation_layer_findings(rows))
    return findings


def write_report(
    rows: list[dict[str, str]],
    summary_rows: list[dict[str, str | float | int]],
    findings: list[SanityFinding],
    path: str | Path,
    source: Path,
) -> None:
    expected = [finding for finding in findings if finding.expected_placeholder]
    investigate = [finding for finding in findings if not finding.expected_placeholder]
    lines = [
        "# MVP Sanity Report",
        "",
        f"Source metrics: `{source}`",
        f"Rows analysed: {len(rows)}",
        f"Condition summary rows: {len(summary_rows)}",
        "",
        "## Expected MVP Placeholders",
        "",
    ]
    if expected:
        for finding in expected:
            lines.append(f"- **{finding.title}** ({finding.severity}): {finding.detail}")
    else:
        lines.append("- None detected.")

    lines.extend(["", "## Findings Needing Investigation", ""])
    if investigate:
        for finding in investigate:
            lines.append(f"- **{finding.title}** ({finding.severity}): {finding.detail}")
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This report is a sanity audit, not evidence of research validity.",
            "- Transfer claims require cross-condition comparisons and later HIL references.",
            "- Hardware latency values from desktop degraded simulation are simulated latency only.",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _numeric_columns(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    columns: list[str] = []
    for column in rows[0]:
        if column in METADATA_COLUMNS:
            continue
        if any(_to_float(row.get(column)) is not None for row in rows):
            columns.append(column)
    return columns


def _to_float(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def _first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _split_agent_variant(agent_and_variant: str) -> tuple[str, str]:
    if not agent_and_variant:
        return "unknown", "default"
    parts = agent_and_variant.split("_")
    for candidate in sorted(BASE_AGENT_NAMES, key=len, reverse=True):
        candidate_parts = candidate.split("_")
        if parts[: len(candidate_parts)] == candidate_parts:
            variant_parts = parts[len(candidate_parts) :]
            return candidate, "_".join(variant_parts) if variant_parts else "default"
    return agent_and_variant, "default"


def _column_zero_or_empty(rows: list[dict[str, str]], column: str) -> bool:
    values = [_to_float(row.get(column)) for row in rows]
    present = [value for value in values if value is not None]
    return not present or all(value == 0.0 for value in present)


def _group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        parsed = row_context(row)
        key = (parsed.environment, parsed.base_agent, parsed.shield_status)
        grouped.setdefault(key, []).append(row)
    return grouped


def _mean_metric(rows: list[dict[str, str]], metric: str) -> float | None:
    values = [_to_float(row.get(metric)) for row in rows]
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def _has_shielded_name_pairs(rows: list[dict[str, str]]) -> bool:
    for row in rows:
        parsed = row_context(row)
        if parsed.agent.startswith("shielded_"):
            return True
    return False


def _degradation_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    findings: list[SanityFinding] = []
    key_metrics = (
        "security.attack_success_rate",
        "security.containment_time",
        "availability.service_availability_loss",
        "safety.shield_intervention_rate",
    )
    grouped = _group_rows(rows)
    by_policy: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
    for (environment, base_agent, shield_status), group_rows in grouped.items():
        by_policy.setdefault((base_agent, shield_status), {})[environment] = group_rows

    for (base_agent, shield_status), env_map in by_policy.items():
        if "clean_simulation" not in env_map:
            continue
        for metric in key_metrics:
            means = {
                env: _mean_metric(group_rows, metric)
                for env, group_rows in env_map.items()
                if _mean_metric(group_rows, metric) is not None
            }
            if len(means) >= 3 and max(means.values()) - min(means.values()) <= 1e-9:
                findings.append(
                    SanityFinding(
                        severity="warning",
                        title="Degraded tiers do not change a key metric",
                        detail=f"{base_agent}/{shield_status}: {metric} is unchanged across available tiers.",
                    )
                )
        clean_attack = _mean_metric(env_map["clean_simulation"], "security.attack_success_rate")
        clean_avail = _mean_metric(
            env_map["clean_simulation"], "availability.service_availability_loss"
        )
        for env in ("degraded_tier1", "degraded_tier2", "degraded_tier3"):
            if env not in env_map:
                continue
            attack = _mean_metric(env_map[env], "security.attack_success_rate")
            avail = _mean_metric(env_map[env], "availability.service_availability_loss")
            if clean_attack is not None and attack is not None and attack + 1e-9 < clean_attack:
                findings.append(
                    SanityFinding(
                        severity="warning",
                        title="Degradation improves attack success unexpectedly",
                        detail=f"{base_agent}/{shield_status}: {env} attack success {attack:.3f} is below clean {clean_attack:.3f}.",
                    )
                )
            if clean_avail is not None and avail is not None and avail + 1e-9 < clean_avail:
                findings.append(
                    SanityFinding(
                        severity="warning",
                        title="Degradation improves availability unexpectedly",
                        detail=f"{base_agent}/{shield_status}: {env} availability loss {avail:.3f} is below clean {clean_avail:.3f}.",
                    )
                )
    return findings


def _safe_mode_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    findings: list[SanityFinding] = []
    grouped = _group_rows(rows)
    by_policy: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
    for (environment, base_agent, shield_status), group_rows in grouped.items():
        by_policy.setdefault((base_agent, shield_status), {})[environment] = group_rows
    for (base_agent, shield_status), env_map in by_policy.items():
        clean = _mean_metric(env_map.get("clean_simulation", []), "safety.safe_mode_count")
        tier3 = _mean_metric(env_map.get("degraded_tier3", []), "safety.safe_mode_count")
        if clean is not None and tier3 is not None and tier3 >= clean + 2.0:
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="Safe mode rises sharply under degraded tier 3",
                    detail=f"{base_agent}/{shield_status}: clean {clean:.3f}, tier3 {tier3:.3f}.",
                )
            )
    for (environment, base_agent, shield_status), group_rows in grouped.items():
        redundancy = _mean_metric(group_rows, "safety.safe_mode_redundancy_rate")
        already_active = _mean_metric(group_rows, "safety.safe_mode_already_active_count")
        if (
            redundancy is not None
            and already_active is not None
            and redundancy >= 0.50
            and already_active >= 1.0
        ):
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="High repeated SAFE_MODE rate",
                    detail=(
                        f"{environment}/{base_agent}/{shield_status}: mean redundancy "
                        f"{redundancy:.3f}, already-active count {already_active:.3f}."
                    ),
                )
            )
    return findings


def _delayed_action_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    findings: list[SanityFinding] = []
    for (environment, base_agent, shield_status), group_rows in _group_rows(rows).items():
        delayed_high_regret = _mean_metric(group_rows, "latency.delayed_high_regret_effects")
        previously_allowed = _mean_metric(
            group_rows, "latency.previously_allowed_delayed_effects"
        )
        if delayed_high_regret is not None and delayed_high_regret >= 1.0:
            findings.append(
                SanityFinding(
                    severity="info",
                    title="Delayed high-regret effects observed",
                    detail=(
                        f"{environment}/{base_agent}/{shield_status}: mean delayed "
                        f"high-regret effects {delayed_high_regret:.3f}."
                    ),
                )
            )
        if previously_allowed is not None and previously_allowed >= 1.0:
            findings.append(
                SanityFinding(
                    severity="info",
                    title="Previously allowed delayed effects observed",
                    detail=(
                        f"{environment}/{base_agent}/{shield_status}: mean previously "
                        f"allowed delayed effects {previously_allowed:.3f}."
                    ),
                )
            )
    return findings


def _seed_count_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    findings: list[SanityFinding] = []
    grouped: dict[tuple[str, str, str, str], set[int | None]] = {}
    for row in rows:
        parsed = row_context(row)
        key = (
            parsed.environment,
            parsed.base_agent,
            parsed.shield_variant,
            parsed.shield_status,
        )
        grouped.setdefault(key, set()).add(parsed.seed)
    for key, seeds in sorted(grouped.items()):
        concrete = {seed for seed in seeds if seed is not None}
        if 0 < len(concrete) < 10:
            findings.append(
                SanityFinding(
                    severity="warning",
                    title="Insufficient seed count for evidence",
                    detail=f"{key} has {len(concrete)} seed(s); smoke runs are useful but not research-valid.",
                )
            )
    return findings


def _ablation_layer_findings(rows: list[dict[str, str]]) -> list[SanityFinding]:
    order = (
        "no_shield",
        "legality_only",
        "legality_cooldown_budget",
        "legality_cooldown_budget_anti_oscillation",
        "legality_cooldown_budget_anti_oscillation_risk_gate",
        "full_witness_quorum",
        "full_hitl_disabled",
    )
    grouped: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
    for row in rows:
        parsed = row_context(row)
        if parsed.shield_variant not in order:
            continue
        grouped.setdefault((parsed.environment, parsed.base_agent), {}).setdefault(
            parsed.shield_variant, []
        ).append(row)

    findings: list[SanityFinding] = []
    for (environment, base_agent), variant_map in grouped.items():
        for previous, current in zip(order, order[1:]):
            if previous not in variant_map or current not in variant_map:
                continue
            previous_attack = _mean_metric(
                variant_map[previous], "security.attack_success_rate"
            )
            current_attack = _mean_metric(
                variant_map[current], "security.attack_success_rate"
            )
            if (
                previous_attack is not None
                and current_attack is not None
                and current_attack > previous_attack + 0.10
            ):
                findings.append(
                    SanityFinding(
                        severity="warning",
                        title="Shield layer worsens attack success",
                        detail=(
                            f"{environment}/{base_agent}: {previous} attack success "
                            f"{previous_attack:.3f}, {current} {current_attack:.3f}."
                        ),
                    )
                )
    return findings
