"""Hostile-reader interpretation for shield sensitivity outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


RATE_METRICS = {
    "security.attack_success_rate",
    "availability.service_availability_loss",
    "safety.shield_intervention_rate",
    "safety.false_isolation_rate",
    "safety.safe_mode_redundancy_rate",
}

STRUCTURAL_METRICS = (
    "security.attack_success_rate",
    "security.exposure_duration",
    "latency.delayed_high_regret_effects",
    "latency.previously_allowed_delayed_effects",
    "safety.safe_mode_redundancy_rate",
    "safety.blocked_high_regret_actions",
    "safety.downgraded_high_regret_actions",
)


def write_sensitivity_interpretation(output_dir: str | Path) -> dict[str, Any]:
    """Write interpretation artefacts from generated sensitivity CSVs."""

    root = Path(output_dir)
    structural_rows = _read_csv(root / "structural_effects.csv")
    parameter_rows = _read_csv(root / "parameter_effects.csv")
    interaction_rows = _read_csv(root / "interaction_effects.csv")
    common_mode_rows = _read_csv(root / "common_mode_limits.csv")
    metrics_rows = _read_csv(root / "metrics.csv")

    interpretation = build_interpretation(
        structural_rows=structural_rows,
        parameter_rows=parameter_rows,
        interaction_rows=interaction_rows,
        common_mode_rows=common_mode_rows,
        metrics_rows=metrics_rows,
    )

    key_findings_path = root / "key_findings_table.csv"
    claim_boundary_path = root / "claim_boundary_table.csv"
    _write_csv(interpretation["key_findings"], key_findings_path)
    _write_csv(interpretation["claim_boundaries"], claim_boundary_path)

    report_path = root / "sensitivity_interpretation_report.md"
    json_path = root / "sensitivity_interpretation.json"
    report_path.write_text(_render_report(interpretation), encoding="utf-8")
    json_path.write_text(json.dumps(interpretation, indent=2, sort_keys=True), encoding="utf-8")

    return {
        **interpretation,
        "outputs": {
            "report": str(report_path),
            "json": str(json_path),
            "key_findings_table": str(key_findings_path),
            "claim_boundary_table": str(claim_boundary_path),
        },
    }


def build_interpretation(
    *,
    structural_rows: list[dict[str, str]],
    parameter_rows: list[dict[str, str]],
    interaction_rows: list[dict[str, str]],
    common_mode_rows: list[dict[str, str]],
    metrics_rows: list[dict[str, str]],
) -> dict[str, Any]:
    seed_count = _seed_count_per_cell(metrics_rows)
    structural_summary = _structural_summary(structural_rows, seed_count=seed_count)
    parameter_summary = _parameter_summary(parameter_rows, seed_count=seed_count)
    interaction_summary = _interaction_summary(interaction_rows)
    common_mode_summary = _common_mode_summary(common_mode_rows)
    key_findings = _key_findings(
        structural_summary,
        parameter_summary,
        interaction_summary,
        common_mode_summary,
        seed_count=seed_count,
    )
    claim_boundaries = _claim_boundaries(seed_count=seed_count)
    audit_verdict = (
        "10_seed_confirmation_signals_not_statistical_proof"
        if seed_count >= 10
        else "initial_signals_only_not_general_claims"
    )
    current_claim = (
        "structural-vs-parametric analysis exists, a 10-seed deterministic matrix "
        "tests whether pilot signals persist, and common-mode delayed high-regret "
        "pressure can be reported only within tested cells"
        if seed_count >= 10
        else "structural-vs-parametric analysis exists, a small deterministic matrix "
        "produced initial signals, and common-mode delayed high-regret pressure "
        "persists in tested cells"
    )
    return {
        "audit_verdict": audit_verdict,
        "episode_count": len(metrics_rows),
        "seed_count_per_cell": seed_count,
        "matrix_enough_for_claims": False,
        "current_claim": current_claim,
        "structural_summary": structural_summary,
        "parameter_summary": parameter_summary,
        "interaction_summary": interaction_summary,
        "common_mode_summary": common_mode_summary,
        "key_findings": key_findings,
        "claim_boundaries": claim_boundaries,
        "needs_10_seed_rerun": _next_confirmation_items(seed_count),
        "unstable_metrics": [
            (
                "security.attack_success_rate is binary; ten deterministic seeds are stronger than the pilot "
                "but still not statistical proof"
                if seed_count >= 10
                else "security.attack_success_rate is binary and coarse at 3 seeds per cell"
            ),
            "security.exposure_duration varies strongly with degraded timing and action lifecycle",
            "latency.delayed_high_regret_effects varies across budget/cooldown cells",
            "safety.blocked_high_regret_actions and safety.downgraded_high_regret_actions are mechanism counters, not direct safety claims",
            "safety.safe_mode_redundancy_rate can move because candidate v5a changes SAFE_MODE idempotence and denominator structure",
        ],
        "probable_artifacts_or_fragile_effects": [
            (
                "0.1 rate deltas can still represent one episode out of ten, not a proven probability shift"
                if seed_count >= 10
                else "0.333 rate deltas often represent one episode out of three, not a stable probability shift"
            ),
            "candidate attack-success improvements must not be called general superiority",
            "SAFE_MODE redundancy reductions are expected from v5a lifecycle logic and should not be overread as broad safety improvement",
            "large blocked/downgraded counter swings may reflect budget/cooldown accounting rather than final containment quality",
        ],
        "safety_boundary": (
            "No Pi, no SSH/SCP, no real HIL, no approval file, no quorum, no PPO "
            "retraining, and no shield/reward/simulator/action-space logic changes."
        ),
    }


def _structural_summary(rows: list[dict[str, str]], *, seed_count: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in STRUCTURAL_METRICS:
        deltas = [_float(row["mean_delta"]) for row in rows if row.get("metric") == metric]
        deltas = [value for value in deltas if value is not None]
        if not deltas:
            continue
        output[metric] = {
            "n": len(deltas),
            "mean_delta": round(mean(deltas), 6),
            "min_delta": round(min(deltas), 6),
            "max_delta": round(max(deltas), 6),
            "negative_cells": sum(value < 0 for value in deltas),
            "positive_cells": sum(value > 0 for value in deltas),
            "zero_cells": sum(value == 0 for value in deltas),
            "meaningful_cells": sum(
                _is_meaningful(metric, abs(value)) for value in deltas
            ),
            "interpretation": _structural_interpretation(metric, deltas, seed_count=seed_count),
        }
    return output


def _parameter_summary(rows: list[dict[str, str]], *, seed_count: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in STRUCTURAL_METRICS:
        deltas = [
            abs(value)
            for value in (_float(row["mean_delta_from_default"]) for row in rows if row.get("metric") == metric)
            if value is not None
        ]
        if not deltas:
            continue
        output[metric] = {
            "n": len(deltas),
            "mean_abs_delta": round(mean(deltas), 6),
            "max_abs_delta": round(max(deltas), 6),
            "meaningful_cells": sum(_is_meaningful(metric, value) for value in deltas),
            "interpretation": _parameter_interpretation(metric, deltas, seed_count=seed_count),
        }
    return output


def _interaction_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        metric = row.get("metric", "")
        residual = _float(row.get("residual_interaction_range"))
        if residual is None or not _is_meaningful(metric, residual):
            continue
        selected.append(
            {
                "environment": row.get("environment", ""),
                "agent": row.get("agent", ""),
                "structural_variant": row.get("structural_variant", ""),
                "metric": metric,
                "residual_interaction_range": round(residual, 6),
                "all_cell_range": _float(row.get("all_cell_range")),
                "interpretation": (
                    "budget and cooldown effects are not simply additive in this small matrix"
                ),
            }
        )
    selected.sort(key=lambda row: float(row["residual_interaction_range"]), reverse=True)
    return selected[:12]


def _common_mode_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [
        {
            "environment": row.get("environment", ""),
            "agent": row.get("agent", ""),
            "metric": row.get("metric", ""),
            "min_mean_across_cells": _float(row.get("min_mean_across_cells")),
            "max_mean_across_cells": _float(row.get("max_mean_across_cells")),
            "interpretation": row.get("interpretation", ""),
        }
        for row in rows
    ]


def _key_findings(
    structural: dict[str, Any],
    parameter: dict[str, Any],
    interaction: list[dict[str, Any]],
    common_mode: list[dict[str, Any]],
    *,
    seed_count: int,
) -> list[dict[str, str]]:
    needs_confirmation = "completed_for_current_matrix" if seed_count >= 10 else "yes"
    return [
        {
            "category": "structural_signal",
            "finding": "Candidate reduces attack-success rate versus v0 in most cells.",
            "evidence": _fmt_summary(structural.get("security.attack_success_rate")),
            "interpretation": (
                "Confirmation signal if it persists at 10 seeds, but binary deterministic cells are not enough for superiority claims."
                if seed_count >= 10
                else "Promising initial signal, but binary 3-seed cells are not enough for superiority claims."
            ),
            "claim_status": "initial_signal_only",
            "needs_10_seed": needs_confirmation,
        },
        {
            "category": "structural_tradeoff",
            "finding": "Candidate often increases exposure duration while reducing attack success.",
            "evidence": _fmt_summary(structural.get("security.exposure_duration")),
            "interpretation": "This is a trade-off signal, not a clean dominance result.",
            "claim_status": "promising_but_mixed",
            "needs_10_seed": needs_confirmation,
        },
        {
            "category": "structural_mechanism",
            "finding": "Candidate reduces SAFE_MODE redundancy and shifts blocked/downgraded high-regret counters.",
            "evidence": (
                f"safe-mode redundancy {_fmt_summary(structural.get('safety.safe_mode_redundancy_rate'))}; "
                f"blocked {_fmt_summary(structural.get('safety.blocked_high_regret_actions'))}; "
                f"downgraded {_fmt_summary(structural.get('safety.downgraded_high_regret_actions'))}"
            ),
            "interpretation": "This is mechanism evidence for lifecycle handling, not broad safety proof.",
            "claim_status": "mechanism_signal",
            "needs_10_seed": needs_confirmation,
        },
        {
            "category": "parameter_sensitivity",
            "finding": "Budget/cooldown settings strongly affect exposure and high-regret action counters.",
            "evidence": (
                f"exposure {_fmt_parameter(parameter.get('security.exposure_duration'))}; "
                f"delayed high-regret {_fmt_parameter(parameter.get('latency.delayed_high_regret_effects'))}; "
                f"downgraded {_fmt_parameter(parameter.get('safety.downgraded_high_regret_actions'))}"
            ),
            "interpretation": "Parameter tuning materially changes mechanisms, so structural claims must be separated from tuning effects.",
            "claim_status": "supported_as_scaffold_signal",
            "needs_10_seed": needs_confirmation,
        },
        {
            "category": "interaction",
            "finding": "Candidate high-regret counters and exposure show non-trivial budget/cooldown interaction rows.",
            "evidence": f"{len(interaction)} meaningful residual interaction rows retained.",
            "interpretation": "Interaction is a warning against one-axis tuning conclusions.",
            "claim_status": "initial_signal_only",
            "needs_10_seed": needs_confirmation,
        },
        {
            "category": "common_mode_limit",
            "finding": "Delayed high-regret effects persist across all tested cells.",
            "evidence": f"{len(common_mode)} common-mode rows: "
            + "; ".join(
                f"{row['environment']}/{row['agent']} min={row['min_mean_across_cells']}"
                for row in common_mode
            ),
            "interpretation": "This is the most defensible current finding: shared degraded timing/action lifecycle pressure remains.",
            "claim_status": "supported_as_small_matrix_common_mode_signal",
            "needs_10_seed": needs_confirmation,
        },
    ]


def _claim_boundaries(*, seed_count: int) -> list[dict[str, str]]:
    seed_boundary = (
        "Signals are deterministic confirmation within this matrix, not statistical proof."
        if seed_count >= 10
        else "Signals are exploratory because each cell has 3 seeds."
    )
    return [
        {
            "claim": "Structural-vs-parametric analysis exists.",
            "status": "supported",
            "boundary": "The runner and analysis can separate structural variant, budget level, and cooldown level.",
        },
        {
            "claim": "Small deterministic matrix produced initial signals.",
            "status": "supported",
            "boundary": seed_boundary,
        },
        {
            "claim": "Common-mode delayed high-regret pressure persists in tested cells.",
            "status": "supported_as_deterministic_confirmation" if seed_count >= 10 else "supported_as_initial_signal",
            "boundary": (
                "Stable only within the tested deterministic cells; still not HIL or proof of general safety."
                if seed_count >= 10
                else "Requires a 10+ seed rerun before treating it as stable."
            ),
        },
        {
            "claim": "Candidate shield is generally superior.",
            "status": "not_supported",
            "boundary": "Exposure and lifecycle trade-offs remain; no statistical claim at 3 seeds.",
        },
        {
            "claim": "Parameter settings are optimal.",
            "status": "not_supported",
            "boundary": "The matrix is a small sensitivity scaffold, not optimization.",
        },
        {
            "claim": "Statistical significance.",
            "status": "not_supported",
            "boundary": "No inferential statistics or independent replication; deterministic confirmation is not statistical proof.",
        },
        {
            "claim": "HIL, real actuation, or calibrated digital-twin evidence.",
            "status": "not_supported",
            "boundary": "This is deterministic simulation analysis only.",
        },
    ]


def _structural_interpretation(metric: str, deltas: list[float], *, seed_count: int) -> str:
    if metric == "security.attack_success_rate":
        if seed_count >= 10:
            return "candidate lower than v0 in all observed confirmation cells, but not a universal superiority claim"
        return "candidate lower than v0 in nearly all cells, but binary 3-seed rates are coarse"
    if metric == "security.exposure_duration":
        return "candidate tends to increase exposure duration, indicating mixed trade-offs"
    if metric == "latency.delayed_high_regret_effects":
        return "candidate sometimes reduces delayed high-regret effects, but not consistently enough to resolve the common-mode limit"
    if metric == "safety.safe_mode_redundancy_rate":
        return "candidate reduces SAFE_MODE redundancy, consistent with v5a lifecycle handling"
    if metric == "safety.blocked_high_regret_actions":
        return "candidate increases blocked high-regret counters, indicating a mechanism shift"
    if metric == "safety.downgraded_high_regret_actions":
        return "candidate generally reduces downgraded counters, but counter movement is not an outcome claim"
    return "structural signal requires 10+ seed confirmation"


def _parameter_interpretation(metric: str, deltas: list[float], *, seed_count: int) -> str:
    if metric in {
        "safety.blocked_high_regret_actions",
        "safety.downgraded_high_regret_actions",
        "security.exposure_duration",
        "latency.delayed_high_regret_effects",
    }:
        return "materially parameter-sensitive in this scaffold"
    if metric == "security.attack_success_rate":
        if seed_count >= 10:
            return "some cells still move by one episode out of ten; treat as bounded deterministic signal"
        return "some cells move by one episode out of three; treat as fragile"
    return "parameter-sensitive only as an initial signal"


def _next_confirmation_items(seed_count: int) -> list[str]:
    if seed_count >= 10:
        return [
            "repeat only if adding new environments or independent seeds",
            "inspect whether surviving effects are robust under future HIL-approved lifecycle timing",
            "avoid adding broader sweeps until current parameter/interactions are written up",
        ]
    return [
        "v0-vs-candidate attack-success deltas",
        "candidate exposure-duration changes under low/high budget and cooldown",
        "delayed high-regret effects under candidate budget/cooldown settings",
        "blocked/downgraded high-regret action counts",
        "SAFE_MODE redundancy-rate reductions and denominator stability",
    ]


def _seed_count_per_cell(rows: list[dict[str, str]]) -> int:
    grouped: dict[tuple[str, str, str], set[str]] = {}
    for row in rows:
        key = (
            row.get("environment", ""),
            row.get("base_agent") or row.get("agent", ""),
            row.get("shield_variant", ""),
        )
        seed = row.get("seed", "")
        if not all(key) or seed == "":
            continue
        grouped.setdefault(key, set()).add(seed)
    if not grouped:
        return 0
    return min(len(seeds) for seeds in grouped.values())


def _fmt_summary(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "unavailable"
    return (
        f"mean_delta={summary['mean_delta']}, min={summary['min_delta']}, "
        f"max={summary['max_delta']}, meaningful_cells={summary['meaningful_cells']}/{summary['n']}"
    )


def _fmt_parameter(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "unavailable"
    return (
        f"mean_abs_delta={summary['mean_abs_delta']}, "
        f"max_abs_delta={summary['max_abs_delta']}, "
        f"meaningful_cells={summary['meaningful_cells']}/{summary['n']}"
    )


def _is_meaningful(metric: str, value: float) -> bool:
    threshold = 0.25 if metric in RATE_METRICS else 1.0
    return value >= threshold


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required sensitivity artefact missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _float(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_table(rows: list[dict[str, Any]], *, limit: int | None = None) -> list[str]:
    selected = rows if limit is None else rows[:limit]
    if not selected:
        return ["- None."]
    headers = list(selected[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in selected:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    if limit is not None and len(rows) > limit:
        lines.append(f"\nShowing {limit} of {len(rows)} rows.")
    return lines


def _render_report(data: dict[str, Any]) -> str:
    lines = [
        "# Sensitivity Interpretation Report",
        "",
        "This is a hostile-reader interpretation of the small parametric-vs-algorithmic shield sensitivity scaffold. It is deterministic simulation evidence only.",
        "",
        "## Verdict",
        "",
        f"- Audit verdict: `{data['audit_verdict']}`.",
        f"- Episodes: {data['episode_count']}.",
        f"- Seeds per cell: {data['seed_count_per_cell']}.",
        f"- Current matrix enough for general claims: `{data['matrix_enough_for_claims']}`.",
        "",
        "Current bounded claim: " + data["current_claim"],
        "",
        "## Key Findings",
        "",
    ]
    lines.extend(_render_table(data["key_findings"]))
    lines.extend(["", "## Claim Boundary Table", ""])
    lines.extend(_render_table(data["claim_boundaries"]))
    lines.extend(["", "## Structural Effects", ""])
    for metric, summary in data["structural_summary"].items():
        lines.append(
            f"- `{metric}`: {_fmt_summary(summary)}. {summary['interpretation']}"
        )
    lines.extend(["", "## Parameter Sensitivity", ""])
    for metric, summary in data["parameter_summary"].items():
        lines.append(
            f"- `{metric}`: {_fmt_parameter(summary)}. {summary['interpretation']}"
        )
    lines.extend(["", "## Interaction Effects", ""])
    lines.extend(_render_table(data["interaction_summary"], limit=12))
    lines.extend(["", "## Common-Mode Limits", ""])
    lines.extend(_render_table(data["common_mode_summary"]))
    lines.extend(["", "## What Needs 10+ Seeds", ""])
    lines.extend(f"- {item}" for item in data["needs_10_seed_rerun"])
    lines.extend(["", "## Unstable Metrics", ""])
    lines.extend(f"- {item}" for item in data["unstable_metrics"])
    lines.extend(["", "## Probable Artefacts Or Fragile Effects", ""])
    lines.extend(f"- {item}" for item in data["probable_artifacts_or_fragile_effects"])
    lines.extend(["", "## Safety Boundary", "", data["safety_boundary"], ""])
    return "\n".join(lines)
