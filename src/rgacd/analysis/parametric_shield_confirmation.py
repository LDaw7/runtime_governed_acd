"""Compare pilot and confirmation shield-sensitivity analyses."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rgacd.results.manifest import create_result_manifest, write_result_manifest


EPSILON = 1e-9
SURVIVAL_RATIO = 0.5


def compare_parametric_shield_confirmation(
    *,
    pilot_dir: str | Path,
    confirmation_dir: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare the 3-seed pilot with a larger deterministic confirmation run."""

    pilot_root = Path(pilot_dir)
    confirmation_root = Path(confirmation_dir)
    target_dir = Path(output_dir) if output_dir is not None else confirmation_root
    target_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rows.extend(
        _compare_effect_rows(
            effect_type="structural",
            pilot_rows=_read_csv(pilot_root / "structural_effects.csv"),
            confirmation_rows=_read_csv(confirmation_root / "structural_effects.csv"),
            key_fields=("environment", "agent", "budget_level", "cooldown_level", "metric"),
            value_field="mean_delta",
        )
    )
    rows.extend(
        _compare_effect_rows(
            effect_type="parameter",
            pilot_rows=_read_csv(pilot_root / "parameter_effects.csv"),
            confirmation_rows=_read_csv(confirmation_root / "parameter_effects.csv"),
            key_fields=(
                "environment",
                "agent",
                "structural_variant",
                "parameter_axis",
                "parameter_level",
                "metric",
            ),
            value_field="mean_delta_from_default",
        )
    )
    rows.extend(
        _compare_effect_rows(
            effect_type="interaction",
            pilot_rows=_read_csv(pilot_root / "interaction_effects.csv"),
            confirmation_rows=_read_csv(confirmation_root / "interaction_effects.csv"),
            key_fields=("environment", "agent", "structural_variant", "metric"),
            value_field="residual_interaction_range",
        )
    )
    rows.extend(
        _compare_common_mode_rows(
            pilot_rows=_read_csv(pilot_root / "common_mode_limits.csv"),
            confirmation_rows=_read_csv(confirmation_root / "common_mode_limits.csv"),
        )
    )

    pilot_metrics = _read_csv(pilot_root / "metrics.csv")
    confirmation_metrics = _read_csv(confirmation_root / "metrics.csv")
    summary = {
        "analysis_name": "parametric_vs_algorithmic_10seed_confirmation",
        "pilot_dir": str(pilot_root),
        "confirmation_dir": str(confirmation_root),
        "pilot_episode_count": len(pilot_metrics),
        "confirmation_episode_count": len(confirmation_metrics),
        "comparison_rows": len(rows),
        "status_counts": _status_counts(rows),
        "structural_attack_success_survived_cells": _count_rows(
            rows,
            effect_type="structural",
            metric="security.attack_success_rate",
            status="survived",
        ),
        "structural_exposure_tradeoff_survived_cells": _count_rows(
            rows,
            effect_type="structural",
            metric="security.exposure_duration",
            status="survived",
        ),
        "common_mode_survived_rows": _count_rows(
            rows,
            effect_type="common_mode",
            status="survived",
        ),
        "claim_boundary": (
            "10-seed deterministic confirmation only; no statistical proof, no real HIL, "
            "no simulator/reward/action-space changes, and no completed digital-twin calibration"
        ),
    }

    comparison_csv = target_dir / "pilot_vs_10seed_comparison.csv"
    _write_csv(rows, comparison_csv)
    json_path = target_dir / "pilot_vs_10seed_confirmation_report.json"
    report_path = target_dir / "pilot_vs_10seed_confirmation_report.md"
    json_path.write_text(
        json.dumps({**summary, "comparison_rows_detail": rows}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report_path.write_text(_render_report(summary, rows), encoding="utf-8")

    manifest_dir = target_dir / "comparison_manifest"
    manifest = create_result_manifest(
        run_name="parametric_vs_algorithmic_10seed_confirmation",
        output_dir=target_dir,
        inputs=[pilot_root, confirmation_root],
        generated_files=[comparison_csv, json_path, report_path],
        safety_summary={
            "real_actuation_true_count": 0,
            "approval_file_created": False,
            "pi_access_used": False,
            "real_hil_actuation": False,
        },
        claim_boundary=summary["claim_boundary"],
        notes=["Pilot-vs-confirmation comparison; no new experiment behaviour."],
    )
    manifest_paths = write_result_manifest(manifest_dir, manifest)
    outputs = {
        "comparison_csv": str(comparison_csv),
        "json": str(json_path),
        "report": str(report_path),
        **{key: str(path) for key, path in manifest_paths.items()},
    }
    return {**summary, "outputs": outputs}


def _compare_effect_rows(
    *,
    effect_type: str,
    pilot_rows: list[dict[str, str]],
    confirmation_rows: list[dict[str, str]],
    key_fields: tuple[str, ...],
    value_field: str,
) -> list[dict[str, Any]]:
    pilot_lookup = {_key(row, key_fields): row for row in pilot_rows}
    confirmation_lookup = {_key(row, key_fields): row for row in confirmation_rows}
    output: list[dict[str, Any]] = []
    for key in sorted(set(pilot_lookup) | set(confirmation_lookup)):
        pilot_value = _float(pilot_lookup.get(key, {}).get(value_field))
        confirmation_value = _float(confirmation_lookup.get(key, {}).get(value_field))
        status = _compare_status(pilot_value, confirmation_value)
        row: dict[str, Any] = {
            "effect_type": effect_type,
            "pilot_value": _round_or_blank(pilot_value),
            "confirmation_value": _round_or_blank(confirmation_value),
            "status": status,
            "interpretation": _status_interpretation(status),
        }
        row.update({field: value for field, value in zip(key_fields, key)})
        output.append(row)
    return output


def _compare_common_mode_rows(
    *,
    pilot_rows: list[dict[str, str]],
    confirmation_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    key_fields = ("environment", "agent", "metric")
    pilot_lookup = {_key(row, key_fields): row for row in pilot_rows}
    confirmation_lookup = {_key(row, key_fields): row for row in confirmation_rows}
    output: list[dict[str, Any]] = []
    for key in sorted(set(pilot_lookup) | set(confirmation_lookup)):
        in_pilot = key in pilot_lookup
        in_confirmation = key in confirmation_lookup
        if in_pilot and in_confirmation:
            status = "survived"
        elif in_confirmation:
            status = "newly_detected"
        else:
            status = "not_confirmed"
        row: dict[str, Any] = {
            "effect_type": "common_mode",
            "status": status,
            "pilot_value": pilot_lookup.get(key, {}).get("min_mean_across_cells", ""),
            "confirmation_value": confirmation_lookup.get(key, {}).get("min_mean_across_cells", ""),
            "interpretation": _status_interpretation(status),
        }
        row.update({field: value for field, value in zip(key_fields, key)})
        output.append(row)
    return output


def _compare_status(pilot_value: float | None, confirmation_value: float | None) -> str:
    if pilot_value is None:
        return "newly_detected" if confirmation_value is not None else "missing"
    if confirmation_value is None:
        return "not_confirmed"
    if abs(pilot_value) <= EPSILON and abs(confirmation_value) <= EPSILON:
        return "unchanged_zero"
    if abs(confirmation_value) <= EPSILON:
        return "weakened_to_zero"
    if _sign(pilot_value) != _sign(confirmation_value):
        return "reversed"
    if abs(pilot_value) <= EPSILON:
        return "newly_detected"
    if abs(confirmation_value) >= abs(pilot_value) * SURVIVAL_RATIO:
        return "survived"
    return "weakened"


def _status_interpretation(status: str) -> str:
    return {
        "survived": "same-direction effect persisted in the 10-seed deterministic run",
        "weakened": "same-direction effect persisted but with much smaller magnitude",
        "weakened_to_zero": "pilot effect collapsed to zero in the confirmation run",
        "reversed": "effect direction changed in the confirmation run",
        "unchanged_zero": "no effect in either run",
        "newly_detected": "effect appears only in the confirmation run",
        "not_confirmed": "pilot effect was not present in confirmation outputs",
        "missing": "effect unavailable in both runs",
    }.get(status, "unclassified")


def _render_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# 10-Seed Shield Sensitivity Confirmation",
        "",
        "This compares the original 3-seed pilot with the 10-seed deterministic confirmation matrix. It is simulation evidence only.",
        "",
        "## Summary",
        "",
        f"- Pilot episodes: {summary['pilot_episode_count']}.",
        f"- Confirmation episodes: {summary['confirmation_episode_count']}.",
        f"- Comparison rows: {summary['comparison_rows']}.",
        f"- Structural attack-success survived cells: {summary['structural_attack_success_survived_cells']}.",
        f"- Structural exposure-tradeoff survived cells: {summary['structural_exposure_tradeoff_survived_cells']}.",
        f"- Common-mode survived rows: {summary['common_mode_survived_rows']}.",
        "",
        "## Status Counts",
        "",
    ]
    for status, count in sorted(summary["status_counts"].items()):
        lines.append(f"- `{status}`: {count}")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            summary["claim_boundary"],
            "",
            "Do not read these rows as statistical proof or universal candidate-shield superiority.",
            "",
            "## Notable Rows",
            "",
        ]
    )
    notable = [
        row
        for row in rows
        if row.get("status") in {"survived", "reversed", "weakened", "weakened_to_zero", "not_confirmed"}
        and row.get("metric")
        in {
            "security.attack_success_rate",
            "security.exposure_duration",
            "latency.delayed_high_regret_effects",
        }
    ][:30]
    lines.extend(_markdown_table(notable))
    lines.append("")
    return "\n".join(lines)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None."]
    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return lines


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required comparison input missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    preferred = [
        "effect_type",
        "environment",
        "agent",
        "structural_variant",
        "budget_level",
        "cooldown_level",
        "parameter_axis",
        "parameter_level",
        "metric",
        "pilot_value",
        "confirmation_value",
        "status",
        "interpretation",
    ]
    ordered = [field for field in preferred if field in fieldnames] + [
        field for field in fieldnames if field not in preferred
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered)
        writer.writeheader()
        writer.writerows(rows)


def _key(row: dict[str, str], fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(row.get(field, "") for field in fields)


def _float(value: str | float | int | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sign(value: float) -> int:
    if value > EPSILON:
        return 1
    if value < -EPSILON:
        return -1
    return 0


def _round_or_blank(value: float | None) -> str:
    if value is None:
        return ""
    return str(round(value, 6))


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _count_rows(rows: list[dict[str, Any]], **criteria: str) -> int:
    return sum(
        all(str(row.get(key, "")) == expected for key, expected in criteria.items())
        for row in rows
    )
