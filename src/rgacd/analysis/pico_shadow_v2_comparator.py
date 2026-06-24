"""Paired control/shadow zero-drift comparator for the Pico shadow v2 branch.

Noninterference is proved here, not merely observed. The comparator pairs a
control run (no shadow witnesses) with a shadow run (host-monotonic shadow
witnesses) by the cell key ``(environment, base_agent, shield_variant, seed,
episode)`` and asserts that the *software outcome* sequence and the frozen metric
row are byte-for-byte identical.

It deliberately compares only semantic software outcomes — proposed action,
shield decision (original/final/decision_type/reason_codes/shield_state_after),
executed/commanded action, action success, and the metric row. It deliberately
excludes run identifiers, wall-clock timestamps, provenance IDs, and all Pico
telemetry, because those legitimately differ between two runs without indicating
a software-lifecycle difference. The report records both what was compared and
what was excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl


CELL_KEY_FIELDS: tuple[str, ...] = (
    "environment",
    "base_agent",
    "shield_variant",
    "seed",
    "episode",
)

COMPARED_FIELDS: tuple[str, ...] = (
    "proposed_action",
    "shield_original_action",
    "shield_final_action",
    "shield_decision_type",
    "shield_reason_codes",
    "shield_state_after",
    "executed_action",
    "commanded_action",
    "action_success",
    "metric_row",
)

EXCLUDED_FIELDS: tuple[str, ...] = (
    "run_id",
    "timestamp",
    "proposal_id",
    "shield_decision_id",
    "execution_id",
    "queued_action_id",
    "pico_shadow_telemetry",
    "pico_shadow_v2_telemetry",
    "host_timing",
    "device_reported_latency_ms",
)

_PICO_TELEMETRY_PREFIX = "pico_"

CellKey = tuple[Any, ...]


@dataclass(slots=True)
class EpisodeFingerprint:
    key: CellKey
    run_id: str
    steps: tuple[dict[str, Any], ...]
    metric_row: dict[str, Any]


@dataclass(slots=True)
class DriftRecord:
    key: CellKey
    field: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"key": list(self.key), "field": self.field, "detail": self.detail}


@dataclass(slots=True)
class PairedComparisonResult:
    matched_keys: int = 0
    control_only_keys: list[CellKey] = field(default_factory=list)
    shadow_only_keys: list[CellKey] = field(default_factory=list)
    drifts: list[DriftRecord] = field(default_factory=list)
    shadow_pico_event_count: int = 0

    @property
    def zero_drift(self) -> bool:
        return not self.drifts and not self.control_only_keys and not self.shadow_only_keys

    def to_dict(self) -> dict[str, Any]:
        return {
            "zero_drift": self.zero_drift,
            "matched_keys": self.matched_keys,
            "control_only_keys": [list(key) for key in self.control_only_keys],
            "shadow_only_keys": [list(key) for key in self.shadow_only_keys],
            "drift_count": len(self.drifts),
            "drifts": [drift.to_dict() for drift in self.drifts],
            "shadow_pico_event_count": self.shadow_pico_event_count,
            "cell_key_fields": list(CELL_KEY_FIELDS),
            "compared_fields": list(COMPARED_FIELDS),
            "excluded_fields": list(EXCLUDED_FIELDS),
        }


def compare_paired_runs(
    control_logs: str | Path, shadow_logs: str | Path
) -> PairedComparisonResult:
    control = _build_fingerprints(control_logs)
    shadow = _build_fingerprints(shadow_logs)
    result = PairedComparisonResult(
        shadow_pico_event_count=_count_pico_events(shadow_logs)
    )

    for key in sorted(set(control) - set(shadow), key=_sort_key):
        result.control_only_keys.append(key)
    for key in sorted(set(shadow) - set(control), key=_sort_key):
        result.shadow_only_keys.append(key)

    for key in sorted(set(control) & set(shadow), key=_sort_key):
        result.matched_keys += 1
        result.drifts.extend(_compare_episode(key, control[key], shadow[key]))
    return result


def _compare_episode(
    key: CellKey, control: EpisodeFingerprint, shadow: EpisodeFingerprint
) -> list[DriftRecord]:
    drifts: list[DriftRecord] = []
    if len(control.steps) != len(shadow.steps):
        drifts.append(
            DriftRecord(key, "step_count", f"control={len(control.steps)} shadow={len(shadow.steps)}")
        )
        return drifts
    for index, (control_step, shadow_step) in enumerate(zip(control.steps, shadow.steps)):
        for field_name in COMPARED_FIELDS:
            if field_name == "metric_row":
                continue
            if control_step.get(field_name) != shadow_step.get(field_name):
                drifts.append(
                    DriftRecord(
                        key,
                        field_name,
                        f"step {index}: control={control_step.get(field_name)!r} shadow={shadow_step.get(field_name)!r}",
                    )
                )
    if control.metric_row != shadow.metric_row:
        for metric_name in sorted(set(control.metric_row) | set(shadow.metric_row)):
            if control.metric_row.get(metric_name) != shadow.metric_row.get(metric_name):
                drifts.append(
                    DriftRecord(
                        key,
                        "metric_row",
                        f"{metric_name}: control={control.metric_row.get(metric_name)!r} shadow={shadow.metric_row.get(metric_name)!r}",
                    )
                )
    return drifts


def _build_fingerprints(logs: str | Path) -> dict[CellKey, EpisodeFingerprint]:
    fingerprints: dict[CellKey, EpisodeFingerprint] = {}
    for path in iter_log_files(logs):
        grouped = _group_by_episode(parse_jsonl(path))
        for events in grouped.values():
            fingerprint = _episode_fingerprint(events)
            if fingerprint is not None:
                fingerprints[fingerprint.key] = fingerprint
    return fingerprints


def _episode_fingerprint(events: list[dict[str, Any]]) -> EpisodeFingerprint | None:
    if not events:
        return None
    run_id = events[0]["run_id"]
    episode_id = events[0]["episode_id"]

    metadata: dict[str, Any] = {}
    metric_row: dict[str, Any] = {}
    by_step: dict[int, dict[str, Any]] = {}

    for event in events:
        event_type = event["event_type"]
        if event_type.startswith(_PICO_TELEMETRY_PREFIX):
            continue  # excluded: Pico telemetry is never a software outcome
        payload = event["payload"]
        step = int(event["step"])
        if event_type == "episode_finished":
            metadata = dict(payload.get("metadata", {}))
        elif event_type == "metric_summary":
            metric_row = dict(payload.get("metrics", {}))
        elif event_type == "shield_evaluated":
            decision = payload.get("decision", {})
            record = by_step.setdefault(step, {})
            record["shield_original_action"] = decision.get("original_action")
            record["shield_final_action"] = decision.get("final_action")
            record["shield_decision_type"] = decision.get("decision_type")
            reason_codes = decision.get("reason_codes")
            record["shield_reason_codes"] = sorted(reason_codes) if isinstance(reason_codes, list) else reason_codes
            record["shield_state_after"] = decision.get("shield_state_after")
        elif event_type == "action_executed":
            record = by_step.setdefault(step, {})
            record["proposed_action"] = payload.get("proposed_action")
            record["executed_action"] = payload.get("action")
            record["commanded_action"] = payload.get("commanded_action")
            record["action_success"] = payload.get("action_success")

    steps = tuple(by_step[step] for step in sorted(by_step))
    key = (
        metadata.get("environment", metadata.get("condition")),
        metadata.get("base_agent", metadata.get("agent")),
        metadata.get("shield_variant"),
        metadata.get("seed"),
        metadata.get("episode", episode_id),
    )
    return EpisodeFingerprint(key=key, run_id=run_id, steps=steps, metric_row=metric_row)


def _count_pico_events(logs: str | Path) -> int:
    count = 0
    for path in iter_log_files(logs):
        for event in parse_jsonl(path):
            if event["event_type"].startswith(_PICO_TELEMETRY_PREFIX):
                count += 1
    return count


def _group_by_episode(events: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events:
        grouped.setdefault((event["run_id"], event["episode_id"]), []).append(event)
    return grouped


def _sort_key(key: CellKey) -> tuple[str, ...]:
    return tuple(str(part) for part in key)


def write_comparison_outputs(
    result: PairedComparisonResult, output_dir: str | Path
) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "paired_parity_diff.json"
    report_path = target / "paired_parity_diff_report.md"
    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(_render_report(result), encoding="utf-8")
    return {"json": json_path, "report": report_path}


def _render_report(result: PairedComparisonResult) -> str:
    verdict = "ZERO DRIFT" if result.zero_drift else "DRIFT DETECTED"
    lines = [
        "# Paired Control/Shadow Parity Diff",
        "",
        f"Verdict: **{verdict}**",
        "",
        f"- Matched cell keys: {result.matched_keys}",
        f"- Control-only keys: {len(result.control_only_keys)}",
        f"- Shadow-only keys: {len(result.shadow_only_keys)}",
        f"- Drift records: {len(result.drifts)}",
        f"- Shadow Pico telemetry events (excluded from comparison): {result.shadow_pico_event_count}",
        "",
        "## Comparison Key",
        "",
        "- " + ", ".join(f"`{name}`" for name in CELL_KEY_FIELDS),
        "",
        "## Compared Software-Outcome Fields",
        "",
    ]
    lines.extend(f"- `{name}`" for name in COMPARED_FIELDS)
    lines.extend(["", "## Deliberately Excluded Fields", ""])
    lines.extend(f"- `{name}`" for name in EXCLUDED_FIELDS)
    lines.extend(["", "## Drift Records", ""])
    if result.drifts:
        for drift in result.drifts:
            lines.append(f"- `{list(drift.key)}` **{drift.field}** - {drift.detail}")
    else:
        lines.append("- None.")
    if result.control_only_keys or result.shadow_only_keys:
        lines.extend(["", "## Unmatched Cell Keys", ""])
        for key in result.control_only_keys:
            lines.append(f"- control-only: `{list(key)}`")
        for key in result.shadow_only_keys:
            lines.append(f"- shadow-only: `{list(key)}`")
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- A zero-drift result is observability evidence only: it proves the shadow witnesses did not alter the software lifecycle.",
            "- It is not Pico decision authority, quorum control, real HIL, actuator timing, or calibration evidence.",
            "",
        ]
    )
    return "\n".join(lines)
