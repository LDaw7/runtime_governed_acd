"""Minimal digital-twin calibration scaffold for lifecycle timing summaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

from rgacd.analysis.lifecycle_timing import duration_stats
from rgacd.experiments.config import load_yaml


CALIBRATION_COMPLETE = False
PENDING_PI_EVIDENCE = "pending_pi_evidence"
PI_COMPARISON_AVAILABLE = "pi_comparison_available_calibration_not_applied"
PARTIAL_PI_TIMING_AVAILABLE = "partial_blocked_default_pi_timing_available_calibration_incomplete"
PI_BLOCKED_DEFAULT_SUMMARY_TYPE = "pi_blocked_default_parity_lifecycle_timing"


PROPOSED_MAPPINGS: tuple[dict[str, str], ...] = (
    {
        "calibration_variable": "dummy_start_to_running_ms",
        "proposed_degraded_sim_parameter": "action_delay / process_start_delay",
        "status": "proposal_only",
        "notes": "Could inform future process-start delay modelling after Pi timing exists.",
    },
    {
        "calibration_variable": "dummy_stop_to_stopped_ms",
        "proposed_degraded_sim_parameter": "action_completion_delay",
        "status": "proposal_only",
        "notes": "Could inform future completion-delay modelling after Pi timing exists.",
    },
    {
        "calibration_variable": "dummy_cleanup_duration_ms",
        "proposed_degraded_sim_parameter": "rollback_cleanup_delay",
        "status": "proposal_only",
        "notes": "Could inform future cleanup/rollback delay modelling after Pi timing exists.",
    },
    {
        "calibration_variable": "marker_create_duration_ms",
        "proposed_degraded_sim_parameter": "filesystem_action_latency",
        "status": "proposal_only",
        "notes": "Could inform local filesystem lifecycle timing only.",
    },
    {
        "calibration_variable": "marker_delete_duration_ms",
        "proposed_degraded_sim_parameter": "filesystem_action_latency",
        "status": "proposal_only",
        "notes": "Could inform local filesystem lifecycle timing only.",
    },
    {
        "calibration_variable": "timeout_rate",
        "proposed_degraded_sim_parameter": "action_timeout_probability",
        "status": "proposal_only",
        "notes": "No simulator value is written by this scaffold.",
    },
    {
        "calibration_variable": "orphan_rate",
        "proposed_degraded_sim_parameter": "cleanup_failure_probability",
        "status": "proposal_only",
        "notes": "No simulator value is written by this scaffold.",
    },
)


@dataclass(slots=True)
class CalibrationConfig:
    calibration_name: str
    local_lifecycle_summary: Path
    pi_lifecycle_summary: Path
    output_dir: Path
    calibration_variables: list[str]
    required_pi_evidence: list[str]
    claim_boundary: dict[str, Any]


def load_calibration_config(config_path: str | Path) -> CalibrationConfig:
    data = load_yaml(config_path)
    return CalibrationConfig(
        calibration_name=str(data.get("calibration_name", "minimal_lifecycle_timing_calibration_scaffold")),
        local_lifecycle_summary=Path(data["local_lifecycle_summary"]),
        pi_lifecycle_summary=Path(data["pi_lifecycle_summary"]),
        output_dir=Path(data.get("output_dir", "results/digital_twin_calibration_scaffold/")),
        calibration_variables=[str(item) for item in data.get("calibration_variables", [])],
        required_pi_evidence=[str(item) for item in data.get("required_pi_evidence", [])],
        claim_boundary=dict(data.get("claim_boundary", {})),
    )


def build_calibration_scaffold(config: CalibrationConfig) -> dict[str, Any]:
    local_summary = load_lifecycle_summary(config.local_lifecycle_summary)
    _reject_nonzero_real_actuation(local_summary, "local lifecycle summary")
    local_variables = extract_calibration_variables(local_summary, config.calibration_variables)

    pi_exists = config.pi_lifecycle_summary.exists()
    pi_summary: dict[str, Any] | None = None
    pi_variables: list[dict[str, Any]] = []
    transfer_errors: list[dict[str, Any]] = []
    if pi_exists:
        pi_summary = load_lifecycle_summary(config.pi_lifecycle_summary)
        _reject_nonzero_real_actuation(pi_summary, "Pi lifecycle summary")
        pi_variables = extract_calibration_variables(pi_summary, config.calibration_variables)
        transfer_errors = compare_calibration_variables(local_variables, pi_variables)

    pi_timing_scope = None
    if pi_summary:
        pi_timing_scope = str(pi_summary.get("summary_type") or "unspecified_pi_lifecycle_timing")
    timing_interpretation = {
        "local": local_summary.get("timing_interpretation"),
        "pi": pi_summary.get("timing_interpretation") if pi_summary else None,
    }
    if pi_timing_scope == PI_BLOCKED_DEFAULT_SUMMARY_TYPE:
        pi_status = "partial_blocked_default_pi_timing"
        calibration_status = PARTIAL_PI_TIMING_AVAILABLE
    elif pi_exists:
        pi_status = "present"
        calibration_status = PI_COMPARISON_AVAILABLE
    else:
        pi_status = "missing"
        calibration_status = PENDING_PI_EVIDENCE
    return {
        "generated_at": _now(),
        "calibration_name": config.calibration_name,
        "calibration_status": calibration_status,
        "calibration_complete": CALIBRATION_COMPLETE,
        "local_baseline_status": "loaded",
        "pi_evidence_status": pi_status,
        "pi_timing_scope": pi_timing_scope,
        "timing_interpretation": timing_interpretation,
        "no_pi_evidence_claimed": not pi_exists,
        "local_lifecycle_summary": str(config.local_lifecycle_summary),
        "pi_lifecycle_summary": str(config.pi_lifecycle_summary),
        "local_variables": local_variables,
        "pi_variables": pi_variables,
        "transfer_errors": transfer_errors,
        "available_local_variables": [row["variable"] for row in local_variables if row["available"]],
        "unavailable_local_variables": [row["variable"] for row in local_variables if not row["available"]],
        "proposed_future_mappings": list(PROPOSED_MAPPINGS),
        "required_pi_evidence": list(config.required_pi_evidence),
        "claim_boundary": {
            **config.claim_boundary,
            "calibration_complete": CALIBRATION_COMPLETE,
            "no_pi_evidence_claimed": not pi_exists,
            "pi_timing_scope": pi_timing_scope,
            "timing_interpretation": timing_interpretation,
            "partial_blocked_default_pi_timing_only": pi_status == "partial_blocked_default_pi_timing",
            "simulator_parameters_changed": False,
            "proposal_only": True,
        },
        "notes": [
            "No simulator configs are modified by this scaffold.",
            "Transfer errors are computed only when a Pi lifecycle timing summary exists.",
            "Calibration remains incomplete; partial blocked/default Pi timing does not calibrate the simulator.",
            "Fixed-epoch sequence timestamps are treated as lifecycle ordering evidence, not wall-clock latency.",
        ],
    }


def load_lifecycle_summary(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"required local lifecycle summary missing: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"lifecycle summary must be a JSON object: {source}")
    return data


def extract_calibration_variables(summary: dict[str, Any], variables: list[str]) -> list[dict[str, Any]]:
    extractors = _variable_extractors(summary)
    rows: list[dict[str, Any]] = []
    for variable in variables:
        extractor = extractors.get(variable)
        if extractor is None:
            rows.append(_row(variable, None, "unavailable", False, "not_supported", "No extractor is defined."))
            continue
        rows.append(extractor())
    return rows


def compare_calibration_variables(
    local_variables: list[dict[str, Any]], pi_variables: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    pi_by_name = {row["variable"]: row for row in pi_variables}
    comparisons: list[dict[str, Any]] = []
    for local in local_variables:
        pi = pi_by_name.get(local["variable"])
        pi_value = pi.get("value") if pi else None
        local_value = local.get("value")
        absolute = None
        relative = None
        direction = "unavailable"
        if local.get("available") and pi and pi.get("available"):
            absolute = round(float(pi_value) - float(local_value), 6)
            if float(local_value) != 0.0:
                relative = round(absolute / float(local_value), 6)
            if absolute > 0:
                direction = "higher_on_pi"
            elif absolute < 0:
                direction = "lower_on_pi"
            else:
                direction = "same"
        comparisons.append(
            {
                "variable": local["variable"],
                "local_available": bool(local.get("available")),
                "pi_available": bool(pi and pi.get("available")),
                "local_value": local_value,
                "pi_value": pi_value,
                "unit": local.get("unit", pi.get("unit") if pi else "unavailable"),
                "absolute_difference": absolute,
                "relative_difference": relative,
                "direction": direction,
                "status": "compared" if direction != "unavailable" else "missing_variable",
            }
        )
    return comparisons


def write_calibration_outputs(result: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    report_md = target / "digital_twin_calibration_scaffold_report.md"
    report_json = target / "digital_twin_calibration_scaffold_report.json"
    baseline_csv = target / "local_lifecycle_calibration_baseline.csv"
    mapping_csv = target / "proposed_future_mapping.csv"
    requirements_md = target / "pi_evidence_requirements.md"

    report_json.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    report_md.write_text(render_calibration_markdown(result), encoding="utf-8")
    _write_baseline_csv(baseline_csv, result["local_variables"])
    _write_mapping_csv(mapping_csv, result["proposed_future_mappings"])
    requirements_md.write_text(render_pi_requirements_markdown(result), encoding="utf-8")
    return {
        "report_md": report_md,
        "report_json": report_json,
        "baseline_csv": baseline_csv,
        "mapping_csv": mapping_csv,
        "requirements_md": requirements_md,
    }


def render_calibration_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Digital-Twin Calibration Scaffold",
        "",
        "The digital-twin calibration scaffold does not calibrate the simulator yet. It defines lifecycle timing variables, the local desktop baseline, required Pi measurements, and future transfer-error metrics. Calibration remains incomplete; partial blocked/default Pi timing may be available, but no simulator parameters are changed.",
        "",
        f"Generated at: `{result['generated_at']}`",
        f"Calibration status: `{result['calibration_status']}`",
        f"Calibration complete: `{result['calibration_complete']}`",
        f"Pi evidence status: `{result['pi_evidence_status']}`",
        f"Pi timing scope: `{result.get('pi_timing_scope')}`",
        f"Timing interpretation: `{result.get('timing_interpretation')}`",
        f"No Pi evidence claimed: `{result['no_pi_evidence_claimed']}`",
        "",
        "## Local Baseline",
        "",
        "| Variable | Available | Value | Unit | Source |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for row in result["local_variables"]:
        lines.append(
            f"| {row['variable']} | {row['available']} | {_fmt(row['value'])} | {row['unit']} | {row['source']} |"
        )
    lines.extend(
        [
            "",
            "## Proposed Future Mapping",
            "",
            "| Calibration variable | Proposed degraded-sim parameter | Status |",
            "| --- | --- | --- |",
        ]
    )
    for row in result["proposed_future_mappings"]:
        lines.append(
            f"| {row['calibration_variable']} | {row['proposed_degraded_sim_parameter']} | {row['status']} |"
        )
    if result["transfer_errors"]:
        lines.extend(["", "## Transfer Errors", "", "| Variable | Local | Pi | Absolute difference | Relative difference | Direction |", "| --- | ---: | ---: | ---: | ---: | --- |"])
        for row in result["transfer_errors"]:
            lines.append(
                f"| {row['variable']} | {_fmt(row['local_value'])} | {_fmt(row['pi_value'])} | {_fmt(row['absolute_difference'])} | {_fmt(row['relative_difference'])} | {row['direction']} |"
            )
    else:
        lines.extend(["", "## Transfer Errors", "", "Pi lifecycle timing summary is absent or has no comparable variables, so transfer errors are not computed. No Pi values are fabricated."])
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "This scaffold writes proposal reports only. It does not modify simulator parameters, does not claim calibration is complete, and does not approve real HIL actuation. Any Pi timing used here is partial blocked/default parity timing unless a separate future run extends the evidence scope.",
        ]
    )
    return "\n".join(lines)


def render_pi_requirements_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Pi Evidence Requirements",
        "",
        "Pi evidence is required before minimal digital-twin timing calibration can be claimed.",
        "",
        "Required evidence:",
    ]
    lines.extend(f"- `{item}`" for item in result["required_pi_evidence"])
    lines.extend(
        [
            "",
            f"Expected Pi lifecycle summary path: `{result['pi_lifecycle_summary']}`",
            "",
            "Until that file exists and passes safety checks, calibration status remains `pending_pi_evidence`. When only blocked/default Pi parity timing is present, calibration remains incomplete and scoped to partial timing comparison.",
        ]
    )
    return "\n".join(lines)


def _variable_extractors(summary: dict[str, Any]) -> dict[str, Any]:
    totals = summary.get("totals", {})
    backends = summary.get("backends", {})
    commands = summary.get("commands", [])
    marker_fixture = backends.get("marker_fixture", {})
    dummy_fixture = backends.get("dummy_fixture", {})
    guarded_noop = backends.get("guarded_noop", {})

    return {
        "guard_eval_duration_ms": lambda: _duration_row(
            "guard_eval_duration_ms",
            guarded_noop.get("mean_duration_ms"),
            "guarded_noop.mean_duration_ms",
            "Mean guarded no-op lifecycle duration.",
        ),
        "blocked_command_duration_ms": lambda: _duration_row(
            "blocked_command_duration_ms",
            _mean_for_commands(commands, lambda row: row.get("blocked") is True),
            "commands[blocked].duration_ms",
            "Mean duration across blocked commands.",
        ),
        "marker_create_duration_ms": lambda: _duration_row(
            "marker_create_duration_ms",
            _metric_mean(marker_fixture, "create_duration_ms"),
            "marker_fixture.special_metrics.create_duration_ms.mean",
            "Mean marker create lifecycle duration in the local fixture.",
        ),
        "marker_touch_duration_ms": lambda: _duration_row(
            "marker_touch_duration_ms",
            _mean_for_commands(commands, lambda row: row.get("backend") == "marker_fixture" and row.get("action") == "MARKER_TOUCH"),
            "marker_fixture.commands[MARKER_TOUCH].duration_ms",
            "Mean marker touch lifecycle duration in the local fixture.",
        ),
        "marker_delete_duration_ms": lambda: _duration_row(
            "marker_delete_duration_ms",
            _metric_mean(marker_fixture, "delete_duration_ms"),
            "marker_fixture.special_metrics.delete_duration_ms.mean",
            "Mean marker delete lifecycle duration in the local fixture.",
        ),
        "dummy_start_to_running_ms": lambda: _duration_row(
            "dummy_start_to_running_ms",
            _metric_mean(dummy_fixture, "start_to_running_ms"),
            "dummy_fixture.special_metrics.start_to_running_ms.mean",
            "Mean dummy start-to-running duration in the local fixture.",
        ),
        "dummy_stop_to_stopped_ms": lambda: _duration_row(
            "dummy_stop_to_stopped_ms",
            _metric_mean(dummy_fixture, "stop_to_stopped_ms"),
            "dummy_fixture.special_metrics.stop_to_stopped_ms.mean",
            "Mean dummy stop-to-stopped duration in the local fixture.",
        ),
        "dummy_restart_duration_ms": lambda: _duration_row(
            "dummy_restart_duration_ms",
            _metric_mean(dummy_fixture, "restart_duration_ms"),
            "dummy_fixture.special_metrics.restart_duration_ms.mean",
            "Mean dummy restart lifecycle duration in the local fixture.",
        ),
        "dummy_cleanup_duration_ms": lambda: _duration_row(
            "dummy_cleanup_duration_ms",
            _metric_mean(dummy_fixture, "cleanup_duration_ms"),
            "dummy_fixture.special_metrics.cleanup_duration_ms.mean",
            "Mean dummy cleanup duration in the local fixture.",
        ),
        "lifecycle_completion_rate": lambda: _rate_row(
            "lifecycle_completion_rate",
            _safe_rate(totals.get("completed_command_count"), totals.get("command_count")),
            "totals.completed_command_count / totals.command_count",
            "Completed command ratio.",
        ),
        "timeout_rate": lambda: _rate_row(
            "timeout_rate",
            _safe_rate(totals.get("timeout_event_count"), totals.get("command_count")),
            "totals.timeout_event_count / totals.command_count",
            "Timeout event ratio per command.",
        ),
        "orphan_rate": lambda: _rate_row(
            "orphan_rate",
            _safe_rate(totals.get("orphan_event_count"), totals.get("command_count")),
            "totals.orphan_event_count / totals.command_count",
            "Orphan event ratio per command.",
        ),
        "real_actuation_true_count": lambda: _row(
            "real_actuation_true_count",
            totals.get("real_actuation_true_count"),
            "count",
            totals.get("real_actuation_true_count") is not None,
            "totals.real_actuation_true_count",
            "Must remain zero.",
        ),
    }


def _duration_row(variable: str, value: Any, source: str, notes: str) -> dict[str, Any]:
    return _row(variable, value, "ms", value is not None, source, notes)


def _rate_row(variable: str, value: Any, source: str, notes: str) -> dict[str, Any]:
    return _row(variable, value, "ratio", value is not None, source, notes)


def _row(variable: str, value: Any, unit: str, available: bool, source: str, notes: str) -> dict[str, Any]:
    return {
        "variable": variable,
        "value": _round_if_number(value),
        "unit": unit,
        "available": bool(available),
        "source": source,
        "notes": notes if available else f"Unavailable: {notes}",
    }


def _metric_mean(backend: dict[str, Any], metric_name: str) -> float | None:
    metric = backend.get("special_metrics", {}).get(metric_name)
    if not isinstance(metric, dict):
        return None
    value = metric.get("mean_duration_ms")
    return float(value) if value is not None else None


def _mean_for_commands(commands: list[dict[str, Any]], predicate: Any) -> float | None:
    values = [row.get("duration_ms") for row in commands if predicate(row) and row.get("duration_ms") is not None]
    stats = duration_stats(values)
    return stats["mean_duration_ms"]


def _safe_rate(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return round(float(numerator) / float(denominator), 6)


def _reject_nonzero_real_actuation(summary: dict[str, Any], label: str) -> None:
    count = int(summary.get("totals", {}).get("real_actuation_true_count", 0))
    if count > 0:
        raise ValueError(f"{label} reports real-actuation true count {count}")


def _write_baseline_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["variable", "value", "unit", "available", "source", "notes"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_mapping_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["calibration_variable", "proposed_degraded_sim_parameter", "status", "notes"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _round_if_number(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
