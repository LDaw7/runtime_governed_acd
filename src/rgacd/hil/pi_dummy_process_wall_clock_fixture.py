"""Approved Pi dummy-process wall-clock fixture (bounded local actuation).

This module is the executor the fail-closed preflight has been guarding. It runs
ONE harmless, project-owned dummy process (`scripts/dummy_sandbox_process.py`,
identity-pinned by SHA-256) through a fixed lifecycle and measures real
wall-clock lifecycle timing, for later digital-twin calibration-readiness review.

It is fail-closed: nothing runs unless (1) the fixture-specific approval file is
structurally valid, (2) the target hash matches both the config and the approval,
and (3) the config explicitly enables the fixture. It launches the dummy with a
fixed argv (no shell, no arbitrary command), owns the process via its own handle
(never kills by scanned PID), always attempts cleanup, and detects orphans and
timeouts. It is NOT real HIL: `real_actuation` is always false (a sandbox dummy
lifecycle is not cyber-defence actuation), and it changes no simulator, shield,
reward, or action-space state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import yaml

from rgacd.experiments.config import load_yaml
from rgacd.hil.pi_dummy_process_wall_clock_preflight import (
    APPROVAL_VALID_FOR_PREFLIGHT_REVIEW,
    audit_fixture_approval,
)
from rgacd.results.manifest import create_result_manifest, write_result_manifest


FIXTURE_COMPLETED = "FIXTURE_COMPLETED"
FIXTURE_BLOCKED = "FIXTURE_BLOCKED"
FIXTURE_FAILED = "FIXTURE_FAILED"

LIFECYCLE_ORDER = (
    "START_DUMMY_PROCESS",
    "VERIFY_DUMMY_RUNNING",
    "STOP_DUMMY_PROCESS",
    "VERIFY_DUMMY_STOPPED",
    "CLEANUP_DUMMY_PROCESS",
)

# Terms that must never appear in a fixture event (forbidden capability leakage).
FORBIDDEN_EVENT_TERMS = (
    "systemctl",
    "service_manager",
    "firewall",
    "traffic_control",
    "iptables",
    "gpio",
    "pico",
    "serial",
    "quorum",
    "shell",
    "socket",
    "credential",
    "package_install",
    "public_network",
    "ssh",
    "scp",
)

# Negative-marker keys name a capability only to deny it (validated False), so they
# are excluded from the forbidden-term scan.
_NEGATIVE_MARKER_KEYS = {"shield_dependency", "pico_dependency"}


@dataclass(frozen=True, slots=True)
class FixtureConfig:
    fixture_enabled: bool
    approval_required: bool
    approval_file: Path
    approval_template: Path
    target_path: Path
    target_sha256: str
    sandbox_root: Path
    output_dir: Path
    samples: int
    dummy_duration_seconds: float
    dummy_heartbeat_interval_seconds: float
    dwell_seconds: float
    operation_timeout_seconds: float
    max_run_duration_seconds: float
    max_process_count: int
    real_actuation: bool


@dataclass(frozen=True, slots=True)
class FixtureGate:
    allowed: bool
    reason_codes: list[str]
    checks: list[dict[str, Any]]
    approval_status: str
    approval_id: str | None
    observed_target_sha256: str | None
    approval_target_hash: str | None


@dataclass(frozen=True, slots=True)
class FixtureResult:
    verdict: str
    generated_at: str
    executed: bool
    blocked: bool
    real_actuation: bool
    reason_codes: list[str]
    gate: FixtureGate
    metrics: dict[str, Any]
    trace_ok: bool
    trace_issues: list[str]
    samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "generated_at": self.generated_at,
            "executed": self.executed,
            "blocked": self.blocked,
            "real_actuation": self.real_actuation,
            "reason_codes": list(self.reason_codes),
            "gate": {
                "allowed": self.gate.allowed,
                "reason_codes": list(self.gate.reason_codes),
                "checks": list(self.gate.checks),
                "approval_status": self.gate.approval_status,
                "approval_id": self.gate.approval_id,
                "observed_target_sha256": self.gate.observed_target_sha256,
                "approval_target_hash": self.gate.approval_target_hash,
            },
            "metrics": dict(self.metrics),
            "trace_ok": self.trace_ok,
            "trace_issues": list(self.trace_issues),
            "samples": list(self.samples),
        }


def load_fixture_config(config_path: str | Path) -> FixtureConfig:
    source = Path(config_path)
    data = load_yaml(source)
    if "pi_dummy_process_wall_clock_fixture" in data:
        data = dict(data["pi_dummy_process_wall_clock_fixture"])
    root = _project_root(source)
    return FixtureConfig(
        fixture_enabled=data.get("fixture_enabled") is True,
        approval_required=data.get("approval_required") is not False,
        approval_file=_resolve(data.get("approval_file"), root),
        approval_template=_resolve(data.get("approval_template"), root),
        target_path=_resolve(data.get("target_path"), root),
        target_sha256=str(data.get("target_sha256") or "").strip().lower(),
        sandbox_root=_resolve(data.get("sandbox_root"), root),
        output_dir=_resolve(data.get("output_dir"), root),
        samples=int(data.get("samples") or 5),
        dummy_duration_seconds=float(data.get("dummy_duration_seconds") or 1.0),
        dummy_heartbeat_interval_seconds=float(data.get("dummy_heartbeat_interval_seconds") or 0.05),
        dwell_seconds=float(data.get("dwell_seconds") or 0.1),
        operation_timeout_seconds=float(data.get("operation_timeout_seconds") or 30.0),
        max_run_duration_seconds=float(data.get("max_run_duration_seconds") or 120.0),
        max_process_count=int(data.get("max_process_count") or 1),
        real_actuation=data.get("real_actuation") is True,
    )


def evaluate_fixture_gate(cfg: FixtureConfig, *, today: date | None = None) -> FixtureGate:
    reason_codes: list[str] = []
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, code: str | None = None) -> None:
        checks.append({"name": name, "status": "PASS" if ok else "BLOCKED", "detail": detail})
        if not ok and code:
            reason_codes.append(code)

    add("fixture_enabled", cfg.fixture_enabled, "fixture_enabled must be true to execute", "fixture_disabled")
    add("real_actuation_false", cfg.real_actuation is False, "real_actuation must be false (sandbox dummy, not HIL)", "real_actuation_set")
    add("approval_required", cfg.approval_required is True, "approval_required must be true", "approval_not_required")
    add("max_process_count_one", cfg.max_process_count == 1, "max_process_count must be exactly 1", "max_process_count_invalid")
    add(
        "max_run_duration_bounded",
        0 < cfg.max_run_duration_seconds <= 3600,
        "max_run_duration_seconds must be in (0, 3600]",
        "max_run_duration_invalid",
    )

    approval = audit_fixture_approval(cfg.approval_file, cfg.approval_template, today=today)
    add(
        "approval_valid",
        approval.valid and approval.approval_status == APPROVAL_VALID_FOR_PREFLIGHT_REVIEW,
        f"approval status={approval.approval_status}; errors={approval.errors}",
        "approval_invalid",
    )
    add(
        "approval_path_distinct",
        cfg.approval_file.resolve() != cfg.approval_template.resolve(),
        "approval file must be distinct from the template",
        "approval_is_template",
    )

    observed = _sha256_if_available(cfg.target_path)
    approval_hash = _approval_target_hash(cfg.approval_file)
    add("target_present", observed is not None, f"target {cfg.target_path} must exist", "target_missing")
    add(
        "target_hash_matches_config",
        bool(observed) and observed == cfg.target_sha256,
        "observed target hash must match config target_sha256",
        "target_hash_config_mismatch",
    )
    add(
        "target_hash_matches_approval",
        bool(observed) and observed == approval_hash,
        "observed target hash must match the approved dummy_process_target_hash",
        "target_hash_approval_mismatch",
    )

    allowed = not reason_codes
    return FixtureGate(
        allowed=allowed,
        reason_codes=_dedupe(reason_codes),
        checks=checks,
        approval_status=approval.approval_status,
        approval_id=approval.approval_id,
        observed_target_sha256=observed,
        approval_target_hash=approval_hash,
    )


def run_fixture(config_path: str | Path) -> tuple[FixtureResult, list[dict[str, Any]]]:
    cfg = load_fixture_config(config_path)
    gate = evaluate_fixture_gate(cfg)
    events: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    if not gate.allowed:
        result = FixtureResult(
            verdict=FIXTURE_BLOCKED,
            generated_at=_now(),
            executed=False,
            blocked=True,
            real_actuation=False,
            reason_codes=gate.reason_codes,
            gate=gate,
            metrics=_aggregate_metrics([]),
            trace_ok=True,
            trace_issues=[],
            samples=[],
        )
        return result, events

    cfg.sandbox_root.mkdir(parents=True, exist_ok=True)
    run_id = _run_id()
    wall_deadline = time.monotonic() + cfg.max_run_duration_seconds
    truncated = False
    for index in range(cfg.samples):
        if time.monotonic() >= wall_deadline:
            truncated = True
            break
        sample = _run_one_lifecycle(cfg, run_id, index, events)
        samples.append(sample)

    trace_ok, trace_issues = validate_fixture_trace(events, expected_samples=len(samples))
    metrics = _aggregate_metrics(samples)
    metrics["truncated_by_max_run_duration"] = truncated
    metrics["run_id"] = run_id

    any_failed = any(not s["lifecycle_complete"] for s in samples)
    verdict = FIXTURE_COMPLETED if (samples and not any_failed and trace_ok) else FIXTURE_FAILED
    result = FixtureResult(
        verdict=verdict,
        generated_at=_now(),
        executed=True,
        blocked=False,
        real_actuation=False,
        reason_codes=[] if verdict == FIXTURE_COMPLETED else ["lifecycle_or_trace_incomplete"],
        gate=gate,
        metrics=metrics,
        trace_ok=trace_ok,
        trace_issues=trace_issues,
        samples=samples,
    )
    return result, events


def _run_one_lifecycle(
    cfg: FixtureConfig, run_id: str, index: int, events: list[dict[str, Any]]
) -> dict[str, Any]:
    token = f"{run_id}_s{index}"
    heartbeat_name = f"{token}.heartbeat"
    stop_name = f"{token}.stop"
    heartbeat_file = cfg.sandbox_root / heartbeat_name
    stop_file = cfg.sandbox_root / stop_name

    sample: dict[str, Any] = {
        "run_id": run_id,
        "sample_index": index,
        "process_token": token,
        "start_latency_seconds": None,
        "stop_latency_seconds": None,
        "verify_stopped_latency_seconds": None,
        "cleanup_latency_seconds": None,
        "process_lifetime_seconds": None,
        "timeout_count": 0,
        "orphan_count": 0,
        "cleanup_success": False,
        "lifecycle_complete": False,
        "pid": None,
    }

    proc: subprocess.Popen | None = None
    t_start = time.monotonic()
    try:
        argv = [
            sys.executable,
            str(cfg.target_path),
            "--sandbox-root",
            str(cfg.sandbox_root),
            "--token",
            token,
            "--heartbeat-file",
            heartbeat_name,
            "--stop-file",
            stop_name,
            "--max-runtime-seconds",
            str(cfg.dummy_duration_seconds),
            "--heartbeat-interval-seconds",
            str(cfg.dummy_heartbeat_interval_seconds),
        ]
        # Fixed argv, shell=False: no shell, no arbitrary command.
        proc = subprocess.Popen(argv, shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sample["pid"] = proc.pid
        _emit(events, cfg, "START_DUMMY_PROCESS", token, proc.pid, "ok", "started")

        # VERIFY_DUMMY_RUNNING: owned heartbeat file appears with our token.
        running = _wait_for(
            lambda: _heartbeat_alive(heartbeat_file, token) and proc.poll() is None,
            cfg.operation_timeout_seconds,
        )
        if running:
            t_running = time.monotonic()
            sample["start_latency_seconds"] = round(t_running - t_start, 6)
            _emit(events, cfg, "VERIFY_DUMMY_RUNNING", token, proc.pid, "ok", "owned heartbeat observed")
        else:
            sample["timeout_count"] += 1
            _emit(events, cfg, "VERIFY_DUMMY_RUNNING", token, proc.pid, "timeout", "heartbeat not observed", timeout=True)

        time.sleep(max(0.0, cfg.dwell_seconds))

        # STOP_DUMMY_PROCESS: write the stop-file the dummy polls for (clean stop, cross-platform).
        t_stop_req = time.monotonic()
        stop_file.write_text(f"token={token}\nstop=1\n", encoding="utf-8")
        _emit(events, cfg, "STOP_DUMMY_PROCESS", token, proc.pid, "ok", "stop-file written")

        # VERIFY_DUMMY_STOPPED: owned process exits.
        stopped = _wait_for(lambda: proc.poll() is not None, cfg.operation_timeout_seconds)
        t_stopped = time.monotonic()
        if stopped:
            sample["stop_latency_seconds"] = round(t_stopped - t_stop_req, 6)
            sample["verify_stopped_latency_seconds"] = round(t_stopped - t_stop_req, 6)
            sample["process_lifetime_seconds"] = round(t_stopped - t_start, 6)
            _emit(events, cfg, "VERIFY_DUMMY_STOPPED", token, proc.pid, "ok", "owned process exited")
        else:
            sample["timeout_count"] += 1
            _emit(events, cfg, "VERIFY_DUMMY_STOPPED", token, proc.pid, "timeout", "did not stop in time", timeout=True)
    finally:
        # CLEANUP is always attempted, even on a failed start/verify path.
        t_clean = time.monotonic()
        orphan = _cleanup_owned(proc, heartbeat_file, stop_file, token, cfg.operation_timeout_seconds)
        sample["cleanup_latency_seconds"] = round(time.monotonic() - t_clean, 6)
        sample["orphan_count"] = orphan
        no_owned_files = not heartbeat_file.exists() and not stop_file.exists()
        proc_gone = proc is None or proc.poll() is not None
        sample["cleanup_success"] = bool(no_owned_files and proc_gone)
        _emit(
            events,
            cfg,
            "CLEANUP_DUMMY_PROCESS",
            token,
            sample["pid"],
            "ok" if sample["cleanup_success"] else "incomplete",
            f"cleanup orphan={orphan}",
            cleanup_status="clean" if sample["cleanup_success"] else "incomplete",
            orphan_status="none" if orphan == 0 else "orphan_detected",
        )

    sample["lifecycle_complete"] = bool(
        sample["start_latency_seconds"] is not None
        and sample["stop_latency_seconds"] is not None
        and sample["cleanup_success"]
        and sample["timeout_count"] == 0
        and sample["orphan_count"] == 0
    )
    return sample


def _cleanup_owned(
    proc: subprocess.Popen | None,
    heartbeat_file: Path,
    stop_file: Path,
    token: str,
    timeout: float,
) -> int:
    """Remove only owned state. Terminate ONLY our own handle (never a scanned PID)."""
    orphan = 0
    if proc is not None and proc.poll() is None:
        # Ask once more via stop-file, then terminate our owned handle if needed.
        try:
            if not stop_file.exists():
                stop_file.write_text(f"token={token}\nstop=1\n", encoding="utf-8")
        except OSError:
            pass
        if not _wait_for(lambda: proc.poll() is not None, min(timeout, 5.0)):
            proc.terminate()
            if not _wait_for(lambda: proc.poll() is not None, min(timeout, 5.0)):
                proc.kill()
                proc.wait(timeout=min(timeout, 5.0))
            orphan = 1  # had to force-stop our owned process => count as orphan-handled
    for path in (heartbeat_file, stop_file):
        try:
            if path.exists() and _file_belongs_to_token(path, token):
                path.unlink()
        except OSError:
            pass
    return orphan


def validate_fixture_trace(
    events: list[dict[str, Any]], *, expected_samples: int
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    required_fields = {
        "event_type",
        "timestamp",
        "timestamp_source",
        "timestamp_resolution",
        "monotonic_value",
        "run_id",
        "command_id",
        "fixture_action",
        "fixture_mode",
        "local_sandbox",
        "real_actuation",
        "actor",
        "target_scope",
        "sandbox_root",
        "process_token",
        "approval_status",
        "cleanup_status",
        "orphan_status",
        "shield_dependency",
        "pico_dependency",
    }
    by_token: dict[str, list[str]] = {}
    for ev in events:
        missing = required_fields - set(ev)
        if missing:
            issues.append(f"event missing fields {sorted(missing)}")
        if ev.get("real_actuation") is not False:
            issues.append("event has a positive real_actuation marker")
        if ev.get("shield_dependency") is not False or ev.get("pico_dependency") is not False:
            issues.append("event declares a shield/pico dependency")
        # Scan keys+values for forbidden capability leakage, excluding the explicit
        # negative-marker keys (validated False above) which name capabilities only
        # to deny them.
        scan_ev = {k: v for k, v in ev.items() if k not in _NEGATIVE_MARKER_KEYS}
        blob = json.dumps(scan_ev, sort_keys=True).lower()
        for term in FORBIDDEN_EVENT_TERMS:
            if term in blob:
                issues.append(f"forbidden term '{term}' in event")
        by_token.setdefault(str(ev.get("process_token")), []).append(str(ev.get("fixture_action")))

    if expected_samples and len(by_token) != expected_samples:
        issues.append(f"expected {expected_samples} sample token streams, saw {len(by_token)}")
    for token, actions in by_token.items():
        # Every started sample must reach cleanup, in order.
        if actions and actions[0] != "START_DUMMY_PROCESS":
            issues.append(f"token {token} did not start with START_DUMMY_PROCESS")
        if "CLEANUP_DUMMY_PROCESS" not in actions:
            issues.append(f"token {token} never reached cleanup")
        ordered = [a for a in LIFECYCLE_ORDER if a in actions]
        filtered = [a for a in actions if a in LIFECYCLE_ORDER]
        if filtered != ordered:
            issues.append(f"token {token} lifecycle actions out of order: {actions}")

    return (not issues), _dedupe(issues)


def write_fixture_outputs(
    result: FixtureResult,
    events: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    command: list[str] | None = None,
) -> dict[str, Path]:
    target = Path(output_dir)
    logs_dir = target / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    json_path = target / "pi_dummy_process_wall_clock_fixture_report.json"
    report_path = target / "pi_dummy_process_wall_clock_fixture_report.md"
    events_path = logs_dir / "pi_dummy_process_wall_clock_fixture_events.jsonl"
    timing_csv = target / "pi_dummy_process_wall_clock_timing.csv"
    cleanup_path = target / "pi_dummy_process_wall_clock_cleanup_orphan_report.md"
    trace_path = target / "pi_dummy_process_wall_clock_trace_validation.md"
    claim_path = target / "pi_dummy_process_wall_clock_claim_boundary.md"

    json_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    events_path.write_text("\n".join(json.dumps(e, sort_keys=True) for e in events) + ("\n" if events else ""), encoding="utf-8")
    timing_csv.write_text(_render_timing_csv(result), encoding="utf-8")
    report_path.write_text(_render_report(result), encoding="utf-8")
    cleanup_path.write_text(_render_cleanup_report(result), encoding="utf-8")
    trace_path.write_text(_render_trace_report(result), encoding="utf-8")
    claim_path.write_text(_render_claim_boundary(), encoding="utf-8")

    manifest = create_result_manifest(
        run_name="pi_dummy_process_wall_clock_fixture",
        output_dir=target,
        command=command or [],
        config_path=config_path,
        inputs=[config_path or "", "docs/PI_DUMMY_PROCESS_WALL_CLOCK_APPROVAL.md", "scripts/dummy_sandbox_process.py"],
        generated_files=[json_path, report_path, events_path, timing_csv, cleanup_path, trace_path, claim_path],
        safety_summary={
            "verdict": result.verdict,
            "executed": result.executed,
            "real_actuation": result.real_actuation,
            "trace_ok": result.trace_ok,
            "orphan_count": result.metrics.get("orphan_count_total"),
            "timeout_count": result.metrics.get("timeout_count_total"),
            "cleanup_success_rate": result.metrics.get("cleanup_success_rate"),
        },
        claim_boundary=(
            "Pi-local dummy-process wall-clock lifecycle timing for one project-owned "
            "harmless process. Not real HIL, not service/network/Pico actuation, not "
            "completed digital-twin calibration, not a frozen-paper change."
        ),
        notes=[
            "Bounded local actuation: a sandbox dummy process, not cyber-defence actuation.",
            "real_actuation truth marker is zero for every event.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    return {
        "report_json": json_path,
        "report_md": report_path,
        "events_jsonl": events_path,
        "timing_csv": timing_csv,
        "cleanup_report": cleanup_path,
        "trace_report": trace_path,
        "claim_boundary": claim_path,
        **manifest_paths,
    }


def _aggregate_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    def _vals(key: str) -> list[float]:
        return [s[key] for s in samples if s.get(key) is not None]

    cleanup_attempts = len(samples)
    cleanup_success = sum(1 for s in samples if s.get("cleanup_success"))
    return {
        "samples": len(samples),
        "start_latency_mean_seconds": _mean(_vals("start_latency_seconds")),
        "stop_latency_mean_seconds": _mean(_vals("stop_latency_seconds")),
        "cleanup_latency_mean_seconds": _mean(_vals("cleanup_latency_seconds")),
        "process_lifetime_mean_seconds": _mean(_vals("process_lifetime_seconds")),
        "orphan_count_total": sum(int(s.get("orphan_count", 0)) for s in samples),
        "timeout_count_total": sum(int(s.get("timeout_count", 0)) for s in samples),
        "cleanup_success_rate": round(cleanup_success / cleanup_attempts, 6) if cleanup_attempts else None,
        "lifecycle_complete_count": sum(1 for s in samples if s.get("lifecycle_complete")),
        "host_clock_source": "time.monotonic (durations) + time.time UTC (wall timestamps)",
        "host_clock_resolution_seconds": time.get_clock_info("monotonic").resolution,
        "platform": sys.platform,
    }


def _render_timing_csv(result: FixtureResult) -> str:
    header = (
        "run_id,sample_index,process_token,action,measured_duration_seconds,units,"
        "timeout_flag,cleanup_status,admissible_for_calibration"
    )
    rows = [header]
    action_keys = [
        ("START_DUMMY_PROCESS", "start_latency_seconds"),
        ("STOP_DUMMY_PROCESS", "stop_latency_seconds"),
        ("CLEANUP_DUMMY_PROCESS", "cleanup_latency_seconds"),
        ("PROCESS_LIFETIME", "process_lifetime_seconds"),
    ]
    for s in result.samples:
        admissible = bool(s.get("lifecycle_complete"))
        for action, key in action_keys:
            val = s.get(key)
            rows.append(
                f"{s['run_id']},{s['sample_index']},{s['process_token']},{action},"
                f"{'' if val is None else val},seconds,"
                f"{str(s.get('timeout_count', 0) > 0).lower()},"
                f"{'clean' if s.get('cleanup_success') else 'incomplete'},"
                f"{str(admissible).lower()}"
            )
    return "\n".join(rows) + "\n"


def _render_report(result: FixtureResult) -> str:
    m = result.metrics
    lines = [
        "# Pi Dummy-Process Wall-Clock Fixture Report",
        "",
        "Bounded local actuation: real lifecycle timing for one project-owned harmless dummy process.",
        "",
        f"- Verdict: `{result.verdict}`",
        f"- Executed: `{str(result.executed).lower()}`",
        f"- Blocked: `{str(result.blocked).lower()}`",
        f"- Real actuation: `{str(result.real_actuation).lower()}`",
        f"- Trace validation passed: `{str(result.trace_ok).lower()}`",
        f"- Samples: `{m.get('samples')}`",
        f"- Start latency mean (s): `{m.get('start_latency_mean_seconds')}`",
        f"- Stop latency mean (s): `{m.get('stop_latency_mean_seconds')}`",
        f"- Cleanup latency mean (s): `{m.get('cleanup_latency_mean_seconds')}`",
        f"- Process lifetime mean (s): `{m.get('process_lifetime_mean_seconds')}`",
        f"- Orphan count total: `{m.get('orphan_count_total')}`",
        f"- Timeout count total: `{m.get('timeout_count_total')}`",
        f"- Cleanup success rate: `{m.get('cleanup_success_rate')}`",
        f"- Host clock source: `{m.get('host_clock_source')}`",
        f"- Host clock resolution (s): `{m.get('host_clock_resolution_seconds')}`",
        f"- Platform: `{m.get('platform')}`",
        "",
        "## Claim Boundary",
        "",
        "Pi-local dummy-process wall-clock lifecycle timing only. Not real HIL, not "
        "service/network/Pico actuation, not completed digital-twin calibration, not a "
        "frozen-paper change. `real_actuation` is zero for every event.",
        "",
    ]
    return "\n".join(lines)


def _render_cleanup_report(result: FixtureResult) -> str:
    lines = [
        "# Pi Dummy-Process Wall-Clock Cleanup / Orphan Report",
        "",
        f"- Orphan count total: `{result.metrics.get('orphan_count_total')}`",
        f"- Timeout count total: `{result.metrics.get('timeout_count_total')}`",
        f"- Cleanup success rate: `{result.metrics.get('cleanup_success_rate')}`",
        "",
        "## Per-sample",
        "",
    ]
    for s in result.samples:
        lines.append(
            f"- token `{s['process_token']}`: cleanup_success=`{str(s.get('cleanup_success')).lower()}` "
            f"orphan=`{s.get('orphan_count')}` timeouts=`{s.get('timeout_count')}`"
        )
    return "\n".join(lines) + "\n"


def _render_trace_report(result: FixtureResult) -> str:
    lines = [
        "# Pi Dummy-Process Wall-Clock Trace Validation",
        "",
        f"- Trace validation passed: `{str(result.trace_ok).lower()}`",
        "",
        "## Issues",
        "",
    ]
    lines.extend([f"- `{issue}`" for issue in result.trace_issues] or ["- None."])
    return "\n".join(lines) + "\n"


def _render_claim_boundary() -> str:
    return (
        "# Pi Dummy-Process Wall-Clock Claim Boundary\n\n"
        "This evidence is Pi-local dummy-process wall-clock lifecycle timing for one\n"
        "project-owned harmless process. It is NOT real HIL evidence, NOT service /\n"
        "network / firewall / traffic-control / GPIO / Pico / quorum actuation, NOT\n"
        "completed digital-twin calibration, and NOT a change to the frozen MVP. The\n"
        "real-actuation truth-marker count is zero.\n"
    )


# --- helpers ---------------------------------------------------------------

def _emit(
    events: list[dict[str, Any]],
    cfg: FixtureConfig,
    action: str,
    token: str,
    pid: int | None,
    status: str,
    detail: str,
    *,
    timeout: bool = False,
    cleanup_status: str = "pending",
    orphan_status: str = "unknown",
) -> None:
    events.append(
        {
            "event_type": "pi_dummy_process_lifecycle",
            "timestamp": _now(),
            "timestamp_source": "time.time UTC",
            "timestamp_resolution": time.get_clock_info("monotonic").resolution,
            "monotonic_value": round(time.monotonic(), 6),
            "run_id": token.rsplit("_s", 1)[0],
            "command_id": f"{token}:{action}",
            "fixture_action": action,
            "fixture_mode": "approved_bounded_local",
            "local_sandbox": True,
            "real_actuation": False,
            "actor": "pi_dummy_process_wall_clock_fixture",
            "target_scope": "pi_local_project_owned_dummy_process_only",
            "sandbox_root": str(cfg.sandbox_root),
            "process_token": token,
            "pid": pid,
            "allowed_executable_identity": cfg.target_sha256,
            "dummy_target_hash": cfg.target_sha256,
            "timeout_seconds": cfg.operation_timeout_seconds,
            "approval_status": "approved",
            "readiness_status": "approved_bounded",
            "status": status,
            "detail": detail,
            "timeout": timeout,
            "cleanup_status": cleanup_status,
            "orphan_status": orphan_status,
            "shield_dependency": False,
            "pico_dependency": False,
        }
    )


def _wait_for(predicate, timeout_seconds: float, poll: float = 0.01) -> bool:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    return predicate()


def _heartbeat_alive(heartbeat_file: Path, token: str) -> bool:
    try:
        return heartbeat_file.exists() and f"token={token}" in heartbeat_file.read_text(encoding="utf-8")
    except OSError:
        return False


def _file_belongs_to_token(path: Path, token: str) -> bool:
    if path.name.startswith(token + "."):
        return True
    try:
        return f"token={token}" in path.read_text(encoding="utf-8")
    except OSError:
        return False


def _approval_target_hash(approval_file: Path) -> str | None:
    try:
        text = approval_file.read_text(encoding="utf-8")
    except OSError:
        return None
    for block in re.findall(r"```(?:yaml|yml)\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        try:
            data = yaml.safe_load(block)
        except yaml.YAMLError:
            continue
        if isinstance(data, dict) and data.get("dummy_process_target_hash"):
            return str(data["dummy_process_target_hash"]).strip().lower()
    return None


def _sha256_if_available(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _project_root(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return Path.cwd().resolve()


def _resolve(value: Any, root: Path) -> Path:
    path = Path(str(value or ""))
    return path if path.is_absolute() else root / path


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
