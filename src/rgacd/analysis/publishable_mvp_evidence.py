"""Publishable-MVP evidence pack generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import re
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest


EXPECTED_VERDICT = (
    "Publishable MVP feasible with strict scope control. Pi blocked/default parity timing evidence is available, "
    "but real HIL actuation evidence and completed digital-twin calibration remain missing."
)
READY_FOR_DRY_RUN_ONLY = "READY_FOR_DRY_RUN_ONLY"
READY_FOR_REAL_ACTUATION = "READY_FOR_REAL_ACTUATION"
PENDING_PI_EVIDENCE = "pending_pi_evidence"
PENDING_PI_RESULTS = "pending_pi_results"
PARTIAL_PI_TIMING_AVAILABLE = "partial_blocked_default_pi_timing_available_calibration_incomplete"
PI_COMPARISON_AVAILABLE = "pi_comparison_available_calibration_not_applied"


DEFAULT_EVIDENCE_PATHS: dict[str, str] = {
    "pico_shadow_witness_integration": "results/hil_dry_run/pico_shadow_witness_integration/",
    "pico_shadow_witness_fault_profiles": "results/hil_dry_run/pico_shadow_witness_fault_profiles/",
    "pico_witness_dry_run_live": "results/hil_dry_run/pico_witness_dry_run_live/",
    "pico_shadow_witness_integration_live": "results/hil_dry_run/pico_shadow_witness_integration_live/",
    "hil_readiness_gate": "results/hil_readiness_gate/",
    "hil_approval_check": "results/hil_approval_check/",
    "guarded_noop": "results/real_hil_guarded_noop/",
    "local_sandbox_marker_default": "results/local_sandbox_marker_backend/",
    "local_sandbox_marker_fixture": "results/local_sandbox_marker_backend_test_fixture/",
    "local_dummy_process_default": "results/local_dummy_process_backend/",
    "local_dummy_process_fixture": "results/local_dummy_process_backend_test_fixture/",
    "lifecycle_timing": "results/lifecycle_timing/",
    "pi_lifecycle_timing": "results/pi_lifecycle_timing/",
    "lifecycle_timing_comparison": "results/lifecycle_timing_comparison/",
    "primary_results_synthesis": "results/primary_results_synthesis/",
    "shield_component_ablation": "results/shield_component_ablation/",
    "v5a_activation_stress_test": "results/v5a_activation_stress_test/",
    "digital_twin_calibration_scaffold": "results/digital_twin_calibration_scaffold/",
    "pi_local_parity_suite": "results/pi_local_parity_suite/",
}


@dataclass(slots=True)
class EvidencePackConfig:
    output_dir: Path
    project_title: str
    evidence_sources: list[str]
    claim_boundaries: list[str]
    required_absent_files: list[Path]
    required_safety_invariants: list[str]
    evidence_paths: dict[str, Path] = field(default_factory=dict)


def load_evidence_pack_config(config_path: str | Path) -> EvidencePackConfig:
    raw = load_yaml(config_path)
    paths = {name: Path(value) for name, value in raw.get("evidence_paths", {}).items()}
    for name, value in DEFAULT_EVIDENCE_PATHS.items():
        paths.setdefault(name, Path(value))
    return EvidencePackConfig(
        output_dir=Path(raw.get("output_dir", "results/publishable_mvp_evidence_pack/")),
        project_title=str(raw.get("project_title", "Runtime-Governed Autonomous Cyber Defence")),
        evidence_sources=[str(item) for item in raw.get("evidence_sources", [])],
        claim_boundaries=[str(item) for item in raw.get("claim_boundaries", [])],
        required_absent_files=[Path(item) for item in raw.get("required_absent_files", [])],
        required_safety_invariants=[str(item) for item in raw.get("required_safety_invariants", [])],
        evidence_paths=paths,
    )


def build_publishable_mvp_evidence_pack(config: EvidencePackConfig) -> dict[str, Any]:
    _check_required_absent_files(config.required_absent_files)
    scan = scan_included_json_for_real_actuation(config)
    if scan["real_actuation_truth_count"] > 0:
        raise ValueError(f"Evidence pack input contains {scan['real_actuation_truth_count']} real-actuation truth markers.")

    extracted = {source: extract_source_summary(source, config.evidence_paths.get(source, Path(source))) for source in config.evidence_sources}
    readiness = extracted.get("hil_readiness_gate", {})
    approval = extracted.get("hil_approval_check", {})
    calibration = extracted.get("digital_twin_calibration_scaffold", {})
    lifecycle_comparison = _load_lifecycle_comparison(config)

    _enforce_governance_invariants(readiness, approval, calibration)

    stage_rows = stage_status_rows(extracted)
    claim_rows = evidence_to_claim_rows()
    missing_rows = missing_evidence_rows(extracted, lifecycle_comparison)
    next_rows = next_steps_rows()
    risk_rows = reviewer_risk_rows()
    completed_count = sum(1 for row in stage_rows if row["status"].startswith("complete"))

    return {
        "generated_at": _now(),
        "project_title": config.project_title,
        "executive_verdict": EXPECTED_VERDICT,
        "completed_evidence_count": completed_count,
        "evidence_sources": extracted,
        "claim_boundaries": list(config.claim_boundaries),
        "required_safety_invariants": list(config.required_safety_invariants),
        "scan_summary": scan,
        "stage_status_table": stage_rows,
        "evidence_to_claim_matrix": claim_rows,
        "missing_evidence_table": missing_rows,
        "next_steps_table": next_rows,
        "reviewer_risk_register": risk_rows,
        "recommended_next_step": "Review the partial desktop-vs-Pi blocked/default timing deltas, keep calibration incomplete, and decide whether a separate calibration task is justified.",
        "paper_results_skeleton": paper_results_skeleton(config.project_title, stage_rows),
        "safety_boundary": {
            "pi_access_used_by_generator": False,
            "pi_local_parity_execution_claimed": _pi_parity_passed(extracted.get("pi_local_parity_suite", {})),
            "pi_lifecycle_timing_claimed": extracted.get("pi_lifecycle_timing", {}).get("status") == "available_pi_blocked_default",
            "real_hil_actuation_implemented": False,
            "real_hil_actuation_run": False,
            "simulator_parameters_changed": False,
            "approval_file_absent": True,
            "pico_votes_shadow_only": True,
            "quorum_enforcement_implemented": False,
        },
    }


def extract_source_summary(source: str, root: Path) -> dict[str, Any]:
    if not root.exists():
        return {"source": source, "path": str(root), "status": "missing", "available": False}
    if source == "pico_shadow_witness_integration":
        return _pico_summary(source, root, integration=True)
    if source == "pico_shadow_witness_fault_profiles":
        return _pico_summary(source, root, integration=False)
    if source == "pico_witness_dry_run_live":
        return _pico_direct_summary(source, root)
    if source == "pico_shadow_witness_integration_live":
        data = _pico_summary(source, root, integration=True)
        data["claim_boundary"] = "Refreshed live all-SAFE Pico shadow logging; no vote affects actions."
        return data
    if source == "hil_readiness_gate":
        data = _load_json(root / "hil_readiness_report.json") or {}
        checks = data.get("checks", [])
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "verdict": data.get("verdict"),
            "approval_status": data.get("approval_status"),
            "real_actuation_blocked": data.get("real_actuation_blocked"),
            "failures": data.get("failure_count"),
            "warnings": data.get("warning_count"),
            "local_sandbox_ladder_checks": sum(1 for row in checks if "local_sandbox" in str(row.get("name", "")) or "guarded_noop" in str(row.get("name", ""))),
        }
    if source == "hil_approval_check":
        data = _load_json(root / "hil_approval_report.json") or {}
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "approval_file_exists": data.get("approval_file_exists"),
            "template_detected": data.get("template_detected"),
            "approval_status": data.get("approval_status"),
            "approval_valid": data.get("valid"),
        }
    if source == "guarded_noop":
        data = _load_json(root / "real_hil_guarded_noop_report.json") or {}
        trace = _trace_summary(root / "trace_validation.json")
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "commands": data.get("command_count"),
            "blocked_commands": len(data.get("blocked_actions", [])),
            "real_actuation_true_count": _real_count_from_report(data),
            "trace_validation": trace,
        }
    if source in {"local_sandbox_marker_default", "local_sandbox_marker_fixture"}:
        data = _load_json(root / "local_sandbox_marker_backend_report.json") or {}
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "commands": data.get("command_count"),
            "blocked_commands": len(data.get("blocked_actions", [])),
            "local_sandbox_action_count": data.get("local_sandbox_action_event_count"),
            "final_sandbox_files": data.get("sandbox_files_after_run"),
            "real_actuation_true_count": _real_count_from_report(data),
            "trace_validation": _trace_summary(root / "trace_validation.json"),
        }
    if source in {"local_dummy_process_default", "local_dummy_process_fixture"}:
        data = _load_json(root / "local_dummy_process_backend_report.json") or {}
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "commands": data.get("command_count"),
            "blocked_commands": len(data.get("blocked_actions", [])),
            "starts": data.get("process_start_count"),
            "stops": data.get("process_stop_count"),
            "cleanup": data.get("process_cleanup_count"),
            "orphans": data.get("orphan_count"),
            "process_running_after_run": data.get("process_running_after_run"),
            "local_sandbox_action_count": data.get("local_sandbox_action_event_count"),
            "real_actuation_true_count": _real_count_from_report(data),
            "trace_validation": _trace_summary(root / "trace_validation.json"),
            "caveat": "Optional host-wide Windows process query was denied and is not used as evidence.",
        }
    if source == "lifecycle_timing":
        data = _load_json(root / "lifecycle_timing_summary.json") or {}
        totals = data.get("totals", {})
        backends = data.get("backends", {})
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "backends_analysed": totals.get("backend_count"),
            "command_count": totals.get("command_count"),
            "event_count": totals.get("event_count"),
            "incomplete_lifecycle_count": totals.get("incomplete_command_count"),
            "unsafe_dependency_count": totals.get("unsafe_dependency_count"),
            "real_actuation_true_count": totals.get("real_actuation_true_count"),
            "timing_interpretation": data.get("timing_interpretation"),
            "duration_summaries": {
                name: {
                    "mean_ms": row.get("mean_duration_ms"),
                    "median_ms": row.get("median_duration_ms"),
                    "p95_ms": row.get("p95_duration_ms"),
                }
                for name, row in backends.items()
            },
        }
    if source == "pi_lifecycle_timing":
        data = _load_json(root / "lifecycle_timing_summary.json") or {}
        if not data:
            return {"source": source, "path": str(root), "status": "missing_or_pending", "pi_timing_status": "pending"}
        totals = data.get("totals", {})
        backends = data.get("backends", {})
        summary_type = data.get("summary_type")
        status = "available_pi_blocked_default" if summary_type == "pi_blocked_default_parity_lifecycle_timing" else "available_pi_requires_review"
        return {
            "source": source,
            "path": str(root),
            "status": status,
            "pi_timing_status": "available_blocked_default" if status == "available_pi_blocked_default" else "requires_review",
            "summary_type": summary_type,
            "source_scope": data.get("source_scope"),
            "timing_interpretation": data.get("timing_interpretation"),
            "backends_analysed": totals.get("backend_count"),
            "command_count": totals.get("command_count"),
            "event_count": totals.get("event_count"),
            "incomplete_lifecycle_count": totals.get("incomplete_command_count"),
            "unsafe_dependency_count": totals.get("unsafe_dependency_count"),
            "real_actuation_true_count": totals.get("real_actuation_true_count"),
            "desktop_only_backends": data.get("desktop_only_backends", []),
            "duration_summaries": {
                name: {
                    "mean_ms": row.get("mean_duration_ms"),
                    "median_ms": row.get("median_duration_ms"),
                    "p95_ms": row.get("p95_duration_ms"),
                }
                for name, row in backends.items()
            },
        }
    if source == "lifecycle_timing_comparison":
        data = _load_lifecycle_comparison_from_path(root)
        if not data:
            return {"source": source, "path": str(root), "status": "missing_or_pending", "comparison_status": PENDING_PI_RESULTS}
        return {
            "source": source,
            "path": str(root),
            "status": "available" if data.get("status") == "compared" else str(data.get("status") or "available"),
            "comparison_status": data.get("status"),
            "timing_interpretation": data.get("timing_interpretation"),
            "zero_delta_explanation": data.get("zero_delta_explanation"),
            "common_backends": data.get("common_backends", []),
            "desktop_only_backends": data.get("desktop_only_backends", []),
            "pi_only_backends": data.get("pi_only_backends", []),
            "real_actuation_true_count": data.get("real_actuation_true_count"),
            "comparison_count": len(data.get("comparisons", [])),
            "scope_note": data.get("scope_note"),
        }
    if source == "primary_results_synthesis":
        data = _load_json(root / "primary_results_synthesis.json") or {}
        return {
            "source": source,
            "path": str(root),
            "status": "available" if data else "missing_report",
            "primary_findings": len(data.get("primary_findings", [])),
            "episode_count": data.get("episode_count"),
            "claim_boundary": (
                "Paper-oriented deterministic simulation synthesis; action-class budgets drive the primary "
                "candidate trade-off and v5a is niche-useful but masked in candidate."
            ),
            "real_actuation_true_count": data.get("real_actuation_true_count"),
        }
    if source == "shield_component_ablation":
        data = _load_json(root / "component_ablation_report.json") or {}
        effects = data.get("component_effects", [])
        attack = _component_effect(effects, "security.attack_success_rate")
        exposure = _component_effect(effects, "security.exposure_duration")
        return {
            "source": source,
            "path": str(root),
            "status": "available" if data else "missing_report",
            "episode_count": data.get("episode_count") or data.get("run_count"),
            "attack_success_driver": attack.get("driver"),
            "attack_success_v1_minus_v0": attack.get("v1_minus_v0"),
            "attack_success_v5a_minus_v0": attack.get("v5a_minus_v0"),
            "attack_success_candidate_minus_v0": attack.get("candidate_minus_v0"),
            "exposure_driver": exposure.get("driver"),
            "exposure_v1_minus_v0": exposure.get("v1_minus_v0"),
            "exposure_v5a_minus_v0": exposure.get("v5a_minus_v0"),
            "exposure_candidate_minus_v0": exposure.get("candidate_minus_v0"),
            "real_actuation_true_count": data.get("real_actuation_true_count"),
        }
    if source == "v5a_activation_stress_test":
        data = _load_json(root / "v5a_activation_stress_report.json") or {}
        interpretation = data.get("interpretation", {})
        natural = data.get("natural_stress_scenario", {})
        return {
            "source": source,
            "path": str(root),
            "status": "available" if data else "missing_report",
            "episode_count": data.get("episode_count"),
            "natural_stress_scenario_exists": natural.get("exists"),
            "delayed_actions_queued": natural.get("delayed_actions_queued_total"),
            "standalone_v5a_activation_signal": interpretation.get("standalone_v5a_activation_signal"),
            "candidate_v5a_activation_signal": interpretation.get("candidate_v5a_activation_signal"),
            "candidate_vs_v1_divergence_count": interpretation.get("candidate_vs_v1_divergence_count"),
            "status_interpretation": interpretation.get("status"),
            "real_actuation_true_count": data.get("real_actuation_true_count"),
        }
    if source == "digital_twin_calibration_scaffold":
        data = _load_json(root / "digital_twin_calibration_scaffold_report.json") or {}
        return {
            "source": source,
            "path": str(root),
            "status": "available",
            "local_baseline_status": data.get("local_baseline_status"),
            "pi_evidence_status": data.get("pi_evidence_status"),
            "pi_timing_scope": data.get("pi_timing_scope"),
            "timing_interpretation": data.get("timing_interpretation"),
            "calibration_status": data.get("calibration_status"),
            "calibration_complete": data.get("calibration_complete"),
            "variables_available": len(data.get("available_local_variables", [])),
            "variables_unavailable": len(data.get("unavailable_local_variables", [])),
            "proposed_mappings": [
                f"{row.get('calibration_variable')} -> {row.get('proposed_degraded_sim_parameter')}"
                for row in data.get("proposed_future_mappings", [])
            ],
        }
    if source == "pi_local_parity_suite":
        data = _load_json(root / "pi_local_parity_report.json")
        if not data:
            return {"source": source, "path": str(root), "status": "missing_or_pending", "pi_execution_status": "pending"}
        platform_system = data.get("platform", {}).get("system")
        passed = not data.get("failures")
        readiness_verdict = str(data.get("readiness_verdict", ""))
        pi_execution_status = "pending"
        status = "available_local_packaging"
        if platform_system == "Linux" and passed and readiness_verdict == "PI_PARITY_READY_BLOCKED_DEFAULT":
            pi_execution_status = "passed_blocked_default"
            status = "available_pi_blocked_default"
        elif platform_system == "Linux":
            pi_execution_status = "failed_or_requires_review"
            status = "available_pi_requires_review"
        return {
            "source": source,
            "path": str(root),
            "status": status,
            "local_suite_status": "passed" if passed else "failed",
            "pi_execution_status": pi_execution_status,
            "readiness_verdict": readiness_verdict,
            "steps_run_locally": data.get("steps", []),
            "steps_not_run": ["marker_fixture", "dummy_fixture", "Pico", "quorum", "real HIL"],
            "real_actuation_true_count": data.get("real_actuation_true_count"),
        }
    return {"source": source, "path": str(root), "status": "available", "note": "No extractor defined."}


def scan_included_json_for_real_actuation(config: EvidencePackConfig) -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    scanned_files = 0
    for source in config.evidence_sources:
        root = config.evidence_paths.get(source)
        if not root or not root.exists():
            continue
        for path in _json_like_files(root):
            scanned_files += 1
            if path.suffix.lower() == ".jsonl":
                hits.extend(_scan_jsonl(path))
            else:
                data = _load_json(path)
                if data is not None:
                    count = _real_actuation_truth_count(data)
                    if count:
                        hits.append({"path": str(path), "count": count})
    return {"json_files_scanned": scanned_files, "real_actuation_truth_count": sum(row["count"] for row in hits), "hits": hits}


def stage_status_rows(extracted: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _stage("Deterministic shield simulation", "complete", "simulation", "results/shield_selection_matrix/", "Simulator trade-offs only."),
        _stage("PPO shield-in-loop simulation", "complete", "simulation", "results/ppo_policy_evaluation/shield_in_loop_cross_eval_10seed/", "PPO/shield simulation only."),
        _stage("HIL dry-run actuator bridge", "complete", "dry-run", "results/hil_dry_run/", "No real actuation."),
        _stage("Pico shadow integration", _status_from(extracted, "pico_shadow_witness_integration"), "dry-run hardware observability", extracted.get("pico_shadow_witness_integration", {}).get("path"), "Pico votes shadow-only."),
        _stage("Pico fault profiles", _status_from(extracted, "pico_shadow_witness_fault_profiles"), "controlled dry-run fault injection", extracted.get("pico_shadow_witness_fault_profiles", {}).get("path"), "Not quorum control evidence."),
        _stage("Live Pico direct dry-run", _status_from(extracted, "pico_witness_dry_run_live"), "refreshed dry-run serial telemetry", extracted.get("pico_witness_dry_run_live", {}).get("path"), "Live Pico votes shadow-only."),
        _stage("Live Pico shadow integration", _status_from(extracted, "pico_shadow_witness_integration_live"), "refreshed dry-run hardware observability", extracted.get("pico_shadow_witness_integration_live", {}).get("path"), "Live Pico votes shadow-only; not quorum control."),
        _stage("HIL readiness gate", _status_from(extracted, "hil_readiness_gate"), "governance", extracted.get("hil_readiness_gate", {}).get("path"), "Blocks real actuation."),
        _stage("Approval parser/enforcer", _status_from(extracted, "hil_approval_check"), "governance", extracted.get("hil_approval_check", {}).get("path"), "Approval missing."),
        _stage("Guarded no-op", _status_from(extracted, "guarded_noop"), "local lifecycle", extracted.get("guarded_noop", {}).get("path"), "No state-changing actuation."),
        _stage("Marker backend", _status_from(extracted, "local_sandbox_marker_fixture"), "local filesystem lifecycle", extracted.get("local_sandbox_marker_fixture", {}).get("path"), "Project sandbox only."),
        _stage("Dummy-process backend", _status_from(extracted, "local_dummy_process_fixture"), "local process lifecycle", extracted.get("local_dummy_process_fixture", {}).get("path"), "Project-owned dummy process only."),
        _stage("Lifecycle timing", _status_from(extracted, "lifecycle_timing"), "local timing analysis", extracted.get("lifecycle_timing", {}).get("path"), "Desktop/local baseline only."),
        _stage("Pi blocked/default lifecycle-ordering evidence", _status_from(extracted, "pi_lifecycle_timing"), "Pi blocked/default lifecycle-ordering analysis", extracted.get("pi_lifecycle_timing", {}).get("path"), "Blocked/default parity lifecycle ordering only; marker/dummy fixtures are desktop-only."),
        _stage("Desktop-vs-Pi lifecycle comparison", _status_from(extracted, "lifecycle_timing_comparison"), "transfer timing comparison", extracted.get("lifecycle_timing_comparison", {}).get("path"), "Common blocked/default backends only; not calibration."),
        _stage("Primary shield results synthesis", _status_from(extracted, "primary_results_synthesis"), "deterministic simulation synthesis", extracted.get("primary_results_synthesis", {}).get("path"), "Action-class-budget-dominant trade-off; v5a niche-useful but masked in candidate."),
        _stage("Shield component ablation", _status_from(extracted, "shield_component_ablation"), "component mechanism analysis", extracted.get("shield_component_ablation", {}).get("path"), "Bounded decomposition only; no optimality claim."),
        _stage("V5a activation stress test", _status_from(extracted, "v5a_activation_stress_test"), "lifecycle-stress diagnostic", extracted.get("v5a_activation_stress_test", {}).get("path"), "Niche standalone v5a signal; not primary-result driver."),
        _stage("Digital-twin calibration scaffold", _status_from(extracted, "digital_twin_calibration_scaffold"), "analysis scaffold", extracted.get("digital_twin_calibration_scaffold", {}).get("path"), "Calibration incomplete; no simulator parameters changed."),
        _stage(
            "Pi-local parity execution",
            "complete" if _pi_parity_passed(extracted.get("pi_local_parity_suite", {})) else "pending",
            "blocked/default Pi evidence",
            extracted.get("pi_local_parity_suite", {}).get("path"),
            "Passed blocked/default path on Pi." if _pi_parity_passed(extracted.get("pi_local_parity_suite", {})) else "Not yet passed on Pi.",
        ),
        _stage("Real HIL actuation", "blocked", "missing evidence", "none", "Not implemented or approved."),
    ]


def evidence_to_claim_rows() -> list[dict[str, str]]:
    return [
        {"evidence": "Deterministic simulation", "valid_claim": "Shield/runtime-governance trade-offs in simulation.", "invalid_claim": "Hardware or OT safety."},
        {"evidence": "PPO simulation", "valid_claim": "PPO/shield interaction can be evaluated in simulation.", "invalid_claim": "PPO is safe under HIL."},
        {"evidence": "Pico shadow integration", "valid_claim": "Pico votes and latency can be logged in shadow mode.", "invalid_claim": "Pico votes control actions."},
        {"evidence": "Pico fault profiles", "valid_claim": "Non-all-SAFE witness accounting and validation are exercised.", "invalid_claim": "Real witness discrimination or quorum control."},
        {"evidence": "Live Pico dry-run refresh", "valid_claim": "Connected Pico witnesses remain visible, discoverable, queryable, and trace-clean in dry-run/shadow mode.", "invalid_claim": "Pico quorum control or real HIL actuation."},
        {"evidence": "Readiness and approval gates", "valid_claim": "Governance state is machine-audited and approval remains missing.", "invalid_claim": "Real HIL is approved."},
        {"evidence": "Local sandbox ladder", "valid_claim": "No-op, marker, and dummy lifecycle scaffolds work locally.", "invalid_claim": "Real network/security actuation."},
        {"evidence": "Lifecycle timing", "valid_claim": "Desktop/local and blocked/default Pi lifecycle ordering and sequence-timestamp durations are summarised where copied-back logs exist.", "invalid_claim": "Measured wall-clock Pi latency, real HIL timing, fixture timing on Pi, or calibrated digital-twin evidence."},
        {"evidence": "Primary shield synthesis and component ablations", "valid_claim": "The tested candidate's primary attack-success/exposure trade-off is action-class-budget dominant; v5a is present and niche-useful standalone but masked in candidate.", "invalid_claim": "Universal candidate superiority, optimal shield design, or v5a driving the primary result."},
        {"evidence": "Digital-twin scaffold", "valid_claim": "Calibration variables and transfer-error machinery are defined.", "invalid_claim": "Simulator calibration is complete."},
    ]


def missing_evidence_rows(extracted: dict[str, dict[str, Any]], lifecycle_comparison: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"missing_evidence": "Pi-local parity execution", "status": extracted.get("pi_local_parity_suite", {}).get("pi_execution_status", "pending"), "needed_for": "Raspberry Pi transfer evidence; complete only for blocked/default parity if status is passed_blocked_default."},
        {"missing_evidence": "Pi blocked/default lifecycle-ordering summary", "status": _pi_timing_missing_status(extracted, lifecycle_comparison), "needed_for": "Desktop-vs-Pi lifecycle-ordering comparison for blocked/default parity."},
        {"missing_evidence": "Completed digital-twin calibration", "status": extracted.get("digital_twin_calibration_scaffold", {}).get("calibration_status", PENDING_PI_EVIDENCE), "needed_for": "Calibrated degraded-simulation claims."},
        {"missing_evidence": "Real HIL approval", "status": "absent", "needed_for": "Any real-HIL branch review."},
        {"missing_evidence": "Real HIL actuation", "status": "not implemented", "needed_for": "Real actuation claims."},
        {"missing_evidence": "Pico quorum enforcement", "status": "not implemented", "needed_for": "Quorum-control claims."},
        {"missing_evidence": "Human-subject evidence", "status": "not implemented", "needed_for": "HiTL/human claims."},
    ]


def next_steps_rows() -> list[dict[str, str]]:
    return [
        {"step": "Review desktop-vs-Pi blocked/default lifecycle-ordering deltas", "purpose": "Use common blocked/default backends to decide whether the transfer comparison is stable enough for a separate calibration task.", "non_goals": "No marker fixture, dummy fixture, Pico, quorum, real HIL, or calibration claim."},
        {"step": "Plan a separate calibration proposal if justified", "purpose": "Convert timing deltas into proposed degraded-sim parameters only after review.", "non_goals": "No automatic simulator config mutation."},
        {"step": "Defer real HIL and fixture-on-Pi work", "purpose": "Keep the MVP path bounded until governance and timing evidence justify the next stage.", "non_goals": "No real actuation approval."},
    ]


def reviewer_risk_rows() -> list[dict[str, str]]:
    return [
        {"risk": "Overclaiming local sandbox as real HIL", "response": "Evidence pack separates local lifecycle evidence from real-HIL evidence."},
        {"risk": "Overclaiming Pi blocked/default lifecycle-ordering evidence", "response": "Pi lifecycle ordering is marked as blocked/default parity only; fixture and real-HIL timing remain unavailable."},
        {"risk": "Approval ambiguity", "response": "Approval file is absent and template is not approval."},
        {"risk": "Pico votes influencing decisions", "response": "Pico votes remain shadow-only; quorum enforcement is absent."},
        {"risk": "Digital twin overclaim", "response": "Pi blocked/default parity timing evidence is available, but completed digital-twin calibration remains missing and no simulator config is changed."},
    ]


def write_evidence_pack_outputs(
    pack: dict[str, Any],
    output_dir: str | Path,
    *,
    command: list[str] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "report_md": target / "publishable_mvp_evidence_pack.md",
        "report_json": target / "publishable_mvp_evidence_pack.json",
        "claim_matrix_csv": target / "evidence_to_claim_matrix.csv",
        "stage_status_csv": target / "stage_status_table.csv",
        "missing_evidence_csv": target / "missing_evidence_table.csv",
        "next_steps_csv": target / "next_steps_table.csv",
        "paper_skeleton_md": target / "paper_results_skeleton.md",
        "risk_register_md": target / "reviewer_risk_register.md",
    }
    paths["report_json"].write_text(json.dumps(pack, indent=2, sort_keys=True), encoding="utf-8")
    paths["report_md"].write_text(render_evidence_pack_markdown(pack), encoding="utf-8")
    _write_csv(paths["claim_matrix_csv"], pack["evidence_to_claim_matrix"])
    _write_csv(paths["stage_status_csv"], pack["stage_status_table"])
    _write_csv(paths["missing_evidence_csv"], pack["missing_evidence_table"])
    _write_csv(paths["next_steps_csv"], pack["next_steps_table"])
    paths["paper_skeleton_md"].write_text(pack["paper_results_skeleton"], encoding="utf-8")
    paths["risk_register_md"].write_text(render_risk_register(pack["reviewer_risk_register"]), encoding="utf-8")
    manifest = create_result_manifest(
        run_name="publishable_mvp_evidence_pack",
        command=command,
        config_path=config_path,
        output_dir=target,
        inputs=[
            source.get("path", source_name)
            for source_name, source in sorted(pack.get("evidence_sources", {}).items())
            if isinstance(source, dict)
        ],
        generated_files=[str(path) for path in paths.values()],
        safety_summary={
            "real_actuation_truth_count": pack.get("scan_summary", {}).get("real_actuation_truth_count"),
            "approval_file_absent": pack.get("safety_boundary", {}).get("approval_file_absent"),
            "real_hil_actuation_implemented": pack.get("safety_boundary", {}).get("real_hil_actuation_implemented"),
            "real_hil_actuation_run": pack.get("safety_boundary", {}).get("real_hil_actuation_run"),
            "pico_votes_shadow_only": pack.get("safety_boundary", {}).get("pico_votes_shadow_only"),
            "quorum_enforcement_implemented": pack.get("safety_boundary", {}).get("quorum_enforcement_implemented"),
        },
        claim_boundary=(
            "Reporting manifest for existing evidence only; no new experimental evidence, "
            "no real HIL actuation evidence, no Pico quorum evidence, and no completed "
            "digital-twin calibration claim."
        ),
        notes=[
            "Generated by the publishable MVP evidence pack writer.",
            "Git status is not checked by this pure manifest writer.",
        ],
    )
    paths.update(write_result_manifest(target, manifest))
    return paths


def render_evidence_pack_markdown(pack: dict[str, Any]) -> str:
    lines = [
        "# Publishable MVP Evidence Pack",
        "",
        f"Project: {pack['project_title']}",
        "",
        "## A. Executive Evidence Status",
        "",
        pack["executive_verdict"],
        "",
        f"Completed evidence stages counted: {pack['completed_evidence_count']}",
        "",
        "## B. Completed Evidence",
        "",
        "| Stage | Status | Evidence type | Claim boundary |",
        "| --- | --- | --- | --- |",
    ]
    for row in pack["stage_status_table"]:
        if row["status"].startswith("complete") or row["status"].startswith("available"):
            lines.append(f"| {row['stage']} | {row['status']} | {row['evidence_type']} | {row['claim_boundary']} |")
    lines.extend(["", "## C. Evidence Not Yet Available", "", "| Missing evidence | Status | Needed for |", "| --- | --- | --- |"])
    for row in pack["missing_evidence_table"]:
        lines.append(f"| {row['missing_evidence']} | {row['status']} | {row['needed_for']} |")
    lines.extend(["", "## D. Evidence-To-Claim Matrix", "", "| Evidence | Valid claim | Invalid claim |", "| --- | --- | --- |"])
    for row in pack["evidence_to_claim_matrix"]:
        lines.append(f"| {row['evidence']} | {row['valid_claim']} | {row['invalid_claim']} |")
    lines.extend(
        [
            "",
            "## E. Safety/Governance Status",
            "",
            f"- Approval status: {pack['evidence_sources'].get('hil_approval_check', {}).get('approval_status')}",
            f"- Readiness verdict: {pack['evidence_sources'].get('hil_readiness_gate', {}).get('verdict')}",
            f"- Readiness failures/warnings: {pack['evidence_sources'].get('hil_readiness_gate', {}).get('failures')} / {pack['evidence_sources'].get('hil_readiness_gate', {}).get('warnings')}",
            f"- Approval file absent: {pack['safety_boundary']['approval_file_absent']}",
            "",
            "## F. Local Sandbox Actuation Ladder Status",
            "",
            "- Guarded no-op, marker default/fixture, and dummy-process default/fixture are local lifecycle evidence only.",
            "- They do not demonstrate real HIL actuation.",
            "",
            "## G. Lifecycle Timing And Digital-Twin Calibration Status",
            "",
            f"- Lifecycle timing commands/events: {pack['evidence_sources'].get('lifecycle_timing', {}).get('command_count')} / {pack['evidence_sources'].get('lifecycle_timing', {}).get('event_count')}",
            f"- Pi blocked/default lifecycle-ordering commands/events: {pack['evidence_sources'].get('pi_lifecycle_timing', {}).get('command_count')} / {pack['evidence_sources'].get('pi_lifecycle_timing', {}).get('event_count')}",
            f"- Lifecycle comparison status: {pack['evidence_sources'].get('lifecycle_timing_comparison', {}).get('comparison_status')}",
            f"- Lifecycle comparison common backends: {', '.join(pack['evidence_sources'].get('lifecycle_timing_comparison', {}).get('common_backends', []) or [])}",
            f"- Lifecycle timing interpretation: {pack['evidence_sources'].get('lifecycle_timing_comparison', {}).get('timing_interpretation')}",
            f"- Lifecycle unsafe dependency count: {pack['evidence_sources'].get('lifecycle_timing', {}).get('unsafe_dependency_count')}",
            f"- Calibration status: {pack['evidence_sources'].get('digital_twin_calibration_scaffold', {}).get('calibration_status')}",
            f"- Pi evidence status: {pack['evidence_sources'].get('digital_twin_calibration_scaffold', {}).get('pi_evidence_status')}",
            "",
            "## H. What Can Be Claimed Now",
            "",
            "- Simulation and PPO simulation evidence exists with bounded claims.",
            "- Pico shadow telemetry, fault-profile accounting, and refreshed live Pico dry-run/shadow evidence are available as dry-run observability evidence.",
            "- Local sandbox lifecycle and timing evidence exists for guarded no-op, marker, and dummy-process stages.",
            "- Pi blocked/default lifecycle sequence timing exists for guarded no-op, marker default, and dummy default copied-back parity logs.",
            "- Governance gates currently block real actuation.",
            "",
            "## I. What Cannot Be Claimed Now",
            "",
        ]
    )
    lines.extend(f"- {boundary}" for boundary in pack["claim_boundaries"])
    lines.extend(["", "## J. Reviewer Objections And Responses", ""])
    for row in pack["reviewer_risk_register"]:
        lines.append(f"- {row['risk']}: {row['response']}")
    lines.extend(["", "## K. Minimum Next Evidence Required For Publishable MVP", ""])
    lines.extend(f"- {row['step']}: {row['purpose']}" for row in pack["next_steps_table"])
    lines.extend(["", "## L. Recommended Next Implementation Step", "", pack["recommended_next_step"]])
    return "\n".join(lines)


def paper_results_skeleton(title: str, stage_rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            f"# {title}",
            "",
            "## Abstract Skeleton",
            "",
            "We evaluate runtime-governed autonomous cyber-defence under simulated delay, dry-run hardware observability, and bounded local lifecycle constraints. Current evidence supports simulation, shadow telemetry, local lifecycle, timing-baseline, and governance claims. It does not claim real HIL actuation, calibrated digital-twin validity, Pico quorum enforcement, production IDS validity, OT deployment validity, or human-subject evidence.",
            "",
            "## Contribution Bullets",
            "",
            "- Runtime safety-shield evaluation under clean and degraded simulation settings.",
            "- PPO shield-in-loop simulation evidence with explicit simulation-only boundaries.",
            "- Pi/Pico dry-run shadow witness observability, controlled witness fault-profile accounting, and refreshed live Pico dry-run/shadow verification.",
            "- Local sandbox lifecycle ladder: guarded no-op, marker-file lifecycle, and project-owned dummy-process lifecycle.",
            "- Desktop/local lifecycle timing baseline, Pi blocked/default lifecycle-ordering evidence, and incomplete digital-twin calibration scaffold.",
            "- Governance/readiness gates that keep real HIL blocked without explicit approval.",
            "",
            "## System Overview",
            "",
            "Describe simulator, shields, PPO evaluation, HIL dry-run bridge, Pico shadow witnesses, local sandbox backends, readiness/approval gates, lifecycle timing, and calibration scaffold.",
            "",
            "## Methods Summary",
            "",
            "Summarise deterministic simulation matrices, PPO shield-in-loop evaluation, Pico shadow dry-run runs, local sandbox lifecycle scripts, lifecycle timing analysis, readiness/approval checks, and evidence-pack generation.",
            "",
            "## Results Table Placeholders",
            "",
            "| Result family | Evidence path | Key metric | Claim boundary |",
            "| --- | --- | --- | --- |",
        ]
        + [f"| {row['stage']} | {row['result_path']} | {row['status']} | {row['claim_boundary']} |" for row in stage_rows]
        + [
            "",
            "## Current Evidence Table",
            "",
            "Use `stage_status_table.csv` and `evidence_to_claim_matrix.csv` from the generated evidence pack.",
            "",
            "## Limitations",
            "",
            "- Pi-local parity passed in blocked/default mode; Pi lifecycle-ordering evidence is limited to guarded no-op, marker default, and dummy default.",
            "- Marker and dummy fixture timing on Pi is not available by design.",
            "- Digital-twin calibration remains incomplete despite Pi blocked/default lifecycle-ordering evidence.",
            "- Real HIL actuation is not implemented or approved.",
            "- Pico quorum enforcement is not implemented.",
            "- Production IDS, OT deployment, and human-subject claims are out of scope.",
            "",
            "## Future Work",
            "",
            "Review partial desktop-vs-Pi blocked/default timing deltas and only then consider a separately reviewed calibration task.",
            "",
            "## Claim-Boundary Paragraph",
            "",
            "This MVP is framed as simulation, dry-run observability, local sandbox lifecycle, timing-baseline, and governance evidence. It does not claim real HIL actuation, calibrated digital-twin validation, Pico quorum control, production IDS validity, OT deployment validity, or human-subject evidence.",
        ]
    )


def render_risk_register(rows: list[dict[str, str]]) -> str:
    lines = ["# Reviewer Risk Register", "", "| Risk | Response |", "| --- | --- |"]
    lines.extend(f"| {row['risk']} | {row['response']} |" for row in rows)
    return "\n".join(lines)


def _pico_summary(source: str, root: Path, *, integration: bool) -> dict[str, Any]:
    report = root / "pico_shadow_witness_report.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    trace = _trace_summary(root / "trace_validation.json")
    data = {
        "source": source,
        "path": str(root),
        "status": "available" if report.exists() else "missing_report",
        "episodes": trace.get("episodes"),
        "shadow_queries": _extract_int(text, "Total shadow queries"),
        "votes": _extract_int(text, "Vote count"),
        "safe": _extract_int(text, "SAFE votes"),
        "unsafe": _extract_int(text, "UNSAFE votes"),
        "timeouts": _extract_int(text, "Timeout count"),
        "parse_failures": _extract_int(text, "Parse failures"),
        "trace_validation": trace,
    }
    quorum2 = _extract_pass_fail(text, "2-of-3 core quorum pass/fail")
    quorum3 = _extract_pass_fail(text, "3-of-4 quorum pass/fail")
    data["quorum_2_of_3"] = quorum2
    data["quorum_3_of_4"] = quorum3
    if integration:
        data["claim_boundary"] = "All-SAFE Pico shadow logging; no vote affects actions."
    else:
        data["claim_boundary"] = "Controlled dry-run non-all-SAFE accounting; not real quorum control."
    return data


def _pico_direct_summary(source: str, root: Path) -> dict[str, Any]:
    report = root / "pico_witness_analysis.md"
    summary = root / "pico_witness_dry_run_summary.md"
    text = ""
    if report.exists():
        text += report.read_text(encoding="utf-8")
    if summary.exists():
        text += "\n" + summary.read_text(encoding="utf-8")
    trace = _trace_summary(root / "trace_validation.json")
    return {
        "source": source,
        "path": str(root),
        "status": "available" if report.exists() or summary.exists() else "missing_report",
        "rounds": _extract_int(text, "Rounds"),
        "witnesses": _extract_int(text, "Discovered witnesses") or _extract_int(text, "Expected witnesses"),
        "votes": _extract_int(text, "Votes received") or _extract_int(text, "SAFE votes"),
        "safe": _extract_int(text, "SAFE votes"),
        "unsafe": _extract_int(text, "UNSAFE votes"),
        "timeouts": _extract_int(text, "Timeout count") or _extract_int(text, "Vote timeouts"),
        "parse_failures": _extract_int(text, "Raw parse failures"),
        "dry_run_false": _extract_int(text, "dry_run=false failures"),
        "trace_validation": trace,
        "claim_boundary": "Live Pico serial dry-run telemetry only; no vote affects actions.",
    }


def _trace_summary(path: Path) -> dict[str, Any]:
    data = _load_json(path) or {}
    failures = data.get("failure_count", data.get("failures", 0))
    warnings = data.get("warning_count", data.get("warnings", 0))
    info = data.get("info_count", data.get("info", 0))
    if isinstance(failures, list):
        failures = len(failures)
    if isinstance(warnings, list):
        warnings = len(warnings)
    if isinstance(info, list):
        info = len(info)
    return {
        "failures": failures,
        "warnings": warnings,
        "info": info,
        "episodes": data.get("checked_episodes"),
        "files": data.get("checked_files"),
    }


def _check_required_absent_files(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise ValueError(f"Required absent file(s) exist: {', '.join(existing)}")


def _load_lifecycle_comparison(config: EvidencePackConfig) -> dict[str, Any]:
    path = config.evidence_paths.get(
        "lifecycle_timing_comparison", Path("results/lifecycle_timing_comparison/")
    )
    return _load_lifecycle_comparison_from_path(path) or {}


def _load_lifecycle_comparison_from_path(path: Path) -> dict[str, Any] | None:
    target = path / "lifecycle_timing_comparison.json" if path.is_dir() else path
    return _load_json(target)


def _enforce_governance_invariants(readiness: dict[str, Any], approval: dict[str, Any], calibration: dict[str, Any]) -> None:
    verdict = readiness.get("verdict")
    if verdict == READY_FOR_REAL_ACTUATION:
        raise ValueError("Readiness verdict moved to real-actuation readiness.")
    if verdict not in {READY_FOR_DRY_RUN_ONLY, None}:
        raise ValueError(f"Unexpected readiness verdict: {verdict}")
    if approval.get("approval_status") not in {"missing", None}:
        raise ValueError(f"Unexpected approval status: {approval.get('approval_status')}")
    allowed_calibration_statuses = {PENDING_PI_EVIDENCE, PARTIAL_PI_TIMING_AVAILABLE, PI_COMPARISON_AVAILABLE, None}
    if calibration.get("calibration_status") not in allowed_calibration_statuses:
        raise ValueError(f"Unexpected calibration status: {calibration.get('calibration_status')}")
    if calibration.get("calibration_complete") is True:
        raise ValueError("Digital-twin calibration unexpectedly marked complete.")


def _json_like_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in {".json", ".jsonl"} else []
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in {".json", ".jsonl"})


def _scan_jsonl(path: Path) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            count = _real_actuation_truth_count(data)
            if count:
                hits.append({"path": str(path), "line": line_number, "count": count})
    return hits


def _real_actuation_truth_count(value: Any) -> int:
    count = 0
    if isinstance(value, dict):
        if value.get("status") == "ALLOWED_CONTEXT":
            return 0
        if (
            value.get("status") == "PASS"
            and "real_actuation_true" in str(value.get("name", ""))
            and value.get("metadata", {}).get("count") == 0
        ):
            return 0
        for key, nested in value.items():
            if key == "real_actuation" and nested is True:
                count += 1
            elif key in {"real_actuation_true_count", "real_actuation_event_count", "real_actuation_result_count"}:
                if isinstance(nested, (int, float)) and nested > 0:
                    count += int(nested)
            count += _real_actuation_truth_count(nested)
    elif isinstance(value, list):
        for item in value:
            count += _real_actuation_truth_count(item)
    elif isinstance(value, str) and ("real_actuation" + "=true") in value.lower():
        count += 1
    return count


def _real_count_from_report(data: dict[str, Any]) -> int:
    keys = ("real_actuation_true_count", "real_actuation_event_count", "real_actuation_result_count")
    return sum(int(data.get(key) or 0) for key in keys)


def _extract_int(text: str, label: str) -> int | None:
    match = re.search(rf"-\s*{re.escape(label)}:\s*([0-9,]+)", text)
    return int(match.group(1).replace(",", "")) if match else None


def _extract_pass_fail(text: str, label: str) -> dict[str, int | None]:
    match = re.search(rf"-\s*{re.escape(label)}:\s*([0-9,]+)/([0-9,]+)", text)
    if not match:
        return {"pass": None, "fail": None}
    return {"pass": int(match.group(1).replace(",", "")), "fail": int(match.group(2).replace(",", ""))}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _stage(stage: str, status: str, evidence_type: str, result_path: Any, claim_boundary: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": status,
        "evidence_type": evidence_type,
        "result_path": str(result_path or "not available"),
        "claim_boundary": claim_boundary,
    }


def _status_from(extracted: dict[str, dict[str, Any]], source: str) -> str:
    status = extracted.get(source, {}).get("status")
    if status in {"available", "available_local_packaging", "available_pi_blocked_default"}:
        return "complete"
    return str(status or "missing")


def _component_effect(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    for row in rows:
        if row.get("agent") == "all" and row.get("environment") == "all" and row.get("metric") == metric:
            return row
    return {}


def _pi_timing_missing_status(extracted: dict[str, dict[str, Any]], lifecycle_comparison: dict[str, Any]) -> str:
    pi_timing = extracted.get("pi_lifecycle_timing", {})
    if pi_timing.get("status") == "available_pi_blocked_default":
        comparison_status = lifecycle_comparison.get("status")
        return "available_blocked_default_compared" if comparison_status == "compared" else "available_blocked_default"
    return str(lifecycle_comparison.get("status") or PENDING_PI_RESULTS)


def _pi_parity_passed(source: dict[str, Any]) -> bool:
    return (
        source.get("pi_execution_status") == "passed_blocked_default"
        and source.get("real_actuation_true_count") == 0
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
