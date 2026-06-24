"""Read-only output-integrity checks for the Order 7 feasibility package.

The historical feasibility execution retained canonical trace digests but not raw
snapshots. This module therefore validates stored provenance and candidate/no-op parity;
it deliberately does not relabel the execution's within-run trace-bit total check as an
independent raw-snapshot reconciliation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rgacd.analysis.cage2_debugged_preflight import source_tree_sha256


EXPECTED_ARMS = (
    "candidate_passthrough",
    "no_op_governor",
    "least_disruptive_restore_to_remove",
)
EXPECTED_RUNNER = "scripts/run_post_mvp_order7_cage2_adapter_feasibility.py"


def file_sha256(path: Path) -> str:
    """Return a content digest for a tracked evidence artifact."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def per_seed_parity_digests(
    per_seed: Mapping[str, Mapping[str, Mapping[str, Any]]],
    seeds: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Validate and expose candidate/no-op parity from stored canonical digests."""

    result: dict[str, dict[str, Any]] = {}
    if set(per_seed) != {str(seed) for seed in seeds}:
        raise ValueError("feasibility summary seed set does not match the reviewed config")
    for seed in seeds:
        arms = per_seed[str(seed)]
        if set(arms) != set(EXPECTED_ARMS):
            raise ValueError(f"seed {seed} does not contain exactly the reviewed arms")
        candidate = arms["candidate_passthrough"]
        no_op = arms["no_op_governor"]
        for field in ("trace_digest", "restore_proposals", "redirects", "preserved_actions"):
            if candidate.get(field) != no_op.get(field):
                raise ValueError(f"candidate/no-op parity mismatch for seed {seed}: {field}")
        digest = candidate.get("trace_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"seed {seed} lacks a SHA-256 canonical trace digest")
        result[str(seed)] = {
            "candidate_no_op_identical": True,
            "canonical_trace_digest": digest,
            "parity_record_sha256": hashlib.sha256(
                _canonical_json({"seed": seed, "trace_digest": digest}).encode("utf-8")
            ).hexdigest(),
        }
    return result


def build_output_integrity_report(
    *,
    project_root: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build a compact, no-episode integrity report for the historical output."""

    root = project_root.resolve()
    config_file = (root / config_path).resolve()
    result_root = (root / output_dir).resolve()
    import yaml

    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))["order7_cage2_adapter_feasibility"]
    summary_path = result_root / "feasibility_summary.json"
    manifest_path = result_root / "feasibility_manifest.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if summary.get("candidate_no_op_parity") is not True:
        raise ValueError("historical feasibility summary does not assert candidate/no-op parity")
    if tuple(summary.get("seeds", ())) != tuple(config["development"]["seeds"]):
        raise ValueError("historical feasibility summary seeds do not match the reviewed config")
    if set(summary.get("arms", {})) != set(config["development"]["arms"]):
        raise ValueError("historical feasibility summary arms do not match the reviewed config")

    config_sha256 = file_sha256(config_file)
    source_root = root / config["target"]["source_root"]
    actual_source_tree_sha256 = source_tree_sha256(source_root)
    expected_command = [
        EXPECTED_RUNNER,
        "--config",
        config_path.as_posix(),
        "--output-dir",
        output_dir.as_posix(),
        "--project-root",
        ".",
    ]
    recorded_command = [str(value).replace("\\", "/") for value in manifest.get("command", ())]
    if recorded_command != expected_command:
        raise ValueError("historical feasibility command identity does not match the reviewed contract")
    if manifest.get("config_sha256") != config_sha256:
        raise ValueError("historical feasibility config hash mismatch")
    if actual_source_tree_sha256 != config["target"]["source_tree_sha256"]:
        raise ValueError("current Debugged_CybORG source tree differs from the reviewed config")
    if manifest.get("source_tree_sha256") != actual_source_tree_sha256:
        raise ValueError("historical feasibility source hash does not match the current audited tree")
    if manifest.get("cyborg_version") != summary.get("cyborg_version"):
        raise ValueError("historical feasibility runtime version mismatch")
    if manifest.get("authority_audit") != "passed" or manifest.get("native_source_audit") != "passed":
        raise ValueError("historical feasibility audit verdict is not passed")

    parity = per_seed_parity_digests(summary["per_seed"], config["development"]["seeds"])
    aggregate_parity_digest = hashlib.sha256(_canonical_json(parity).encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "verdict": "output_integrity_pass_no_new_cage_execution",
        "scope": {
            "development_only": True,
            "non_comparative": True,
            "no_transfer_result": True,
            "episode_steps_executed_by_this_check": 0,
        },
        "execution_provenance": {
            "runner": EXPECTED_RUNNER,
            "command_identity": recorded_command,
            "config_sha256": config_sha256,
            "actual_source_tree_sha256": actual_source_tree_sha256,
            "cyborg_version": manifest["cyborg_version"],
            "audit_verdicts": {
                "authority_audit": manifest["authority_audit"],
                "native_source_audit": manifest["native_source_audit"],
            },
        },
        "artifact_sha256": {
            "feasibility_summary.json": file_sha256(summary_path),
            "feasibility_manifest.json": file_sha256(manifest_path),
        },
        "candidate_no_op_parity": {
            "all_reviewed_seeds_identical": True,
            "per_seed": parity,
            "aggregate_parity_sha256": aggregate_parity_digest,
        },
        "duration_check": {
            "label": "within_run_state_derived_trace_bit_total_check",
            "independent_raw_snapshot_reconciliation": False,
            "reason": (
                "The historical feasibility package retained trace digests, not raw snapshot "
                "records; its duration check cannot independently rederive the result from "
                "a preserved raw-state corpus."
            ),
        },
    }
