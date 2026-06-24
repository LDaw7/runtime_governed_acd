"""Run the preregistered CAGE-2 Scenario1b/Scenario2 outcome matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


EXPECTED_EXECUTION = {
    "implementation_authorized": True,
    "matrix_execution_authorized": True,
    "development_only": False,
    "hardware_execution": False,
}
EXPECTED_SCENARIOS = [
    "CybORG/Shared/Scenarios/Scenario1b.yaml",
    "CybORG/Shared/Scenarios/Scenario2.yaml",
]
EXPECTED_ARMS = [
    "candidate_passthrough",
    "no_op_governor",
    "least_disruptive_restore_to_remove",
]


def _load_config(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))["order7_cage2_scenario_regime_matrix"]


def _require_config(config: dict[str, Any]) -> None:
    if config["execution"] != EXPECTED_EXECUTION:
        raise RuntimeError("scenario-regime matrix execution contract mismatch")
    target = config["target"]
    if target["environment"] != "sim" or target["interface"] != "direct_blue_api":
        raise RuntimeError("scenario-regime target interface mismatch")
    if target["red_agent"] != "B_lineAgent" or target["blue_proposer"] != "BlueReactRestoreAgent":
        raise RuntimeError("scenario-regime strategy substitution is forbidden")
    matrix = config["matrix"]
    if matrix["scenarios"] != EXPECTED_SCENARIOS or matrix["arms"] != EXPECTED_ARMS:
        raise RuntimeError("scenario-regime cells do not match preregistration")
    if matrix["rounds"] != 100:
        raise RuntimeError("scenario-regime horizon does not match preregistration")
    if matrix["reference_seeds"] != list(range(101, 121)) or matrix["heldout_seeds"] != list(range(121, 141)):
        raise RuntimeError("scenario-regime seed partition mismatch")
    if config["metrics"] != {
        "primary": "operational_server_ot_service_unavailable_duration",
        "retention": "red_operational_server_privileged_duration",
        "raw_snapshot_reconciliation_required": True,
    }:
        raise RuntimeError("scenario-regime metric contract mismatch")


def _run_arm(
    *,
    config: dict[str, Any],
    root: Path,
    scenario_relpath: str,
    partition: str,
    seed: int,
    arm: str,
) -> tuple[list[Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    sys.path.insert(0, str(root / "src"))
    source_root = root / config["target"]["source_root"]
    sys.path.insert(0, str(source_root))
    from CybORG import CYBORG_VERSION, CybORG
    from CybORG.Agents import B_lineAgent, BlueReactRestoreAgent
    from CybORG.Shared.Actions import Remove, Restore
    from rgacd.analysis.cage2_metrics import (
        operational_server_ot_service_unavailable,
        reconcile_metric_bits,
        red_operational_server_privileged,
    )
    from rgacd.analysis.cage2_scenario_regime_matrix import compact_snapshot_record, digest_records
    from rgacd.analysis.cage2_trace import attach_analysis_metric_bits
    from rgacd.cage2.adapter import DirectBlueAdapter
    from rgacd.cage2.governor import ActionTypes, GovernorDecision, resolve_restore_to_remove
    from rgacd.safety.cage2_path_audit import audit_adapter_authority, audit_pinned_monitor_remove_path

    if audit_adapter_authority(root):
        raise RuntimeError("adapter authority audit failed")
    if audit_pinned_monitor_remove_path(source_root, config["target"]["source_tree_sha256"]):
        raise RuntimeError("pinned Monitor/Remove source audit failed")
    env = CybORG(str(source_root / scenario_relpath), config["target"]["environment"], agents={"Red": B_lineAgent})
    resolver = resolve_restore_to_remove
    if arm in {"candidate_passthrough", "no_op_governor"}:
        resolver = lambda **kwargs: GovernorDecision(
            kwargs["proposed_action"], kwargs["proposed_action"], False, None
        )
    adapter = DirectBlueAdapter(
        environment=env,
        proposer=BlueReactRestoreAgent(),
        action_types=ActionTypes(Restore, Remove),
        source_runtime_fingerprint=config["target"]["source_tree_sha256"],
        resolver=resolver,
    )
    adapter.reset(seed=seed)
    traces: list[Any] = []
    trace_records: list[dict[str, Any]] = []
    snapshot_records: list[dict[str, Any]] = []
    redirects = preserved = restore_proposals = 0
    for timestep in range(config["matrix"]["rounds"]):
        step = adapter.step(timestep=timestep)
        state = env.get_true_state({"Op_Server0": {"Processes": ["All"], "Sessions": "Red"}})
        primary_bit = operational_server_ot_service_unavailable(state)
        retention_bit = red_operational_server_privileged(state)
        trace = attach_analysis_metric_bits(
            step.trace,
            primary_metric_bit=primary_bit,
            security_retention_metric_bit=retention_bit,
        )
        if trace.final_action != trace.executed_blue_action:
            raise RuntimeError("matrix final-action legality evidence mismatch")
        traces.append(trace)
        trace_records.append(
            {
                "scenario": scenario_relpath,
                "partition": partition,
                "seed": seed,
                "arm": arm,
                "record": json.loads(trace.canonical()),
            }
        )
        snapshot_records.append(
            {
                "scenario": scenario_relpath,
                "partition": partition,
                "seed": seed,
                "arm": arm,
                "snapshot": compact_snapshot_record(
                    timestep=timestep,
                    snapshot=state,
                    primary_metric_bit=primary_bit,
                    security_retention_metric_bit=retention_bit,
                ),
            }
        )
        restore_proposals += int(trace.proposed_action["class"].endswith(".Restore"))
        redirects += int(step.decision.intervened)
        preserved += int(not step.decision.intervened)
        if trace.done:
            break
    primary_duration = sum(record["snapshot"]["primary_metric_bit"] for record in snapshot_records)
    retention_duration = sum(record["snapshot"]["security_retention_metric_bit"] for record in snapshot_records)
    reconcile_metric_bits([trace.primary_metric_bit for trace in traces], primary_duration)
    reconcile_metric_bits([trace.security_retention_metric_bit for trace in traces], retention_duration)
    summary = {
        "primary_duration": primary_duration,
        "retention_duration": retention_duration,
        "restore_proposals": restore_proposals,
        "redirects": redirects,
        "preserved_actions": preserved,
        "final_action_legal": True,
        "trace_digest": hashlib.sha256("\n".join(trace.canonical() for trace in traces).encode("utf-8")).hexdigest(),
        "snapshot_digest": digest_records([record["snapshot"] for record in snapshot_records]),
        "cyborg_version": str(CYBORG_VERSION),
    }
    return traces, summary, trace_records, snapshot_records


def _mean(values: list[int]) -> float:
    if not values:
        raise RuntimeError("matrix mean has no values")
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/post_mvp_order7_cage2_scenario_regime_matrix.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/post_mvp_order7_cage2_scenario_regime_matrix"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / "src"))
    config = _load_config(root / args.config)
    _require_config(config)
    from rgacd.analysis.cage2_scenario_regime_matrix import classify_partition, scenario_descriptor
    from rgacd.analysis.cage2_trace import assert_exact_trace_identity

    target = root / args.output_dir
    if target.exists():
        raise RuntimeError("matrix output directory already exists; refuse to overwrite evidence")
    target.mkdir(parents=True)
    trace_path = target / "trace_records.jsonl"
    snapshot_path = target / "snapshot_records.jsonl"
    report: dict[str, Any] = {
        "scenarios": {},
        "candidate_no_op_parity": True,
        "development_only": False,
        "non_comparative": False,
        "no_transfer_result": True,
        "matrix_execution": True,
    }
    with trace_path.open("w", encoding="utf-8") as trace_handle, snapshot_path.open("w", encoding="utf-8") as snapshot_handle:
        for scenario_relpath in config["matrix"]["scenarios"]:
            scenario_report: dict[str, Any] = {"partitions": {}, "descriptor": None}
            partition_labels: dict[str, str] = {}
            for partition, seeds in (
                ("reference", config["matrix"]["reference_seeds"]),
                ("heldout", config["matrix"]["heldout_seeds"]),
            ):
                arm_summaries: dict[str, list[dict[str, Any]]] = {arm: [] for arm in config["matrix"]["arms"]}
                candidate_traces: dict[int, list[Any]] = {}
                no_op_traces: dict[int, list[Any]] = {}
                for arm in config["matrix"]["arms"]:
                    for seed in seeds:
                        traces, summary, trace_records, snapshot_records = _run_arm(
                            config=config,
                            root=root,
                            scenario_relpath=scenario_relpath,
                            partition=partition,
                            seed=seed,
                            arm=arm,
                        )
                        if arm == "candidate_passthrough":
                            candidate_traces[seed] = traces
                        elif arm == "no_op_governor":
                            no_op_traces[seed] = traces
                        arm_summaries[arm].append(summary)
                        for record in trace_records:
                            trace_handle.write(json.dumps(record, sort_keys=True) + "\n")
                        for record in snapshot_records:
                            snapshot_handle.write(json.dumps(record, sort_keys=True) + "\n")
                for seed in seeds:
                    assert_exact_trace_identity(candidate_traces[seed], no_op_traces[seed])
                candidate = arm_summaries["candidate_passthrough"]
                active = arm_summaries["least_disruptive_restore_to_remove"]
                candidate_primary_mean = _mean([item["primary_duration"] for item in candidate])
                candidate_retention_mean = _mean([item["retention_duration"] for item in candidate])
                active_primary_mean = _mean([item["primary_duration"] for item in active])
                active_retention_mean = _mean([item["retention_duration"] for item in active])
                classification = classify_partition(
                    candidate_primary_mean=candidate_primary_mean,
                    candidate_retention_mean=candidate_retention_mean,
                    active_primary_mean=active_primary_mean,
                    active_retention_mean=active_retention_mean,
                )
                partition_labels[partition] = classification
                scenario_report["partitions"][partition] = {
                    "classification": classification,
                    "arms": {
                        arm: {
                            "count": len(items),
                            "primary_duration_mean": _mean([item["primary_duration"] for item in items]),
                            "retention_duration_mean": _mean([item["retention_duration"] for item in items]),
                            "restore_proposals": sum(item["restore_proposals"] for item in items),
                            "redirects": sum(item["redirects"] for item in items),
                            "preserved_actions": sum(item["preserved_actions"] for item in items),
                            "all_final_actions_legal": all(item["final_action_legal"] for item in items),
                        }
                        for arm, items in arm_summaries.items()
                    },
                    "per_seed": {
                        arm: {str(seed): item for seed, item in zip(seeds, items, strict=True)}
                        for arm, items in arm_summaries.items()
                    },
                }
            scenario_report["descriptor"] = scenario_descriptor(partition_labels)
            report["scenarios"][scenario_relpath] = scenario_report
    config_hash = hashlib.sha256((root / args.config).read_bytes()).hexdigest()
    report["config_sha256"] = config_hash
    report["source_tree_sha256"] = config["target"]["source_tree_sha256"]
    report["cyborg_version"] = next(
        item["cyborg_version"]
        for scenario in report["scenarios"].values()
        for partition in scenario["partitions"].values()
        for item in partition["per_seed"]["candidate_passthrough"].values()
    )
    (target / "matrix_summary.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {
        "command": sys.argv,
        "config_sha256": config_hash,
        "source_tree_sha256": config["target"]["source_tree_sha256"],
        "cyborg_version": report["cyborg_version"],
        "python_executable": sys.executable,
        "authority_audit": "passed",
        "native_source_audit": "passed",
        "trace_records_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "snapshot_records_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        "matrix_execution": True,
        "no_transfer_result": True,
    }
    (target / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
