"""Execute the reviewed, non-comparative Order 7 adapter feasibility audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


def _load_config(path: Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8"))["order7_cage2_adapter_feasibility"]


def _run_arm(*, config: dict[str, Any], root: Path, seed: int, arm: str) -> tuple[list[Any], dict[str, Any]]:
    sys.path.insert(0, str(root / "src"))
    source_root = root / config["target"]["source_root"]
    sys.path.insert(0, str(source_root))
    from CybORG import CYBORG_VERSION, CybORG
    from CybORG.Agents import B_lineAgent, BlueReactRestoreAgent
    from CybORG.Shared.Actions import Remove, Restore
    from rgacd.analysis.cage2_metrics import operational_server_ot_service_unavailable, red_operational_server_privileged, reconcile_metric_bits
    from rgacd.analysis.cage2_trace import attach_analysis_metric_bits
    from rgacd.cage2.adapter import DirectBlueAdapter
    from rgacd.cage2.governor import ActionTypes
    from rgacd.safety.cage2_path_audit import audit_adapter_authority, audit_pinned_monitor_remove_path

    if audit_adapter_authority(root):
        raise RuntimeError("adapter authority audit failed")
    if audit_pinned_monitor_remove_path(source_root, config["target"]["source_tree_sha256"]):
        raise RuntimeError("pinned Monitor/Remove source audit failed")
    scenario = source_root / config["target"]["scenario"]
    env = CybORG(str(scenario), config["target"]["environment"], agents={"Red": B_lineAgent})
    proposer = BlueReactRestoreAgent()
    from rgacd.cage2.governor import GovernorDecision, resolve_restore_to_remove
    resolver = resolve_restore_to_remove
    if arm in {"candidate_passthrough", "no_op_governor"}:
        resolver = lambda **kwargs: GovernorDecision(kwargs["proposed_action"], kwargs["proposed_action"], False, None)
    adapter = DirectBlueAdapter(environment=env, proposer=proposer, action_types=ActionTypes(Restore, Remove), source_runtime_fingerprint=config["target"]["source_tree_sha256"], resolver=resolver)
    adapter.reset(seed=seed)
    traces = []
    snapshots = []
    restore_proposals = redirects = preserved = 0
    for timestep in range(config["development"]["rounds"]):
        step = adapter.step(timestep=timestep)
        state = env.get_true_state({"Op_Server0": {"Processes": ["All"], "Sessions": "Red"}})
        snapshots.append(state)
        trace = attach_analysis_metric_bits(step.trace, primary_metric_bit=operational_server_ot_service_unavailable(state), security_retention_metric_bit=red_operational_server_privileged(state))
        traces.append(trace)
        restore_proposals += int(step.trace.proposed_action["class"].endswith(".Restore"))
        redirects += int(step.decision.intervened)
        preserved += int(not step.decision.intervened)
        if trace.done:
            break
    snapshot_primary_duration = sum(operational_server_ot_service_unavailable(snapshot) for snapshot in snapshots)
    snapshot_retention_duration = sum(red_operational_server_privileged(snapshot) for snapshot in snapshots)
    reconcile_metric_bits([trace.primary_metric_bit for trace in traces], snapshot_primary_duration)
    reconcile_metric_bits([trace.security_retention_metric_bit for trace in traces], snapshot_retention_duration)
    trace_digest = hashlib.sha256("\n".join(trace.canonical() for trace in traces).encode("utf-8")).hexdigest()
    return traces, {"restore_proposals": restore_proposals, "redirects": redirects, "preserved_actions": preserved, "primary_support": len({trace.primary_metric_bit for trace in traces}) == 2, "retention_support": len({trace.security_retention_metric_bit for trace in traces}) == 2, "trace_digest": trace_digest, "cyborg_version": str(CYBORG_VERSION)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/post_mvp_order7_cage2_adapter_feasibility.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/post_mvp_order7_cage2_adapter_feasibility"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / "src"))
    config = _load_config(root / args.config)
    if config["execution"] != {"development_only": True, "non_comparative": True, "transfer_result_allowed": False, "outcome_comparison_allowed": False, "hardware_execution": False}:
        raise RuntimeError("feasibility execution contract mismatch")
    from rgacd.analysis.cage2_trace import assert_exact_trace_identity
    report: dict[str, Any] = {"development_only": True, "non_comparative": True, "no_transfer_result": True, "seeds": config["development"]["seeds"], "rounds": config["development"]["rounds"], "arms": {}, "per_seed": {}}
    candidate_traces: dict[int, list[Any]] = {}
    no_op_traces: dict[int, list[Any]] = {}
    for arm in config["development"]["arms"]:
        counts = {"restore_proposals": 0, "redirects": 0, "preserved_actions": 0, "primary_support": False, "retention_support": False}
        for seed in config["development"]["seeds"]:
            traces, summary = _run_arm(config=config, root=root, seed=seed, arm=arm)
            if arm == "candidate_passthrough": candidate_traces[seed] = traces
            if arm == "no_op_governor": no_op_traces[seed] = traces
            for key in ("restore_proposals", "redirects", "preserved_actions"): counts[key] += summary[key]
            counts["primary_support"] = counts["primary_support"] or summary["primary_support"]
            counts["retention_support"] = counts["retention_support"] or summary["retention_support"]
            report["per_seed"].setdefault(str(seed), {})[arm] = {key: summary[key] for key in ("restore_proposals", "redirects", "preserved_actions", "trace_digest")}
            report["cyborg_version"] = summary["cyborg_version"]
        report["arms"][arm] = counts
    for seed in config["development"]["seeds"]:
        assert_exact_trace_identity(candidate_traces[seed], no_op_traces[seed])
    report["candidate_no_op_parity"] = True
    report["verdict"] = "feasibility_complete_no_outcome_comparison"
    target = root / args.output_dir
    target.mkdir(parents=True, exist_ok=True)
    (target / "feasibility_summary.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    config_hash = hashlib.sha256((root / args.config).read_bytes()).hexdigest()
    manifest = {"command": sys.argv, "config_sha256": config_hash, "source_tree_sha256": config["target"]["source_tree_sha256"], "cyborg_version": report["cyborg_version"], "python_executable": sys.executable, "authority_audit": "passed", "native_source_audit": "passed", "development_only": True, "non_comparative": True, "no_transfer_result": True}
    (target / "feasibility_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (target / "config_sha256.txt").write_text(config_hash + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
