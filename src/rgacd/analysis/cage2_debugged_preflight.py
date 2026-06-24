"""Reproducible preflight for the Order 7 Debugged_CybORG integration target.

The module deliberately keeps the CybORG++ import dynamic. The main project test
suite can therefore validate its provenance and action/metric contract without
requiring the external simulator or its legacy dependency stack.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from rgacd.experiments.config import load_yaml
from rgacd.results.manifest import create_result_manifest, write_result_manifest


DEFAULT_CONFIG = Path("configs/post_mvp_order7_debugged_cyborg_preflight.yaml")
DEFAULT_OUTPUT_DIR = Path("results/post_mvp_order7_debugged_cyborg_preflight")
EXPECTED_ACTION_CLASSES = frozenset(
    {
        "Sleep",
        "Monitor",
        "Analyse",
        "Remove",
        "Restore",
        "DecoyApache",
        "DecoyFemitter",
        "DecoyHarakaSMPT",
        "DecoySSHD",
        "DecoySmss",
        "DecoySvchost",
        "DecoyTomcat",
        "DecoyVsftpd",
    }
)


def source_tree_sha256(root: str | Path) -> str:
    """Hash source file paths and bytes, excluding generated Python bytecode."""

    target = Path(root)
    if not target.is_dir():
        raise FileNotFoundError(f"CybORG++ source root does not exist: {target}")
    files = sorted(
        (
            path
            for path in target.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        ),
        # The project hash uses case-insensitive relative-path ordering so it is
        # stable on the Windows workspace where this vendor snapshot is audited.
        key=lambda path: path.relative_to(target).as_posix().lower(),
    )
    if not files:
        raise ValueError(f"CybORG++ source root has no source files: {target}")
    entries: list[str] = []
    for path in files:
        file_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                file_digest.update(chunk)
        entries.append(
            f"{path.relative_to(target).as_posix()}\t{file_digest.hexdigest()}"
        )
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def assess_blue_action_classes(action_names: Iterable[str]) -> dict[str, list[str]]:
    """Return the explicit action-contract difference for a runtime action space."""

    actual = {str(name) for name in action_names}
    return {
        "expected": sorted(EXPECTED_ACTION_CLASSES),
        "actual": sorted(actual),
        "missing": sorted(EXPECTED_ACTION_CLASSES - actual),
        "unexpected": sorted(actual - EXPECTED_ACTION_CLASSES),
    }


def run_debugged_cyborg_preflight(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run the simulator-only target, interface, and metric preflight."""

    root = Path(project_root).resolve()
    config_file = (root / config_path).resolve()
    config = load_yaml(config_file)["order7_debugged_cyborg_preflight"]
    _validate_preflight_config(config)

    vendor = config["vendor"]
    source_root = (root / str(vendor["source_root"])).resolve()
    actual_tree_hash = source_tree_sha256(source_root)
    if actual_tree_hash != str(vendor["source_tree_sha256"]):
        raise RuntimeError(
            "Debugged_CybORG source-tree fingerprint mismatch; adapter and study remain blocked"
        )

    target = (root / output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    audit = _run_runtime_audit(source_root=source_root, config=config)
    if audit["cyborg_version"] != str(vendor["expected_cyborg_version"]):
        raise RuntimeError("CybORG version mismatch; adapter and study remain blocked")
    if audit["action_contract"]["missing"]:
        raise RuntimeError("Expected CAGE-2 Blue actions are missing; adapter and study remain blocked")
    if not audit["seed_replay_equal"]:
        raise RuntimeError("Seeded direct replay is not deterministic; adapter and study remain blocked")
    if not audit["metric_replay_equal"] or audit["metric_probe"]["unavailable_duration"] <= 0:
        raise RuntimeError("Operational-service metric probe did not validate; adapter and study remain blocked")

    provenance = {
        "upstream_url": str(vendor["upstream_url"]),
        "upstream_commit": str(vendor["upstream_commit"]),
        "upstream_archive_sha256": str(vendor["upstream_archive_sha256"]),
        "source_tree_sha256_expected": str(vendor["source_tree_sha256"]),
        "source_tree_sha256_actual": actual_tree_hash,
        "source_tree_match": True,
        "source_root": str(source_root),
        "license": str(vendor["license"]),
        "cyborg_version": audit["cyborg_version"],
    }
    summary = {
        "status": "order7_debugged_cyborg_preflight_passed",
        "preflight_only": True,
        "adapter_implementation_allowed": False,
        "governed_comparison_allowed": False,
        "transfer_study_run_allowed": False,
        "vendor_provenance": provenance,
        "runtime": audit["runtime"],
        "semantic_audit": audit,
        "native_metric": config["native_metric"],
        "claim_boundary": list(config["claim_boundary"]),
    }
    outputs = {
        "vendor_provenance_json": target / "vendor_provenance.json",
        "preflight_summary_json": target / "preflight_summary.json",
        "preflight_summary_md": target / "preflight_summary.md",
        "environment_lock_txt": target / "environment_lock.txt",
    }
    outputs["vendor_provenance_json"].write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs["preflight_summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    outputs["preflight_summary_md"].write_text(_render_summary(summary), encoding="utf-8")
    outputs["environment_lock_txt"].write_text(_pip_freeze(), encoding="utf-8")
    manifest = create_result_manifest(
        run_name="post_mvp_order7_debugged_cyborg_preflight",
        command=["python", "scripts/preflight_order7_debugged_cyborg.py"],
        config_path=config_file,
        output_dir=target,
        inputs=[config_file, source_root],
        generated_files=list(outputs.values()),
        safety_summary={
            "external_simulator_preflight": True,
            "adapter_implemented": False,
            "governed_comparison_run": False,
            "transfer_study_run": False,
            "hardware_execution": False,
        },
        claim_boundary=(
            "CybORG++ Debugged_CybORG source, dependency, interface, and native-metric "
            "preflight only. It is not an adapter, governed comparison, transfer result, "
            "benchmark-generalisation result, HIL result, or deployment claim."
        ),
        notes=[
            "MiniCAGE is intentionally excluded from primary-transfer evidence.",
            "Raw environment reward is not the native transfer metric.",
        ],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(path) for key, path in outputs.items()}
    summary["outputs"].update({key: str(path) for key, path in manifest_paths.items()})
    outputs["preflight_summary_json"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def _validate_preflight_config(config: dict[str, Any]) -> None:
    execution = config["execution"]
    if not execution["preflight_only"]:
        raise ValueError("Order 7 preflight must remain preflight-only")
    for field in (
        "adapter_implementation_allowed",
        "governed_comparison_allowed",
        "transfer_study_run_allowed",
        "hardware_execution",
    ):
        if execution[field]:
            raise ValueError(f"Order 7 preflight must block {field}")
    if set(config["expected_blue_action_classes"]) != EXPECTED_ACTION_CLASSES:
        raise ValueError("Expected Blue action contract differs from the reviewed CAGE-2 taxonomy")
    metric = config["native_metric"]
    if metric["name"] == "exposure_duration" or "raw_environment_reward" not in metric["not_metrics"]:
        raise ValueError("Order 7 must use a CAGE-native state metric, not the home metric or raw reward")


def _run_runtime_audit(*, source_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    CybORG, CYBORG_VERSION, B_lineAgent, Sleep, ChallengeWrapper = _import_debugged_cyborg(source_root)
    scenario = source_root / str(config["scenario"]["path"])
    if not scenario.is_file():
        raise FileNotFoundError(f"CAGE-2 scenario is missing: {scenario}")
    seed = int(config["scenario"]["seed"])
    probe_steps = int(config["scenario"]["lifecycle_probe_steps"])
    action_contract, direct_trace, direct_context = _sleep_trace(
        CybORG=CybORG,
        B_lineAgent=B_lineAgent,
        Sleep=Sleep,
        scenario=scenario,
        seed=seed,
    )
    _second_contract, replay_trace, _second_context = _sleep_trace(
        CybORG=CybORG,
        B_lineAgent=B_lineAgent,
        Sleep=Sleep,
        scenario=scenario,
        seed=seed,
    )
    metric_probe = _operational_service_probe(
        CybORG=CybORG,
        B_lineAgent=B_lineAgent,
        Sleep=Sleep,
        scenario=scenario,
        seed=seed,
        steps=probe_steps,
        host=str(config["native_metric"]["host"]),
        process_name=str(config["native_metric"]["process_name"]),
    )
    metric_replay = _operational_service_probe(
        CybORG=CybORG,
        B_lineAgent=B_lineAgent,
        Sleep=Sleep,
        scenario=scenario,
        seed=seed,
        steps=probe_steps,
        host=str(config["native_metric"]["host"]),
        process_name=str(config["native_metric"]["process_name"]),
    )
    wrapper = ChallengeWrapper(
        env=CybORG(str(scenario), "sim", agents={"Red": B_lineAgent}),
        agent_name="Blue",
    )
    wrapper_reset = wrapper.reset()
    wrapper_observation = wrapper_reset[0] if isinstance(wrapper_reset, tuple) else wrapper_reset
    return {
        "cyborg_version": str(CYBORG_VERSION),
        "scenario": str(scenario),
        "direct_blue_observation_type": direct_context["observation_type"],
        "direct_blue_observation_keys": direct_context["observation_keys"],
        "agent_execution_order": direct_context["agent_execution_order"],
        "action_contract": action_contract,
        "seed_replay_equal": direct_trace == replay_trace,
        "direct_sleep_trace": direct_trace,
        "metric_replay_equal": metric_probe == metric_replay,
        "metric_probe": metric_probe,
        "challenge_wrapper": {
            "observation_type": type(wrapper_observation).__name__,
            "observation_shape": list(getattr(wrapper_observation, "shape", ())),
            "action_space": str(wrapper.action_space),
            "action_count": int(getattr(wrapper.action_space, "n", 0)),
        },
        "runtime": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "packages": {
                package: importlib.metadata.version(package)
                for package in ("gym", "gymnasium", "numpy", "PyYAML", "paramiko", "prettytable")
            },
        },
    }


def _import_debugged_cyborg(source_root: Path) -> tuple[Any, Any, Any, Any, Any]:
    root_text = str(source_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from CybORG import CYBORG_VERSION, CybORG
    from CybORG.Agents import B_lineAgent
    from CybORG.Agents.Wrappers import ChallengeWrapper
    from CybORG.Shared.Actions import Sleep

    module_path = Path(sys.modules["CybORG"].__file__).resolve()
    if source_root.resolve() not in module_path.parents:
        raise RuntimeError(f"Imported CybORG from unexpected path: {module_path}")
    return CybORG, CYBORG_VERSION, B_lineAgent, Sleep, ChallengeWrapper


def _sleep_trace(*, CybORG: Any, B_lineAgent: Any, Sleep: Any, scenario: Path, seed: int) -> tuple[dict[str, list[str]], list[dict[str, Any]], dict[str, Any]]:
    env = CybORG(str(scenario), "sim", agents={"Red": B_lineAgent})
    reset = env.reset(agent="Blue", seed=seed)
    action_space = env.get_action_space("Blue")
    action_names = [action.__name__ for action, allowed in action_space["action"].items() if allowed]
    trace: list[dict[str, Any]] = []
    for step in range(4):
        result = env.step(agent="Blue", action=Sleep())
        trace.append(
            {
                "step": step,
                "blue_action": str(env.get_last_action("Blue")),
                "red_action": str(env.get_last_action("Red")),
                "blue_reward": float(result.reward),
                "blue_success": str(result.observation.get("success")),
            }
        )
    return (
        assess_blue_action_classes(action_names),
        trace,
        {
            "observation_type": type(reset.observation).__name__,
            "observation_keys": sorted(reset.observation.keys()),
            "agent_execution_order": list(env.environment_controller.agent_interfaces.keys()),
        },
    )


def _operational_service_probe(
    *,
    CybORG: Any,
    B_lineAgent: Any,
    Sleep: Any,
    scenario: Path,
    seed: int,
    steps: int,
    host: str,
    process_name: str,
) -> dict[str, Any]:
    env = CybORG(str(scenario), "sim", agents={"Red": B_lineAgent})
    env.reset(agent="Blue", seed=seed)
    initial_active = _service_is_active(env, host=host, process_name=process_name)
    unavailable_duration = 0
    first_unavailable_step: int | None = None
    for step in range(steps):
        env.step(agent="Blue", action=Sleep())
        if not _service_is_active(env, host=host, process_name=process_name):
            unavailable_duration += 1
            if first_unavailable_step is None:
                first_unavailable_step = step
    breakdown = env.get_reward_breakdown("Blue").get(host)
    return {
        "steps": steps,
        "initial_service_active": initial_active,
        "first_unavailable_step": first_unavailable_step,
        "unavailable_duration": unavailable_duration,
        "final_service_active": _service_is_active(env, host=host, process_name=process_name),
        "final_red_action": str(env.get_last_action("Red")),
        "blue_reward_breakdown": {
            "confidentiality": float(getattr(breakdown, "confidentiality", 0.0)),
            "availability": float(getattr(breakdown, "availability", 0.0)),
        },
    }


def _service_is_active(env: Any, *, host: str, process_name: str) -> bool:
    state = env.get_true_state({host: {"Processes": ["All"], "System info": "All"}})
    processes = state[host].get("Processes", [])
    return any(process.get("Process Name") == process_name for process in processes)


def _pip_freeze() -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def _render_summary(summary: dict[str, Any]) -> str:
    audit = summary["semantic_audit"]
    metric = audit["metric_probe"]
    lines = [
        "# Order 7 Debugged CybORG Preflight",
        "",
        f"Status: `{summary['status']}`.",
        "",
        "## Provenance",
        "",
        f"- Upstream commit: `{summary['vendor_provenance']['upstream_commit']}`",
        f"- Source-tree SHA-256: `{summary['vendor_provenance']['source_tree_sha256_actual']}`",
        f"- CybORG version: `{audit['cyborg_version']}`",
        "",
        "## Interface And Metric",
        "",
        f"- Blue action classes missing from contract: `{audit['action_contract']['missing']}`",
        f"- Seed replay equal: `{audit['seed_replay_equal']}`",
        f"- Direct Blue observation: `{audit['direct_blue_observation_type']}`",
        f"- Challenge wrapper: `{audit['challenge_wrapper']['observation_shape']}` / `{audit['challenge_wrapper']['action_space']}`",
        f"- Operational-service first unavailable step: `{metric['first_unavailable_step']}`",
        f"- Operational-service unavailable duration: `{metric['unavailable_duration']}/{metric['steps']}`",
        f"- Metric replay equal: `{audit['metric_replay_equal']}`",
        "",
        "## Boundary",
        "",
        "This is a simulator/environment preflight only. It contains no adapter, governed comparison, transfer-study result, benchmark-generalisation claim, HIL execution, or deployment claim.",
        "",
    ]
    return "\n".join(lines)
