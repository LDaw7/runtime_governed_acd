"""Validate fixed PPO artifacts before the Stage 4 v2 reuse evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rgacd.envs.actions import ActionName
from rgacd.experiments.config import load_yaml, resolve_config_path
from rgacd.experiments.runner import build_environment
from rgacd.results.manifest import create_result_manifest, write_result_manifest
from rgacd.safety.audit import assert_no_approval_file


DEFAULT_PLAN_CONFIG = Path("configs/post_mvp_stage4_v2_confirmation_and_ppo_plan.yaml")
DEFAULT_RUNNER_CONFIG = Path("configs/post_mvp_stage4_v2_ppo_multicheckpoint_eval.yaml")
DEFAULT_OUTPUT_DIR = Path(
    "results/post_mvp_exposure_neutral_shield/stage4_v2_ppo_multicheckpoint_eval/preflight"
)


def run_ppo_checkpoint_preflight(
    *,
    plan_config_path: str | Path = DEFAULT_PLAN_CONFIG,
    runner_config_path: str | Path = DEFAULT_RUNNER_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Check hashes, provenance, and predict compatibility without an episode run."""

    assert_no_approval_file(project_root)
    plan_path = Path(plan_config_path)
    runner_path = Path(runner_config_path)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    plan = load_yaml(plan_path)["stage4_v2_confirmation_and_ppo_plan"][
        "ppo_reuse_evaluation"
    ]
    experiment = load_yaml(runner_path)["experiment"]
    expected = {str(item["id"]): item for item in plan["checkpoints"]}
    agent_configs = {
        str(name): value
        for name, value in experiment["agent_configs"].items()
        if isinstance(value, dict)
    }
    if len(expected) != 6 or len(agent_configs) != 6:
        raise ValueError("Expected exactly six pinned PPO checkpoints and aliases")

    environments = [
        resolve_config_path(path, base_dir=runner_path.parent)
        for path in experiment["environments"]
    ]
    rows: list[dict[str, Any]] = []
    for alias, config in sorted(agent_configs.items()):
        checkpoint_id = str(config["checkpoint_id"])
        source = expected.get(checkpoint_id)
        if source is None:
            raise ValueError(f"Runner alias {alias} is not in the reviewed checkpoint list")
        checkpoint_path = Path(str(config["checkpoint_path"]))
        provenance_path = Path(str(config["training_provenance"]))
        actual_hash = _sha256(checkpoint_path) if checkpoint_path.is_file() else ""
        identity_ok = (
            str(source["path"]) == str(config["checkpoint_path"])
            and str(source["sha256"]) == str(config["checkpoint_sha256"])
            and str(source["training_provenance"]) == str(config["training_provenance"])
            and actual_hash == str(source["sha256"])
            and provenance_path.is_file()
        )
        for env_path in environments:
            row = _check_checkpoint_environment(
                alias=alias,
                checkpoint_id=checkpoint_id,
                checkpoint_family=str(config["checkpoint_family"]),
                checkpoint_path=checkpoint_path,
                expected_hash=str(source["sha256"]),
                actual_hash=actual_hash,
                provenance_path=provenance_path,
                environment_path=env_path,
                identity_ok=identity_ok,
            )
            rows.append(row)

    all_pass = bool(rows) and all(bool(row["preflight_pass"]) for row in rows)
    summary = {
        "status": "stage4_v2_ppo_checkpoint_preflight_complete",
        "checkpoint_count": len(expected),
        "checkpoint_environment_cell_count": len(rows),
        "all_pass": all_pass,
        "rows": rows,
        "claim_boundary": {
            "ppo_reuse_evaluation_only": True,
            "ppo_retraining": False,
            "episode_run_performed": False,
            "real_hil": False,
            "pico_execution": False,
        },
    }
    outputs = {
        "csv": target / "checkpoint_preflight.csv",
        "json": target / "checkpoint_preflight.json",
        "md": target / "checkpoint_preflight.md",
    }
    _write_csv(rows, outputs["csv"])
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    outputs["md"].write_text(_render(summary), encoding="utf-8")
    manifest = create_result_manifest(
        run_name="post_mvp_stage4_v2_ppo_checkpoint_preflight",
        command=["python", "scripts/preflight_post_mvp_stage4_v2_ppo.py"],
        config_path=runner_path,
        output_dir=target,
        inputs=[plan_path, runner_path, *[Path(item["path"]) for item in expected.values()]],
        generated_files=list(outputs.values()),
        safety_summary={
            "ppo_retraining": False,
            "episode_run_performed": False,
            "checkpoint_environment_cells": len(rows),
            "all_checks_pass": all_pass,
            "approval_file_created": False,
        },
        claim_boundary=(
            "Checkpoint identity and compatibility preflight only. No PPO training or "
            "episode evaluation; no hardware, HIL, calibration, or result claim."
        ),
        notes=["Every checkpoint is hash-pinned by the reviewed plan."],
    )
    manifest_paths = write_result_manifest(target, manifest)
    summary["outputs"] = {key: str(value) for key, value in outputs.items()}
    summary["outputs"].update({key: str(value) for key, value in manifest_paths.items()})
    outputs["json"].write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if not all_pass:
        raise RuntimeError("PPO checkpoint preflight failed; evaluation is blocked")
    return summary


def _check_checkpoint_environment(
    *,
    alias: str,
    checkpoint_id: str,
    checkpoint_family: str,
    checkpoint_path: Path,
    expected_hash: str,
    actual_hash: str,
    provenance_path: Path,
    environment_path: Path,
    identity_ok: bool,
) -> dict[str, Any]:
    try:
        from stable_baselines3 import PPO

        model = PPO.load(str(checkpoint_path), device="cpu")
        env, condition = build_environment(environment_path)
        state, _info = env.reset(seed=1)
        observation = np.asarray(state.to_vector(), dtype=np.float32)
        action_index, _ = model.predict(observation, deterministic=True)
        action_value = int(np.asarray(action_index).item())
        model_observation_shape = tuple(int(value) for value in model.observation_space.shape)
        model_action_count = int(model.action_space.n)
        observation_ok = model_observation_shape == tuple(observation.shape)
        action_space_ok = model_action_count == len(ActionName)
        prediction_ok = 0 <= action_value < len(ActionName)
        error = ""
    except Exception as exc:  # pragma: no cover - exercised in failed preflight only.
        condition = environment_path.stem
        model_observation_shape = ()
        model_action_count = 0
        observation = np.asarray([], dtype=np.float32)
        action_value = -1
        observation_ok = False
        action_space_ok = False
        prediction_ok = False
        error = f"{type(exc).__name__}: {exc}"
    passed = identity_ok and observation_ok and action_space_ok and prediction_ok
    return {
        "agent_alias": alias,
        "checkpoint_id": checkpoint_id,
        "checkpoint_family": checkpoint_family,
        "checkpoint_path": str(checkpoint_path),
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "training_provenance": str(provenance_path),
        "environment": condition,
        "identity_ok": identity_ok,
        "model_observation_shape": str(model_observation_shape),
        "environment_observation_shape": str(tuple(observation.shape)),
        "observation_space_ok": observation_ok,
        "model_action_count": model_action_count,
        "expected_action_count": len(ActionName),
        "action_space_ok": action_space_ok,
        "deterministic_prediction_index": action_value,
        "prediction_ok": prediction_ok,
        "preflight_pass": passed,
        "error": error,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _render(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Guard v2 PPO Checkpoint Preflight",
        "",
        f"Status: `{summary['status']}`. All pass: `{summary['all_pass']}`.",
        "",
        "| Alias | Checkpoint | Family | Environment | Identity | Observation | Action | Predict | Pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["rows"]:
        lines.append(
            "| {agent_alias} | {checkpoint_id} | {checkpoint_family} | {environment} | "
            "{identity_ok} | {observation_space_ok} | {action_space_ok} | {prediction_ok} | "
            "{preflight_pass} |".format(**row)
        )
    lines += [
        "",
        "This preflight loads existing checkpoints and predicts one action from an "
        "initial simulated state. It performs no PPO training and no evaluation episode.",
        "",
    ]
    return "\n".join(lines)
