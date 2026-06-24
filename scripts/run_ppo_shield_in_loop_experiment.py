"""Train and cross-evaluate shield-in-loop PPO policies.

This orchestration keeps deterministic artefacts and previous PPO runs
untouched. It trains only the labelled shield-in-loop modes requested by the
config, then evaluates all PPO training modes under each evaluation shield.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.plots import plot_summary
from rgacd.analysis.summarize import summarize_logs
from rgacd.experiments.config import load_yaml, resolve_config_path
from rgacd.experiments.runner import run_experiment


PROTECTED_RESULTS = {
    Path("results/deterministic_baseline_matrix"),
    Path("results/shield_ablation_20seed"),
    Path("results/pending_safe_mode_awareness_ablation"),
    Path("results/action_class_budget_ablation"),
    Path("results/shield_selection_matrix"),
    Path("results/ppo_policy_evaluation/real_eval"),
    Path("results/ppo_policy_evaluation/real_eval_200k"),
    Path("results/ppo_policy_evaluation/reward_v1_exposure_highregret"),
    Path("results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        default="configs/experiment_ppo_shield_in_loop_cross_eval.yaml",
        nargs="?",
    )
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    data = load_yaml(config_path)
    settings = data.get("ppo_shield_in_loop", data)
    output_dir = Path(settings["output_dir"])
    _assert_safe_output(output_dir)
    if args.overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_dir = config_path.parent
    training_seeds = [int(seed) for seed in settings.get("training_seeds", [101, 102, 103])]
    total_timesteps = int(settings.get("total_timesteps", 200_000))
    reward_config = str(resolve_config_path(settings["reward_config"], base_dir=base_dir))
    checkpoint_records: list[dict[str, str]] = []

    if not args.skip_training:
        for mode in settings["training_modes"]:
            if not bool(mode.get("train", False)):
                continue
            checkpoint_records.extend(
                _train_mode(
                    mode=mode,
                    base_dir=base_dir,
                    training_seeds=training_seeds,
                    total_timesteps=total_timesteps,
                    environment_tier=str(settings.get("training_environment_tier", "clean")),
                    reward_config=reward_config,
                )
            )

    work_dir = output_dir / "_work"
    final_logs = output_dir / "logs"
    work_dir.mkdir(parents=True, exist_ok=True)
    final_logs.mkdir(parents=True, exist_ok=True)

    for mode in settings["training_modes"]:
        mode_name = str(mode["mode"])
        for seed in training_seeds:
            checkpoint = _find_checkpoint(mode, seed)
            eval_config = _write_eval_config(
                settings=settings,
                base_dir=base_dir,
                work_dir=work_dir,
                mode=mode,
                training_seed=seed,
                checkpoint=checkpoint,
                total_timesteps=total_timesteps,
            )
            mode_output = work_dir / f"{mode_name}_seed_{seed}"
            run_experiment(eval_config, mode_output)
            _copy_logs(mode_output / "logs", final_logs)

    metrics_csv = output_dir / "metrics.csv"
    summarize_logs(final_logs, metrics_csv)
    plot_summary(metrics_csv, output_dir / "plots")
    if checkpoint_records:
        _write_checkpoint_summary(checkpoint_records, output_dir)
    shutil.copy2(config_path, output_dir / "experiment_config.yaml")
    print(f"Wrote shield-in-loop cross-eval metrics to {metrics_csv}")
    print(f"Training seeds: {training_seeds}")
    print(f"Output directory: {output_dir}")


def _train_mode(
    *,
    mode: dict[str, Any],
    base_dir: Path,
    training_seeds: list[int],
    total_timesteps: int,
    environment_tier: str,
    reward_config: str,
) -> list[dict[str, str]]:
    training_config = resolve_config_path(mode["training_config"], base_dir=base_dir)
    checkpoint_root = Path(mode["checkpoint_root"])
    _assert_safe_output(checkpoint_root)
    records: list[dict[str, str]] = []
    for seed in training_seeds:
        existing_checkpoint = _find_checkpoint(mode, seed, required=False)
        if existing_checkpoint is not None:
            print(f"Reusing existing checkpoint {existing_checkpoint}")
            records.append(
                {
                    "mode": str(mode["mode"]),
                    "seed": str(seed),
                    "status": "reused",
                    "checkpoint": str(existing_checkpoint),
                }
            )
            continue
        seed_dir = checkpoint_root / f"seed_{seed}"
        checkpoint = seed_dir / "ppo_model.zip"
        command = [
            sys.executable,
            "scripts/train_ppo.py",
            str(training_config),
            "--output-dir",
            str(seed_dir),
            "--total-timesteps",
            str(total_timesteps),
            "--seed",
            str(seed),
            "--environment-tier",
            environment_tier,
            "--reward-config",
            reward_config,
        ]
        subprocess.run(command, cwd=ROOT, check=True)
        records.append(
            {
                "mode": str(mode["mode"]),
                "seed": str(seed),
                "status": "trained",
                "checkpoint": str(checkpoint),
            }
        )
    return records


def _checkpoint_roots(mode: dict[str, Any]) -> list[Path]:
    roots: list[Path] = []
    for raw in mode.get("checkpoint_search_roots", []):
        roots.append(Path(raw))
    root = Path(mode["checkpoint_root"])
    if root not in roots:
        roots.append(root)
    return roots


def _find_checkpoint(mode: dict[str, Any], seed: int, *, required: bool = True) -> Path | None:
    candidates = [root / f"seed_{seed}" / "ppo_model.zip" for root in _checkpoint_roots(mode)]
    for checkpoint in candidates:
        if checkpoint.exists():
            return checkpoint
    if required:
        joined = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"Missing checkpoint for mode {mode['mode']}, seed {seed}; checked: {joined}"
        )
    return None


def _write_eval_config(
    *,
    settings: dict[str, Any],
    base_dir: Path,
    work_dir: Path,
    mode: dict[str, Any],
    training_seed: int,
    checkpoint: Path,
    total_timesteps: int,
) -> Path:
    variants = []
    for item in settings["eval_shield_variants"]:
        shield_config = item.get("shield_config")
        variants.append(
            {
                "name": item["name"],
                "shield_enabled": bool(item.get("shield_enabled", False)),
                "shield_config": str(resolve_config_path(shield_config, base_dir=base_dir))
                if shield_config
                else None,
                "agents": [str(settings.get("ppo_agent", "ppo_agent"))],
            }
        )

    mode_name = str(mode["mode"])
    training_shield_variant = str(mode.get("training_shield_variant", "no_shield"))
    config = {
        "experiment": {
            "name": f"{settings.get('name', 'ppo_shield_in_loop')}_{mode_name}_train_seed_{training_seed}",
            "output_dir": str(work_dir / f"{mode_name}_seed_{training_seed}"),
            "seeds": [int(seed) for seed in settings["evaluation_seeds"]],
            "episodes_per_seed": int(settings.get("episodes_per_seed", 1)),
            "max_steps": int(settings.get("max_steps", 60)),
            "reward_config": str(resolve_config_path(settings["reward_config"], base_dir=base_dir)),
            "agents": [str(settings.get("ppo_agent", "ppo_agent"))],
            "agent_configs": {
                str(settings.get("ppo_agent", "ppo_agent")): {
                    "checkpoint_path": str(checkpoint),
                    "ppo_checkpoint": str(checkpoint),
                    "deterministic": True,
                    "training_seed": int(training_seed),
                    "ppo_training_timesteps": int(total_timesteps),
                    "ppo_training_mode": mode_name,
                    "training_shield_variant": training_shield_variant,
                    "reward_version": str(settings.get("reward_version", "reward_v1_exposure_highregret")),
                }
            },
            "environments": [
                str(resolve_config_path(path, base_dir=base_dir))
                for path in settings["environments"]
            ],
            "shield_variants": variants,
        }
    }
    return _write_config(work_dir / f"{mode_name}_seed_{training_seed}.yaml", config)


def _write_config(path: Path, config: dict[str, Any]) -> Path:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _write_checkpoint_summary(records: list[dict[str, str]], output_dir: Path) -> None:
    import csv

    csv_path = output_dir / "checkpoint_reuse_summary.csv"
    md_path = output_dir / "checkpoint_reuse_summary.md"
    fieldnames = ["mode", "seed", "status", "checkpoint"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# Checkpoint Reuse Summary",
        "",
        "| mode | seed | status | checkpoint |",
        "| --- | --- | --- | --- |",
    ]
    for row in records:
        lines.append(
            f"| {row['mode']} | {row['seed']} | {row['status']} | `{row['checkpoint']}` |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _copy_logs(source: Path, target: Path) -> None:
    for path in source.glob("*.jsonl"):
        destination = target / path.name
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite log {destination}")
        shutil.copy2(path, destination)


def _assert_safe_output(output_dir: Path) -> None:
    normalized = Path(output_dir).as_posix()
    if not normalized.startswith("results/ppo_policy_evaluation/"):
        raise ValueError("PPO shield-in-loop outputs must stay under results/ppo_policy_evaluation/")
    for protected in PROTECTED_RESULTS:
        if output_dir == protected or protected in output_dir.parents:
            raise ValueError(f"Refusing to write into protected path {protected}")


if __name__ == "__main__":
    main()
