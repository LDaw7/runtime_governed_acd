"""Train and evaluate PPO checkpoints without touching deterministic artefacts."""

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
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        default="configs/experiment_ppo_policy_evaluation_real.yaml",
        nargs="?",
    )
    parser.add_argument("--training-seeds", default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    data = load_yaml(config_path)
    settings = data.get("ppo_real_evaluation", data)
    output_dir = Path(settings.get("output_dir", "results/ppo_policy_evaluation/real_eval"))
    _assert_safe_output(output_dir)
    if args.overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_seeds = _parse_seeds(args.training_seeds) or [
        int(seed) for seed in settings.get("training_seeds", [101, 102, 103])
    ]
    total_timesteps = int(args.total_timesteps or settings.get("total_timesteps", 50_000))
    training_config = resolve_config_path(
        settings.get("training_config", "ppo_train_clean.yaml"),
        base_dir=config_path.parent,
    )
    training_root = Path(
        settings.get("training_output_root", "results/ppo_policy_evaluation/training")
    )
    _assert_safe_output(training_root)
    reward_config = settings.get("reward_config")
    resolved_reward_config = (
        str(resolve_config_path(reward_config, base_dir=config_path.parent))
        if reward_config
        else None
    )

    if not args.skip_training:
        for seed in training_seeds:
            seed_dir = training_root / f"seed_{seed}"
            _train_seed(
                training_config=training_config,
                output_dir=seed_dir,
                total_timesteps=total_timesteps,
                seed=seed,
                environment_tier=str(settings.get("training_environment_tier", "clean")),
                reward_config=resolved_reward_config,
            )

    work_dir = output_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    final_logs = output_dir / "logs"
    final_logs.mkdir(parents=True, exist_ok=True)

    baseline_config = _write_baseline_config(settings, config_path.parent, work_dir)
    baseline_output = work_dir / "baseline_eval"
    run_experiment(baseline_config, baseline_output)
    _copy_logs(baseline_output / "logs", final_logs)

    for seed in training_seeds:
        checkpoint = training_root / f"seed_{seed}" / "ppo_model.zip"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing PPO checkpoint for seed {seed}: {checkpoint}")
        ppo_config = _write_ppo_config(
            settings=settings,
            base_dir=config_path.parent,
            work_dir=work_dir,
            training_seed=seed,
            checkpoint=checkpoint,
            total_timesteps=total_timesteps,
        )
        ppo_output = work_dir / f"ppo_seed_{seed}"
        run_experiment(ppo_config, ppo_output)
        _copy_logs(ppo_output / "logs", final_logs)

    metrics_csv = output_dir / "metrics.csv"
    summarize_logs(final_logs, metrics_csv)
    plot_summary(metrics_csv, output_dir / "plots")
    print(f"Wrote combined PPO real-evaluation metrics to {metrics_csv}")
    print(f"Training seeds: {training_seeds}")
    print(f"Evaluation rows are under {output_dir}")


def _train_seed(
    *,
    training_config: Path,
    output_dir: Path,
    total_timesteps: int,
    seed: int,
    environment_tier: str,
    reward_config: str | None = None,
) -> None:
    command = [
        sys.executable,
        "scripts/train_ppo.py",
        str(training_config),
        "--output-dir",
        str(output_dir),
        "--total-timesteps",
        str(total_timesteps),
        "--seed",
        str(seed),
        "--environment-tier",
        environment_tier,
    ]
    if reward_config:
        command.extend(["--reward-config", reward_config])
    subprocess.run(command, cwd=ROOT, check=True)


def _write_baseline_config(settings: dict[str, Any], base_dir: Path, work_dir: Path) -> Path:
    config = {
        "experiment": {
            "name": "ppo_policy_evaluation_real_baselines",
            "output_dir": str(work_dir / "baseline_eval"),
            "seeds": [int(seed) for seed in settings["evaluation_seeds"]],
            "episodes_per_seed": int(settings.get("episodes_per_seed", 1)),
            "max_steps": int(settings.get("max_steps", 60)),
            **_reward_config_fields(settings, base_dir),
            "agents": [str(agent) for agent in settings.get("baseline_agents", [])],
            "shield_variants": [
                {
                    "name": "no_shield",
                    "shield_enabled": False,
                    "agents": [str(agent) for agent in settings.get("baseline_agents", [])],
                }
            ],
            "environments": [
                str(resolve_config_path(path, base_dir=base_dir))
                for path in settings["environments"]
            ],
        }
    }
    return _write_config(work_dir / "baseline_eval.yaml", config)


def _write_ppo_config(
    *,
    settings: dict[str, Any],
    base_dir: Path,
    work_dir: Path,
    training_seed: int,
    checkpoint: Path,
    total_timesteps: int,
) -> Path:
    variants = []
    for item in settings["shield_variants"]:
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
    config = {
        "experiment": {
            "name": f"ppo_policy_evaluation_real_train_seed_{training_seed}",
            "output_dir": str(work_dir / f"ppo_seed_{training_seed}"),
            "seeds": [int(seed) for seed in settings["evaluation_seeds"]],
            "episodes_per_seed": int(settings.get("episodes_per_seed", 1)),
            "max_steps": int(settings.get("max_steps", 60)),
            **_reward_config_fields(settings, base_dir),
            "agents": [str(settings.get("ppo_agent", "ppo_agent"))],
            "agent_configs": {
                str(settings.get("ppo_agent", "ppo_agent")): {
                    "checkpoint_path": str(checkpoint),
                    "ppo_checkpoint": str(checkpoint),
                    "deterministic": True,
                    "training_seed": int(training_seed),
                    "ppo_training_timesteps": int(total_timesteps),
                    "reward_version": str(settings.get("reward_version", "reward_v0_original")),
                }
            },
            "environments": [
                str(resolve_config_path(path, base_dir=base_dir))
                for path in settings["environments"]
            ],
            "shield_variants": variants,
        }
    }
    return _write_config(work_dir / f"ppo_seed_{training_seed}.yaml", config)


def _write_config(path: Path, config: dict[str, Any]) -> Path:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _copy_logs(source: Path, target: Path) -> None:
    for path in source.glob("*.jsonl"):
        destination = target / path.name
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite log {destination}")
        shutil.copy2(path, destination)


def _parse_seeds(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _reward_config_fields(settings: dict[str, Any], base_dir: Path) -> dict[str, str]:
    reward_config = settings.get("reward_config")
    if not reward_config:
        return {}
    return {"reward_config": str(resolve_config_path(reward_config, base_dir=base_dir))}


def _assert_safe_output(output_dir: Path) -> None:
    normalized = Path(output_dir).as_posix()
    if not normalized.startswith("results/ppo_policy_evaluation/"):
        raise ValueError("PPO real evaluation outputs must stay under results/ppo_policy_evaluation/")
    for protected in PROTECTED_RESULTS:
        if output_dir == protected or protected in output_dir.parents:
            raise ValueError(f"Refusing to write PPO outputs into protected path {protected}")


if __name__ == "__main__":
    main()
