"""Train a small Stable-Baselines3 PPO policy for rgacd evaluation."""

from __future__ import annotations

import argparse
import json
from importlib import import_module, util
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.envs.gym_wrapper import CyberDefenceGymWrapper
from rgacd.envs.rewards import RewardConfig
from rgacd.experiments.config import load_yaml, resolve_config_path


ENV_BY_TIER = {
    "clean": "env_clean.yaml",
    "clean_simulation": "env_clean.yaml",
    "tier1": "env_degraded_tier1.yaml",
    "degraded_tier1": "env_degraded_tier1.yaml",
    "tier2": "env_degraded_tier2.yaml",
    "degraded_tier2": "env_degraded_tier2.yaml",
    "tier3": "env_degraded_tier3.yaml",
    "degraded_tier3": "env_degraded_tier3.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Experiment or training YAML config path.")
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/training",
        help="Directory for PPO checkpoint and training artefacts.",
    )
    parser.add_argument("--total-timesteps", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--environment-tier", default="clean")
    parser.add_argument("--reward-config", default=None)
    parser.add_argument("--shield-config", default=None)
    parser.add_argument("--shield-variant", default=None)
    parser.add_argument("--eval-freq", type=int, default=0)
    args = parser.parse_args()

    if util.find_spec("stable_baselines3") is None:
        raise SystemExit(
            "Stable-Baselines3 is not installed. Install optional RL dependencies "
            "with `python -m pip install -e .[rl]` before running PPO training."
        )

    stable_baselines3 = import_module("stable_baselines3")
    PPO = stable_baselines3.PPO

    config_path = Path(args.config)
    config_data = load_yaml(config_path)
    settings = config_data.get("ppo_training", config_data.get("experiment", config_data))
    max_steps = int(settings.get("max_steps", 60))
    env_config = _resolve_env_config(config_path, args.environment_tier)
    reward_config = _resolve_reward_config(config_path, args.reward_config, settings)
    shield_config, shield_variant = _resolve_training_shield(
        config_path=config_path,
        shield_config_arg=args.shield_config,
        shield_variant_arg=args.shield_variant,
        settings=settings,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = CyberDefenceGymWrapper.from_config_path(
        env_config,
        max_steps=max_steps,
        reward_config=reward_config,
        shield_config=shield_config,
        shield_variant=shield_variant,
    )
    rollout_steps = min(128, max(16, int(args.total_timesteps)))
    batch_size = min(64, rollout_steps)
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        verbose=0,
        n_steps=rollout_steps,
        batch_size=batch_size,
        device="cpu",
    )
    model.learn(total_timesteps=int(args.total_timesteps), progress_bar=False)

    checkpoint = output_dir / "ppo_model.zip"
    model.save(str(checkpoint))
    shutil.copy2(config_path, output_dir / "training_config.yaml")
    training_log = {
        "config": str(config_path),
        "environment_config": str(env_config),
        "environment_tier": args.environment_tier,
        "total_timesteps": int(args.total_timesteps),
        "seed": int(args.seed),
        "eval_freq": int(args.eval_freq),
        "checkpoint": str(checkpoint),
        "reward_config": reward_config.name,
        "reward_version": reward_config.name,
        "shield_in_loop": shield_config is not None,
        "training_shield_config": str(shield_config) if shield_config else None,
        "training_shield_variant": shield_variant,
        "reward_is_training_only": True,
    }
    (output_dir / "training_log.json").write_text(
        json.dumps(training_log, indent=2), encoding="utf-8"
    )
    (output_dir / "training_summary.md").write_text(
        _summary(training_log), encoding="utf-8"
    )
    print(f"Wrote PPO checkpoint to {checkpoint}")


def _resolve_env_config(config_path: Path, environment_tier: str) -> Path:
    tier = environment_tier.strip()
    tier_path = Path(tier)
    if tier_path.suffix in {".yaml", ".yml"}:
        return resolve_config_path(tier_path, base_dir=config_path.parent)
    if tier not in ENV_BY_TIER:
        valid = ", ".join(sorted(ENV_BY_TIER))
        raise ValueError(f"Unknown environment tier {tier!r}; valid values: {valid}")
    return resolve_config_path(ENV_BY_TIER[tier], base_dir=config_path.parent)


def _resolve_reward_config(
    config_path: Path, reward_config_arg: str | None, settings: dict[str, object]
) -> RewardConfig:
    reward_config = reward_config_arg or settings.get("reward_config")
    if reward_config:
        path = resolve_config_path(str(reward_config), base_dir=config_path.parent)
        return RewardConfig.from_dict(load_yaml(path))
    if isinstance(settings.get("reward"), dict):
        return RewardConfig.from_dict(settings["reward"])  # type: ignore[arg-type]
    return RewardConfig()


def _resolve_training_shield(
    *,
    config_path: Path,
    shield_config_arg: str | None,
    shield_variant_arg: str | None,
    settings: dict[str, object],
) -> tuple[Path | None, str]:
    shield_in_loop = settings.get("shield_in_loop")
    shield_config = shield_config_arg
    shield_variant = shield_variant_arg
    if isinstance(shield_in_loop, dict):
        enabled = bool(shield_in_loop.get("enabled", False))
        if enabled:
            shield_config = shield_config or str(shield_in_loop.get("shield_config", ""))
            shield_variant = shield_variant or str(
                shield_in_loop.get("shield_variant", "training_shield")
            )
    if not shield_config:
        return None, "no_shield"
    return (
        resolve_config_path(str(shield_config), base_dir=config_path.parent),
        shield_variant or Path(str(shield_config)).stem,
    )


def _summary(training_log: dict[str, object]) -> str:
    return "\n".join(
        [
            "# PPO Training Summary",
            "",
            "This checkpoint is for policy evaluation only. Reward is training feedback, not primary research evidence.",
            "",
            f"- Config: `{training_log['config']}`",
            f"- Environment config: `{training_log['environment_config']}`",
            f"- Environment tier: `{training_log['environment_tier']}`",
            f"- Reward config: `{training_log['reward_config']}`",
            f"- Shield-in-loop: {training_log['shield_in_loop']}",
            f"- Training shield variant: `{training_log['training_shield_variant']}`",
            f"- Total timesteps: {training_log['total_timesteps']}",
            f"- Seed: {training_log['seed']}",
            f"- Checkpoint: `{training_log['checkpoint']}`",
            "",
        ]
    )


if __name__ == "__main__":
    main()
