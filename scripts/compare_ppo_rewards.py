"""Compare PPO reward-v0 and reward-v1 evaluation outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_reward_comparison import compare_ppo_rewards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reward-v0-metrics",
        default="results/ppo_policy_evaluation/real_eval_200k/metrics.csv",
    )
    parser.add_argument(
        "--reward-v1-metrics",
        default="results/ppo_policy_evaluation/reward_v1_exposure_highregret/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/reward_comparison",
    )
    args = parser.parse_args()

    paths = compare_ppo_rewards(
        reward_v0_metrics=Path(args.reward_v0_metrics),
        reward_v1_metrics=Path(args.reward_v1_metrics),
        output_dir=Path(args.output_dir),
    )
    for key, path in paths.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
