"""Compare PPO 50k and 200k policy-evaluation metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_training_duration import compare_ppo_training_duration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-metrics",
        default="results/ppo_policy_evaluation/real_eval/metrics.csv",
    )
    parser.add_argument(
        "--longer-metrics",
        default="results/ppo_policy_evaluation/real_eval_200k/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/training_duration_comparison",
    )
    parser.add_argument("--baseline-label", default="50k")
    parser.add_argument("--longer-label", default="200k")
    args = parser.parse_args()

    paths = compare_ppo_training_duration(
        baseline_metrics=Path(args.baseline_metrics),
        longer_metrics=Path(args.longer_metrics),
        output_dir=Path(args.output_dir),
        baseline_label=args.baseline_label,
        longer_label=args.longer_label,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
