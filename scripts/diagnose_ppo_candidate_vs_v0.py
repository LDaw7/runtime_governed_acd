"""Generate focused PPO reward-v1 candidate-vs-v0 diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_candidate_vs_v0 import generate_candidate_vs_v0_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        default="results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix/logs",
    )
    parser.add_argument(
        "--metrics",
        default="results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/reward_v1_exposure_highregret_tracefix",
    )
    args = parser.parse_args()

    paths = generate_candidate_vs_v0_diagnostic(
        logs_path=args.logs,
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
