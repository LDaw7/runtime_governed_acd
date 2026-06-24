"""Generate PPO root-cause diagnostics from existing evaluation logs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_diagnostics import generate_ppo_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        default="results/ppo_policy_evaluation/real_eval/logs",
    )
    parser.add_argument(
        "--metrics",
        default="results/ppo_policy_evaluation/real_eval/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/real_eval",
    )
    args = parser.parse_args()

    paths = generate_ppo_diagnostics(
        logs_path=args.logs,
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
