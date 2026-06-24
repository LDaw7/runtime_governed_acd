"""Generate shield-in-loop PPO cross-evaluation reports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_shield_in_loop import analyse_ppo_shield_in_loop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="results/ppo_policy_evaluation/shield_in_loop_cross_eval/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/shield_in_loop_cross_eval",
    )
    parser.add_argument(
        "--trace-report",
        default="results/ppo_policy_evaluation/shield_in_loop_cross_eval/trace_validation_report.md",
    )
    args = parser.parse_args()
    paths = analyse_ppo_shield_in_loop(
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
        trace_report=args.trace_report,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()

