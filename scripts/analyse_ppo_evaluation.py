"""Generate PPO policy-evaluation reports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_evaluation import analyse_ppo_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="results/ppo_policy_evaluation/evaluation/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/evaluation",
    )
    parser.add_argument(
        "--trace-report",
        default="results/ppo_policy_evaluation/evaluation/trace_validation_report.md",
    )
    args = parser.parse_args()
    paths = analyse_ppo_evaluation(
        metrics_csv=Path(args.metrics),
        output_dir=Path(args.output_dir),
        trace_report=Path(args.trace_report),
    )
    for path in paths.values():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
