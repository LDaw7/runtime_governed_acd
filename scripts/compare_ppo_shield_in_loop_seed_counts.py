"""Compare 3-seed and 5-seed shield-in-loop PPO replications."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.ppo_shield_in_loop_seed_compare import (
    compare_shield_in_loop_seed_counts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-metrics",
        default="results/ppo_policy_evaluation/shield_in_loop_cross_eval/metrics.csv",
    )
    parser.add_argument(
        "--expanded-metrics",
        default="results/ppo_policy_evaluation/shield_in_loop_cross_eval_5seed/metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/ppo_policy_evaluation/shield_in_loop_seed_count_comparison",
    )
    parser.add_argument("--baseline-label", default="3seed")
    parser.add_argument("--expanded-label", default="5seed")
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Filename prefix for summary CSV/Markdown without extension.",
    )
    parser.add_argument(
        "--report-name",
        default="shield_in_loop_seed_count_report.md",
    )
    parser.add_argument(
        "--existing-seeds",
        default="101,102,103",
        help="Comma-separated seed group already represented by the baseline.",
    )
    parser.add_argument(
        "--new-seeds",
        default="104,105",
        help="Comma-separated new seed group introduced by the expanded run.",
    )
    parser.add_argument(
        "--verdict-mode",
        choices=["5seed", "10seed"],
        default="5seed",
    )
    args = parser.parse_args()
    seed_groups = {
        f"{args.expanded_label}_existing_{args.existing_seeds.replace(',', '_')}": set(
            _split_seeds(args.existing_seeds)
        ),
        f"{args.expanded_label}_new_{args.new_seeds.replace(',', '_')}": set(
            _split_seeds(args.new_seeds)
        ),
    }
    paths = compare_shield_in_loop_seed_counts(
        baseline_metrics=args.baseline_metrics,
        expanded_metrics=args.expanded_metrics,
        output_dir=args.output_dir,
        baseline_label=args.baseline_label,
        expanded_label=args.expanded_label,
        output_prefix=args.output_prefix,
        report_name=args.report_name,
        seed_groups=seed_groups,
        verdict_mode=args.verdict_mode,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


def _split_seeds(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    main()
