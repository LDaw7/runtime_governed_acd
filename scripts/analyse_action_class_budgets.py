"""Generate action-class budget ablation report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.action_class_budgets import write_action_class_budget_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/action_class_budget_ablation/metrics.csv")
    parser.add_argument("--logs", default="results/action_class_budget_ablation/logs")
    parser.add_argument(
        "--output",
        default="results/action_class_budget_ablation/action_class_budget_report.md",
    )
    args = parser.parse_args()
    path = write_action_class_budget_report(
        metrics_csv=args.metrics,
        logs_path=args.logs,
        output_path=args.output,
    )
    print(f"Wrote {path}")
    print(f"Wrote {Path(path).with_name('action_class_budget_summary.csv')}")
    print(f"Wrote {Path(path).with_name('action_class_budget_paired_deltas.csv')}")
    print(f"Wrote {Path(path).with_name('action_class_budget_reason_breakdown.csv')}")


if __name__ == "__main__":
    main()
