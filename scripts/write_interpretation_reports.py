"""Write conservative interpretation reports for deterministic non-RL runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.interpretation import (
    write_ablation_persistence_report,
    write_deterministic_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deterministic-metrics", default=None)
    parser.add_argument("--deterministic-report", default=None)
    parser.add_argument("--smoke-ablation-metrics", default=None)
    parser.add_argument("--expanded-ablation-metrics", default=None)
    parser.add_argument("--persistence-report", default=None)
    args = parser.parse_args()

    if args.deterministic_metrics:
        report = Path(args.deterministic_report) if args.deterministic_report else (
            Path(args.deterministic_metrics).parent / "deterministic_baseline_report.md"
        )
        path = write_deterministic_report(args.deterministic_metrics, report)
        print(f"Wrote {path}")

    if args.smoke_ablation_metrics and args.expanded_ablation_metrics:
        report = Path(args.persistence_report) if args.persistence_report else (
            Path(args.expanded_ablation_metrics).parent / "ablation_persistence_report.md"
        )
        path = write_ablation_persistence_report(
            args.smoke_ablation_metrics,
            args.expanded_ablation_metrics,
            report,
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
