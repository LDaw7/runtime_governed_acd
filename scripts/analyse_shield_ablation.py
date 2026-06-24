"""Generate shield-ablation smoke-test summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.shield_ablation import analyse_shield_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/shield_ablation_smoke/metrics.csv")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    output_dir = Path(args.output_dir) if args.output_dir else metrics_path.parent
    summary_path, report_path, paired_path, rows = analyse_shield_ablation(
        metrics_path, output_dir
    )
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    print(f"Wrote {paired_path}")
    print(f"Shield ablation summary rows: {len(rows)}")


if __name__ == "__main__":
    main()
