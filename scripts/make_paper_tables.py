"""Create compact CSV and Markdown tables from experiment metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.paper_tables import make_paper_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--condition-deltas", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    core_csv, core_md, tradeoff_csv, tradeoff_md = make_paper_tables(
        metrics_csv=args.metrics,
        condition_deltas_csv=args.condition_deltas,
        output_dir=args.output_dir,
    )
    print(f"Wrote {core_csv}")
    print(f"Wrote {core_md}")
    print(f"Wrote {tradeoff_csv}")
    print(f"Wrote {tradeoff_md}")


if __name__ == "__main__":
    main()
