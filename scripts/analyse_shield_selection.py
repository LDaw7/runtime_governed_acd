"""Generate the consolidated deterministic shield-selection report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.shield_selection import write_shield_selection_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="results/shield_selection_matrix/metrics.csv",
        help="Metrics CSV to analyse.",
    )
    parser.add_argument(
        "--output",
        default="results/shield_selection_matrix/shield_selection_report.md",
        help="Markdown report output path.",
    )
    args = parser.parse_args()
    report = write_shield_selection_report(
        metrics_csv=Path(args.metrics),
        output_path=Path(args.output),
    )
    print(f"Wrote {report}")
    print(f"Wrote {report.with_name('paired_shield_deltas.csv')}")
    print(f"Wrote {report.with_name('paired_shield_deltas.md')}")
    print(f"Wrote {report.with_name('shield_selection_frontier.csv')}")


if __name__ == "__main__":
    main()
