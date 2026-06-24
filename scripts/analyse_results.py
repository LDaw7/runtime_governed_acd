"""Summarise JSONL logs and generate basic plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from rgacd.analysis.plots import plot_summary
from rgacd.analysis.summarize import summarize_logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default="results/mvp_matrix/logs")
    parser.add_argument("--output-dir", default="results/mvp_matrix")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    csv_path = output_dir / "metrics.csv"
    rows = summarize_logs(args.log_dir, csv_path)
    plot_paths = plot_summary(csv_path, output_dir / "plots") if rows else []
    print(f"Wrote {len(rows)} rows to {csv_path}")
    print(f"Wrote {len(plot_paths)} plots to {output_dir / 'plots'}")


if __name__ == "__main__":
    main()

