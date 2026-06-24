"""Generate root-cause diagnostics for shield-ablation trade-offs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.diagnostics import generate_tradeoff_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="results/shield_ablation_20seed/logs")
    parser.add_argument("--metrics", default="results/shield_ablation_20seed/metrics.csv")
    parser.add_argument("--output-dir", default="results/shield_ablation_20seed")
    parser.add_argument(
        "--deterministic-report",
        default="results/deterministic_baseline_matrix/deterministic_baseline_report.md",
    )
    parser.add_argument(
        "--persistence-report",
        default="results/shield_ablation_20seed/ablation_persistence_report.md",
    )
    args = parser.parse_args()

    paths = generate_tradeoff_diagnostics(
        logs_path=args.logs,
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
        deterministic_report=args.deterministic_report,
        persistence_report=args.persistence_report,
    )
    for label, path in sorted(paths.items()):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
