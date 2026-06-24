"""Generate the v0-vs-v2 safe-mode idempotence report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.safe_mode_idempotence import write_safe_mode_idempotence_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/safe_mode_idempotence_ablation/metrics.csv")
    parser.add_argument(
        "--output",
        default="results/safe_mode_idempotence_ablation/safe_mode_idempotence_report.md",
    )
    args = parser.parse_args()
    path = write_safe_mode_idempotence_report(args.metrics, args.output)
    print(f"Wrote {path}")
    print(f"Wrote {Path(path).with_suffix('.csv')}")


if __name__ == "__main__":
    main()
