"""Generate the v0-v2-v5a pending SAFE_MODE awareness report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.pending_safe_mode_awareness import (  # noqa: E402
    write_pending_safe_mode_awareness_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="results/pending_safe_mode_awareness_ablation/metrics.csv",
    )
    parser.add_argument(
        "--output",
        default=(
            "results/pending_safe_mode_awareness_ablation/"
            "pending_safe_mode_awareness_report.md"
        ),
    )
    args = parser.parse_args()
    path = write_pending_safe_mode_awareness_report(args.metrics, args.output)
    print(f"Wrote {path}")
    print(f"Wrote {Path(path).with_name('pending_safe_mode_awareness_summary.csv')}")
    print(f"Wrote {Path(path).with_name('pending_safe_mode_awareness_paired_deltas.csv')}")


if __name__ == "__main__":
    main()
