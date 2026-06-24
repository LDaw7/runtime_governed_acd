"""Run post-MVP exposure-neutral Stage 0 analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_exposure_neutral import (  # noqa: E402
    DEFAULT_CONFIG,
    run_stage0_exposure_neutral_scan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Stage 0 analysis config.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory from config.",
    )
    args = parser.parse_args()

    report = run_stage0_exposure_neutral_scan(
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(f"Stage 0 status: {report['status']}")
    print(f"Cells ranked: {report['cell_count']}")
    print(f"Tier counts: {report['tier_counts']}")
    print(f"Stage 1 recommendation: {report['stage1_recommendation']['verdict']}")
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
