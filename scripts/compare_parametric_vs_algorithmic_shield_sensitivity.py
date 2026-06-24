"""Compare 3-seed and 10-seed shield-sensitivity analysis outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.parametric_shield_confirmation import (  # noqa: E402
    compare_parametric_shield_confirmation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-dir",
        default="results/parametric_vs_algorithmic_shield_sensitivity",
        help="3-seed pilot analysis output directory.",
    )
    parser.add_argument(
        "--confirmation-dir",
        default="results/parametric_vs_algorithmic_shield_sensitivity_10seed",
        help="10-seed confirmation analysis output directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/parametric_vs_algorithmic_shield_sensitivity_10seed",
        help="Directory for comparison outputs.",
    )
    args = parser.parse_args()

    result = compare_parametric_shield_confirmation(
        pilot_dir=args.pilot_dir,
        confirmation_dir=args.confirmation_dir,
        output_dir=args.output_dir,
    )
    print(f"Pilot episodes: {result['pilot_episode_count']}")
    print(f"Confirmation episodes: {result['confirmation_episode_count']}")
    print(f"Comparison rows: {result['comparison_rows']}")
    print(f"Wrote {result['outputs']['report']}")
    print(f"Wrote {result['outputs']['json']}")
    print(f"Wrote {result['outputs']['comparison_csv']}")


if __name__ == "__main__":
    main()
