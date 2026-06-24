"""Analyse exposure-positive mechanism signals from existing Stage 2 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_exposure_positive_mechanism import (  # noqa: E402
    DEFAULT_CONFIG,
    run_exposure_positive_mechanism_diagnosis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Diagnosis config.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory. Defaults to config output_dir.",
    )
    args = parser.parse_args()

    report = run_exposure_positive_mechanism_diagnosis(
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(f"Diagnosis status: {report['status']}")
    print(f"Focus cells: {report['focus_cell_count']}")
    print(report["headline"])
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
