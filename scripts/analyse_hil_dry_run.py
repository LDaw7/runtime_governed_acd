"""Analyse HIL dry-run JSONL logs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.hil_dry_run import analyse_hil_dry_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    paths = analyse_hil_dry_run(args.logs, args.output_dir)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['report']}")


if __name__ == "__main__":
    main()
