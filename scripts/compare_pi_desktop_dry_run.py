"""Compare Pi local dry-run logs with desktop dry-run logs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.pi_dry_run_compare import compare_pi_desktop_dry_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop-logs", required=True)
    parser.add_argument("--pi-logs", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    paths = compare_pi_desktop_dry_run(args.desktop_logs, args.pi_logs, args.output_dir)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['report']}")


if __name__ == "__main__":
    main()
