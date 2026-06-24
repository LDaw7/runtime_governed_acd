"""Analyse Pico shadow v2 observability JSONL logs (no-device, host-monotonic)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.pico_shadow_v2_observability_report import analyse_pico_shadow_v2_logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    paths = analyse_pico_shadow_v2_logs(args.logs, args.output_dir)
    for path in paths.values():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
