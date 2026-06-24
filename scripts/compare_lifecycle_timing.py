"""Compare desktop and Pi lifecycle timing summaries when Pi data exists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.lifecycle_timing import compare_lifecycle_summaries, write_comparison_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", default="results/lifecycle_timing/lifecycle_timing_summary.json")
    parser.add_argument("--pi", default="results/pi_lifecycle_timing/lifecycle_timing_summary.json")
    parser.add_argument("--output-dir", default="results/lifecycle_timing_comparison/")
    args = parser.parse_args()

    desktop_path = Path(args.desktop)
    if not desktop_path.exists():
        print(f"Desktop lifecycle timing summary is missing: {desktop_path}", file=sys.stderr)
        raise SystemExit(1)
    desktop = json.loads(desktop_path.read_text(encoding="utf-8"))
    pi_path = Path(args.pi)
    pi = None
    if pi_path.exists():
        pi = json.loads(pi_path.read_text(encoding="utf-8"))
    result = compare_lifecycle_summaries(desktop, pi)
    result["desktop_summary_path"] = str(desktop_path)
    result["pi_summary_path"] = str(pi_path)
    paths = write_comparison_outputs(result, args.output_dir)
    for path in paths.values():
        print(f"Wrote {path}")
    print(f"Lifecycle timing comparison status: {result['status']}")
    if result.get("failures"):
        for failure in result["failures"]:
            print(f"Failure: {failure}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
