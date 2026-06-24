"""Compare paired control/shadow Pico shadow v2 runs and write a zero-drift parity diff."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.pico_shadow_v2_comparator import (
    compare_paired_runs,
    write_comparison_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-logs", required=True)
    parser.add_argument("--shadow-logs", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = compare_paired_runs(args.control_logs, args.shadow_logs)
    paths = write_comparison_outputs(result, args.output_dir)
    print(
        f"zero_drift={result.zero_drift} matched_keys={result.matched_keys} "
        f"drifts={len(result.drifts)} shadow_pico_events={result.shadow_pico_event_count}"
    )
    for path in paths.values():
        print(f"Wrote {path}")
    if not result.zero_drift:
        raise SystemExit("Paired comparison detected drift")


if __name__ == "__main__":
    main()
