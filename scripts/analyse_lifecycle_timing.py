"""Analyse local sandbox lifecycle timing logs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.lifecycle_timing import (
    analyse_default_lifecycle_logs,
    analyse_lifecycle_config,
    write_lifecycle_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default="results/lifecycle_timing/")
    args = parser.parse_args()

    try:
        summary = analyse_lifecycle_config(args.config) if args.config else analyse_default_lifecycle_logs()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Lifecycle timing analysis failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    paths = write_lifecycle_outputs(summary, args.output_dir)
    for path in paths.values():
        print(f"Wrote {path}")
    totals = summary["totals"]
    print(f"Backends analysed: {totals['backend_count']}")
    print(f"Commands analysed: {totals['command_count']}")
    print(f"Events analysed: {totals['event_count']}")
    print(f"Real-actuation true count: {totals['real_actuation_true_count']}")
    print(f"Unsafe dependency count: {totals['unsafe_dependency_count']}")
    if totals["real_actuation_true_count"]:
        raise SystemExit("critical failure: lifecycle timing found real_actuation=true")
    if totals["unsafe_dependency_count"]:
        raise SystemExit("critical failure: lifecycle timing found unsafe dependency fields")


if __name__ == "__main__":
    main()
