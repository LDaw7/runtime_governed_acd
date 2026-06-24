"""Run the local HIL readiness gate."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil.readiness_gate import FAILED_INVALID_STATE, run_hil_readiness_gate, write_readiness_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hil_readiness_gate.yaml")
    parser.add_argument("--output-dir", default="results/hil_readiness_gate")
    args = parser.parse_args()

    result = run_hil_readiness_gate(args.config)
    report_path, json_path = write_readiness_outputs(result, args.output_dir)
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"HIL readiness verdict: {result.verdict}")
    print(f"Failures: {len(result.failures)}")
    print(f"Warnings: {len(result.warnings)}")
    print(f"Allowed-context matches: {len(result.allowed_contexts)}")
    if result.verdict == FAILED_INVALID_STATE:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
