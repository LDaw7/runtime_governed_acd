"""Run the safe Pi-local parity suite locally."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil.pi_local_parity import run_pi_local_parity_suite, write_parity_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pi_local_parity_suite.yaml")
    parser.add_argument("--output-dir", default="results/pi_local_parity_suite/")
    args = parser.parse_args()

    summary = run_pi_local_parity_suite(args.config, args.output_dir)
    report_path, json_path = write_parity_outputs(summary, args.output_dir)
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Pi-local parity steps: {', '.join(summary.steps) if summary.steps else 'none'}")
    print(f"Approval status: {summary.approval_status}")
    print(f"Pi parity readiness verdict: {summary.readiness_verdict}")
    print(f"Real actuation blocked: {summary.real_actuation_blocked}")
    print(f"Real actuation true count: {summary.real_actuation_true_count}")
    print(f"Marker fixture ran: {summary.marker_fixture_ran}")
    print(f"Dummy fixture ran: {summary.dummy_fixture_ran}")
    if summary.failures:
        for failure in summary.failures:
            print(f"Failure: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
