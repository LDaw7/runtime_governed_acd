"""Check blocked/default Pi-local parity readiness outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil.pi_parity_readiness import (
    READY_VERDICT,
    check_pi_parity_readiness,
    write_pi_parity_readiness_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pi_local_parity_readiness.yaml")
    parser.add_argument("--suite-output-dir", default=None)
    parser.add_argument("--output-dir", default="results/pi_local_parity_readiness/")
    args = parser.parse_args()

    result = check_pi_parity_readiness(args.config, args.suite_output_dir)
    report_path, json_path = write_pi_parity_readiness_outputs(result, args.output_dir)
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Pi parity readiness verdict: {result.verdict}")
    print(f"Approval status: {result.approval_status}")
    print(f"Real actuation true count: {result.real_actuation_true_count}")
    print(f"Marker fixture ran: {result.marker_fixture_ran}")
    print(f"Dummy fixture ran: {result.dummy_fixture_ran}")
    print(f"Pico ran: {result.pico_ran}")
    print(f"Quorum ran: {result.quorum_ran}")
    if result.verdict != READY_VERDICT:
        for failure in result.failures:
            print(f"Failure: {failure}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
