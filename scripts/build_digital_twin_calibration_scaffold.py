"""Build the minimal digital-twin lifecycle calibration scaffold."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.digital_twin_calibration import (
    CALIBRATION_COMPLETE,
    build_calibration_scaffold,
    load_calibration_config,
    write_calibration_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/digital_twin_calibration_scaffold.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_calibration_config(args.config)
    output_dir = Path(args.output_dir) if args.output_dir else config.output_dir
    result = build_calibration_scaffold(config)
    paths = write_calibration_outputs(result, output_dir)

    for path in paths.values():
        print(f"Wrote {path}")
    print(f"Calibration status: {result['calibration_status']}")
    print(f"Pi evidence status: {result['pi_evidence_status']}")
    print(f"Calibration complete: {result['calibration_complete']}")
    print(f"No Pi evidence claimed: {result['no_pi_evidence_claimed']}")
    if result["calibration_complete"] is not CALIBRATION_COMPLETE:
        raise SystemExit(1)
    if result["calibration_complete"] and result["pi_evidence_status"] != "present":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
