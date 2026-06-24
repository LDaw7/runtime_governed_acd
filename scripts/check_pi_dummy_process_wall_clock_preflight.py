"""Run the Pi dummy-process wall-clock preflight audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil.pi_dummy_process_wall_clock_preflight import (
    FAILED_INVALID_STATE,
    load_preflight_config,
    run_preflight,
    write_preflight_outputs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pi_dummy_process_wall_clock_preflight.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    result = run_preflight(args.config)
    cfg = load_preflight_config(args.config)
    output_dir = args.output_dir or cfg.output_dir
    paths = write_preflight_outputs(
        result,
        output_dir,
        config_path=args.config,
        command=[
            sys.executable,
            "scripts/check_pi_dummy_process_wall_clock_preflight.py",
            "--config",
            args.config,
            "--output-dir",
            str(output_dir),
        ],
    )

    print(f"Wrote {paths['report_md']}")
    print(f"Wrote {paths['report_json']}")
    print(f"Wrote {paths['events_jsonl']}")
    print(f"Preflight verdict: {result.verdict}")
    print("Reason codes: " + (", ".join(result.reason_codes) if result.reason_codes else "none"))
    print(f"Target hash status: {result.target_hash_status}")
    print("Fixture executable: false")

    return 1 if result.verdict == FAILED_INVALID_STATE else 0


if __name__ == "__main__":
    raise SystemExit(main())
