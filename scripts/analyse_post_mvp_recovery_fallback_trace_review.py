"""Review recovery/fallback pressure in existing Stage 2 traces."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_recovery_fallback_trace_review import (  # noqa: E402
    DEFAULT_CONFIG,
    run_recovery_fallback_pressure_review,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Trace-review config.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory. Defaults to config output_dir.",
    )
    args = parser.parse_args()

    report = run_recovery_fallback_pressure_review(
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(f"Trace-review status: {report['status']}")
    print(f"Seed pressure rows: {report['seed_pressure_rows']}")
    print(report["headline"])
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
