"""CLI for the post-MVP Stage 3 mechanism postmortem (derived analysis only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage3_mechanism_postmortem import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PRESSURE_TABLE,
    DEFAULT_RESULT_DIR,
    run_stage3_mechanism_postmortem,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--pressure-table", default=str(DEFAULT_PRESSURE_TABLE))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    summary = run_stage3_mechanism_postmortem(
        config_path=args.config,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
        pressure_table=args.pressure_table,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "episode_count": summary["episode_count"],
                "exposed_step_reconciliation": summary["exposed_step_reconciliation"],
                "routing": summary["findings"]["routing"],
                "recommendation": summary["findings"]["recommendation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
