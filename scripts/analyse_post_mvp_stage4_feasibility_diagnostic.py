"""CLI for the Stage 4a feasibility diagnostic (derived analysis only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage4_feasibility_diagnostic import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_STAGE3_RESULT_DIR,
    run_stage4_feasibility_diagnostic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--stage3-result-dir", default=str(DEFAULT_STAGE3_RESULT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    summary = run_stage4_feasibility_diagnostic(
        config_path=args.config,
        stage3_result_dir=args.stage3_result_dir,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "verdict": summary["verdict"],
                "episode_count": summary["episode_count"],
                "exposed_step_reconciliation": summary["exposed_step_reconciliation"],
                "cells_passing_feasibility_thresholds": summary[
                    "cells_passing_feasibility_thresholds"
                ],
                "recommendation": summary["recommendation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
