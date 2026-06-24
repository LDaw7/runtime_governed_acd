"""CLI for the Stage 4 budget-aware guard v2 matrix analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage4_budget_aware_guard import (  # noqa: E402
    run_stage4_budget_aware_guard_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/post_mvp_stage4_budget_aware_guard_v2_matrix.yaml"
    )
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    summary = run_stage4_budget_aware_guard_analysis(
        config_path=args.config,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "verdict": summary["verdict"],
                "episode_count": summary["episode_count"],
                "reconciliation": summary["reconciliation"],
                "gates": summary["gates"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
