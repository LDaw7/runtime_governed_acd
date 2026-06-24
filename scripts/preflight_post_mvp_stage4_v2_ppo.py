"""CLI for the Stage 4 v2 fixed-checkpoint PPO preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage4_v2_ppo_preflight import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PLAN_CONFIG,
    DEFAULT_RUNNER_CONFIG,
    run_ppo_checkpoint_preflight,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-config", default=str(DEFAULT_PLAN_CONFIG))
    parser.add_argument("--runner-config", default=str(DEFAULT_RUNNER_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    summary = run_ppo_checkpoint_preflight(
        plan_config_path=args.plan_config,
        runner_config_path=args.runner_config,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "checkpoint_count": summary["checkpoint_count"],
                "checkpoint_environment_cell_count": summary[
                    "checkpoint_environment_cell_count"
                ],
                "all_pass": summary["all_pass"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
