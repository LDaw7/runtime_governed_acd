"""CLI for Stage 4 guard v2 deterministic and PPO confirmation analyses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage4_v2_confirmation import (  # noqa: E402
    DET_CONFIG,
    DET_RESULT,
    PLAN_CONFIG,
    PPO_CONFIG,
    PPO_RESULT,
    run_deterministic_confirmation_analysis,
    run_ppo_reuse_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("deterministic", "ppo"), required=True)
    parser.add_argument("--plan-config", default=str(PLAN_CONFIG))
    parser.add_argument("--runner-config")
    parser.add_argument("--result-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    if args.mode == "deterministic":
        summary = run_deterministic_confirmation_analysis(
            plan_config_path=args.plan_config,
            runner_config_path=args.runner_config or str(DET_CONFIG),
            result_dir=args.result_dir or str(DET_RESULT),
            output_dir=args.output_dir,
            project_root=args.project_root,
        )
    else:
        summary = run_ppo_reuse_analysis(
            plan_config_path=args.plan_config,
            runner_config_path=args.runner_config or str(PPO_CONFIG),
            result_dir=args.result_dir or str(PPO_RESULT),
            output_dir=args.output_dir,
            project_root=args.project_root,
        )
    print(json.dumps({"status": summary["status"], "verdict": summary["verdict"], "gates": summary["gates"]}, indent=2))


if __name__ == "__main__":
    main()
