"""CLI for Order 5 transparent-inference attacker analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_order5_transparent_inference import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RESULT_DIR,
    run_order5_transparent_inference_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    summary = run_order5_transparent_inference_analysis(
        config_path=args.config,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "verdict": summary["verdict"],
                "episode_count": summary["episode_count"],
                "reconciliation": summary["reconciliation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
