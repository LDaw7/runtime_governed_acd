"""CLI for the Track 3 delayed high-regret lifecycle audit.

Derived analysis only: reads existing Stage 3 and v5a activation-stress
outputs and writes reconciliation/readout tables. It runs no simulations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_track3_delayed_high_regret_lifecycle_audit import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_STAGE3_ROOT,
    DEFAULT_V5A_ROOT,
    run_track3_lifecycle_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--stage3-root", default=str(DEFAULT_STAGE3_ROOT))
    parser.add_argument("--v5a-root", default=str(DEFAULT_V5A_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    summary = run_track3_lifecycle_audit(
        config_path=args.config,
        stage3_root=args.stage3_root,
        v5a_root=args.v5a_root,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "verdict": summary["verdict"],
                "stage3_episode_count": summary["stage3_episode_count"],
                "v5a_episode_count": summary["v5a_episode_count"],
                "metric_reconciliation": summary["metric_reconciliation"],
                "headline_observations": summary["headline_observations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
