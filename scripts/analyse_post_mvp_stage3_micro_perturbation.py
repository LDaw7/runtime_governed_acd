"""Analyse the post-MVP Stage 3 micro-perturbation matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage3_micro_perturbation import (  # noqa: E402
    DEFAULT_DESIGN_CONFIG,
    DEFAULT_RESULT_DIR,
    DEFAULT_STAGE2_DIRECT_TABLE,
    run_stage3_micro_perturbation_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design-config",
        default=str(DEFAULT_DESIGN_CONFIG),
        help="Stage 3 design config.",
    )
    parser.add_argument(
        "--result-dir",
        default=str(DEFAULT_RESULT_DIR),
        help="Directory containing Stage 3 per-cell metrics/logs.",
    )
    parser.add_argument(
        "--stage2-direct-table",
        default=str(DEFAULT_STAGE2_DIRECT_TABLE),
        help="Stage 2 direct comparison table for preregistered exposure thresholds.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory. Defaults to result-dir.",
    )
    args = parser.parse_args()

    report = run_stage3_micro_perturbation_analysis(
        design_config_path=args.design_config,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
        stage2_direct_table=args.stage2_direct_table,
    )
    verdict = report["pre_registered_stage3_verdict"]
    trace = report["trace_validation"]
    print(f"Stage 3 status: {report['status']}")
    print(f"Episodes: {report['episode_count']}")
    print(f"Pre-registered verdict: {verdict['verdict']}")
    print(f"Trace validation: {trace['status']}")
    print(f"Real-actuation truth markers: {trace['real_actuation_true_count']}")
    print(f"Wrote {report['outputs']['summary_md']}")
    print(f"Wrote {report['outputs']['summary_json']}")


if __name__ == "__main__":
    main()
