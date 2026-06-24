"""Analyse the post-MVP exposure-neutral Stage 2 confirmation matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_exposure_neutral_stage2 import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_RESULT_DIR,
    run_stage2_confirmation_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Stage 2 config.")
    parser.add_argument(
        "--result-dir",
        default=str(DEFAULT_RESULT_DIR),
        help="Directory containing Stage 2 metrics/logs.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory. Defaults to result-dir.",
    )
    args = parser.parse_args()

    report = run_stage2_confirmation_analysis(
        config_path=args.config,
        result_dir=args.result_dir,
        output_dir=args.output_dir,
    )
    tier = report["stage0_tier_a_replication"]
    primary = report["primary_candidate_low_low_vs_v0_low_low"]
    confirmation = report["pre_registered_confirmation"]
    print(f"Stage 2 status: {report['status']}")
    print(f"Episodes: {report['episode_count']}")
    print(f"Pre-registered verdict: {confirmation['verdict']}")
    print(
        "Tier A replicated: "
        f"{tier['replicated_attack_and_exposure_improvement_cells']}/{tier['tested_tier_a_cells']}"
    )
    print(
        "Primary low/low both improved: "
        f"{primary['attack_and_exposure_improved_cells']}/{primary['tested_cells']}"
    )
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
