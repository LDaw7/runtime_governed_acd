"""CLI for the post-MVP Stage 4 multi-cell generality analyzer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.post_mvp_stage4_generality import (  # noqa: E402
    run_stage4_generality_analysis,
)

DEFAULT_RESULT = "results/post_mvp_exposure_neutral_shield/stage4_cross_cell_generality_matrix"
DEFAULT_OUTPUT = "results/post_mvp_exposure_neutral_shield/stage4_cross_cell_generality_matrix/analysis"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", default=DEFAULT_RESULT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--label", default="stage4_cross_cell_generality")
    parser.add_argument("--guard-variant", default="stage4_coverage_continuity_guard")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    summary = run_stage4_generality_analysis(
        result_dir=args.result_dir,
        output_dir=args.output_dir,
        label=args.label,
        guard_variant=args.guard_variant,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "label": summary["label"],
                "verdict": summary["verdict"],
                "reconciliation": summary["reconciliation"],
                "high_exposure_cells_with_material_reduction": summary[
                    "high_exposure_cells_with_material_reduction"
                ],
                "cell_evaluations": summary["cell_evaluations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
