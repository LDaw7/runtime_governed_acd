"""Build the primary-results synthesis for shield sensitivity findings."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.primary_results_synthesis import (  # noqa: E402
    DEFAULT_COMPONENT_ABLATION_JSON,
    DEFAULT_COMPONENT_COMPOSITION_JSON,
    DEFAULT_MECHANISM_JSON,
    DEFAULT_SENSITIVITY_JSON,
    DEFAULT_V5A_STRESS_JSON,
    build_primary_results_synthesis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sensitivity",
        default=str(DEFAULT_SENSITIVITY_JSON),
        help="Sensitivity interpretation JSON.",
    )
    parser.add_argument(
        "--mechanism",
        default=str(DEFAULT_MECHANISM_JSON),
        help="Mechanism audit JSON.",
    )
    parser.add_argument(
        "--component-ablation",
        default=str(DEFAULT_COMPONENT_ABLATION_JSON),
        help="Component ablation report JSON.",
    )
    parser.add_argument(
        "--component-composition",
        default=str(DEFAULT_COMPONENT_COMPOSITION_JSON),
        help="Component composition audit JSON.",
    )
    parser.add_argument(
        "--v5a-stress",
        default=str(DEFAULT_V5A_STRESS_JSON),
        help="V5a activation stress report JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/primary_results_synthesis",
        help="Output directory for the synthesis report and tables.",
    )
    args = parser.parse_args()

    report = build_primary_results_synthesis(
        sensitivity_json=args.sensitivity,
        mechanism_json=args.mechanism,
        component_ablation_json=args.component_ablation,
        component_composition_json=args.component_composition,
        v5a_stress_json=args.v5a_stress,
        output_dir=args.output_dir,
    )
    print(f"Primary findings: {len(report['primary_findings'])}")
    print(f"Episode count: {report['episode_count']}")
    print(f"Wrote {report['outputs']['markdown']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
