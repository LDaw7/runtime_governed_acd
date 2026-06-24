"""Analyse parametric-vs-algorithmic shield sensitivity outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.parametric_shield_sensitivity import (  # noqa: E402
    analyse_parametric_shield_sensitivity,
)
from rgacd.analysis.parametric_shield_interpretation import (  # noqa: E402
    write_sensitivity_interpretation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/parametric_vs_algorithmic_shield_sensitivity.yaml",
        help="Sensitivity matrix experiment config.",
    )
    parser.add_argument(
        "--metrics",
        "--input",
        dest="metrics",
        default=None,
        help="Metrics CSV to analyse. Defaults to the experiment output_dir/metrics.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for analysis outputs. Defaults to the metrics CSV directory.",
    )
    args = parser.parse_args()

    result = analyse_parametric_shield_sensitivity(
        config_path=args.config,
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
    )
    print(f"Runnable status: {result['runnable_status']}")
    print(f"Injection gap: {result['injection_gap']}")
    print(f"Wrote {result['outputs']['report']}")
    print(f"Wrote {result['outputs']['json']}")
    interpretation_output_dir = args.output_dir
    if interpretation_output_dir is None:
        interpretation_output_dir = Path(result["outputs"]["report"]).parent
    interpretation = write_sensitivity_interpretation(interpretation_output_dir)
    print(f"Wrote {interpretation['outputs']['report']}")
    print(f"Wrote {interpretation['outputs']['json']}")


if __name__ == "__main__":
    main()
