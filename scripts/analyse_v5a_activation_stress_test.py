"""Analyse the v5a activation stress-test outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.v5a_activation_stress import analyse_v5a_activation_stress  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/v5a_activation_stress_test.yaml",
        help="V5a activation stress-test config.",
    )
    parser.add_argument(
        "--metrics",
        "--input",
        dest="metrics",
        default=None,
        help="Metrics CSV. Defaults to output-dir/metrics.csv.",
    )
    parser.add_argument(
        "--logs",
        default=None,
        help="JSONL logs directory. Defaults to output-dir/logs.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/v5a_activation_stress_test",
        help="Stress-test output directory.",
    )
    args = parser.parse_args()

    report = analyse_v5a_activation_stress(
        config_path=args.config,
        metrics_csv=args.metrics,
        logs_dir=args.logs,
        output_dir=args.output_dir,
    )
    print(f"Episodes analysed: {report['episode_count']}")
    print(f"Natural stress scenario exists: {report['natural_stress_scenario']['exists']}")
    print(f"Status: {report['interpretation']['status']}")
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
