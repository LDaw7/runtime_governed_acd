"""Analyse the structural component ablation for candidate shield variants."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.shield_component_ablation import analyse_shield_component_ablation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/shield_component_ablation.yaml",
        help="Component ablation experiment config.",
    )
    parser.add_argument(
        "--metrics",
        "--input",
        dest="metrics",
        default=None,
        help="Metrics CSV. Defaults to the config output_dir/metrics.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to the metrics CSV directory.",
    )
    args = parser.parse_args()

    report = analyse_shield_component_ablation(
        config_path=args.config,
        metrics_csv=args.metrics,
        output_dir=args.output_dir,
    )
    print(f"Episodes analysed: {report['episode_count']}")
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
