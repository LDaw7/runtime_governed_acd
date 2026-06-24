"""Audit mechanism and metric semantics for parametric shield sensitivity results."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.parametric_mechanism_audit import audit_parametric_mechanisms  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="results/parametric_vs_algorithmic_shield_sensitivity_10seed/metrics.csv",
        help="10-seed metrics CSV.",
    )
    parser.add_argument(
        "--logs",
        default="results/parametric_vs_algorithmic_shield_sensitivity_10seed/logs",
        help="10-seed JSONL log directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/parametric_vs_algorithmic_shield_sensitivity_10seed",
        help="Output directory for mechanism-audit artefacts.",
    )
    args = parser.parse_args()

    report = audit_parametric_mechanisms(
        metrics_csv=args.metrics,
        logs_dir=args.logs,
        output_dir=args.output_dir,
    )
    print(f"Runs audited: {report['run_count']}")
    print(f"Exposure trade-off status: {report['mechanism_interpretation']['exposure_tradeoff_status']}")
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
