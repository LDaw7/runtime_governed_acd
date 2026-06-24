"""Audit MVP metric CSV files for sanity and placeholder semantics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.compare_conditions import write_condition_deltas
from rgacd.analysis.sanity import audit_metrics_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/mvp_matrix/metrics.csv")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    output_dir = Path(args.output_dir) if args.output_dir else metrics_path.parent
    summary_path, report_path, findings = audit_metrics_csv(metrics_path, output_dir)
    deltas_path = output_dir / "condition_deltas.csv"
    deltas = write_condition_deltas(metrics_path, deltas_path)

    warnings = sum(1 for finding in findings if finding.severity == "warning")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    print(f"Wrote {deltas_path} ({len(deltas)} deltas)")
    print(f"Findings: {len(findings)} total, {warnings} warnings")


if __name__ == "__main__":
    main()

