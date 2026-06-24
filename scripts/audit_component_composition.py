"""Audit candidate shield component composition and reason-code activation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.component_composition_audit import audit_component_composition  # noqa: E402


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
        "--logs",
        default=None,
        help="JSONL logs directory. Defaults to the config output_dir/logs.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to the config output_dir.",
    )
    args = parser.parse_args()

    report = audit_component_composition(
        config_path=args.config,
        metrics_csv=args.metrics,
        logs_dir=args.logs,
        output_dir=args.output_dir,
    )
    print(f"Candidate includes v5a: {report['candidate_includes_v5a']}")
    print(f"V5a status: {report['interpretation']['candidate_v5a_status']}")
    print(f"Wrote {report['outputs']['report']}")
    print(f"Wrote {report['outputs']['json']}")


if __name__ == "__main__":
    main()
