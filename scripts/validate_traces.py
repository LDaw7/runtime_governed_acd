"""Validate JSONL traces for causal consistency."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.trace_validator import validate_log_path, write_validation_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="results/mvp_matrix/logs")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    log_path = Path(args.logs)
    output_dir = Path(args.output_dir) if args.output_dir else (
        log_path.parent if log_path.is_dir() else log_path.parent
    )
    result = validate_log_path(log_path)
    report_path, json_path = write_validation_outputs(result, output_dir)
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Trace validation: {len(result.failures)} failures, {len(result.warnings)} warnings")


if __name__ == "__main__":
    main()

