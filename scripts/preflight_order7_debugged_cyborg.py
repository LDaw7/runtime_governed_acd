"""Run the Order 7 CybORG++ Debugged_CybORG simulator preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.cage2_debugged_preflight import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    run_debugged_cyborg_preflight,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    summary = run_debugged_cyborg_preflight(
        config_path=args.config,
        output_dir=args.output_dir,
        project_root=args.project_root,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "cyborg_version": summary["semantic_audit"]["cyborg_version"],
                "source_tree_match": summary["vendor_provenance"]["source_tree_match"],
                "unavailable_duration": summary["semantic_audit"]["metric_probe"]["unavailable_duration"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
