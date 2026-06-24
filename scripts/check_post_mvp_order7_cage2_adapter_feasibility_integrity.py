"""Build the read-only integrity report for the historical Order 7 feasibility output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/post_mvp_order7_cage2_adapter_feasibility.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/post_mvp_order7_cage2_adapter_feasibility"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / "src"))
    from rgacd.analysis.cage2_feasibility_integrity import build_output_integrity_report

    report = build_output_integrity_report(
        project_root=root,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    target = root / args.output_dir / "feasibility_output_integrity.json"
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
