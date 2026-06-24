"""Build the publishable-MVP evidence pack."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.analysis.publishable_mvp_evidence import (
    build_publishable_mvp_evidence_pack,
    load_evidence_pack_config,
    write_evidence_pack_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/publishable_mvp_evidence_pack.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_evidence_pack_config(args.config)
    output_dir = Path(args.output_dir) if args.output_dir else config.output_dir
    pack = build_publishable_mvp_evidence_pack(config)
    command = [
        sys.executable,
        "scripts/build_publishable_mvp_evidence_pack.py",
        "--config",
        args.config,
        "--output-dir",
        str(output_dir),
    ]
    paths = write_evidence_pack_outputs(
        pack,
        output_dir,
        command=command,
        config_path=args.config,
    )

    for path in paths.values():
        print(f"Wrote {path}")
    print(f"Executive verdict: {pack['executive_verdict']}")
    print(f"Completed evidence count: {pack['completed_evidence_count']}")
    print(f"Missing evidence count: {len(pack['missing_evidence_table'])}")
    print(f"Real-actuation truth markers: {pack['scan_summary']['real_actuation_truth_count']}")


if __name__ == "__main__":
    main()
