"""Audit the local HIL real-actuation approval file state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil.approval import parse_hil_approval


def render_report(data: dict) -> str:
    lines = [
        "# HIL Approval Check Report",
        "",
        f"Approval file: `{data['approval_file_path']}`",
        f"Approval file exists: `{str(data['approval_file_exists']).lower()}`",
        f"Approval status: `{data['approval_status']}`",
        f"Approval valid: `{str(data['valid']).lower()}`",
        f"Template detected: `{str(data['template_detected']).lower()}`",
        f"Approval ID: `{data.get('approval_id')}`",
        f"Approval expiry: `{data.get('approval_expiry')}`",
        f"Real actuation allowed field: `{data.get('real_actuation_allowed')}`",
        "",
        "This is an audit-only parser. It does not approve or run real HIL actuation.",
        "",
        "## Errors",
        "",
    ]
    errors = data.get("errors", [])
    lines.extend([f"- {item}" for item in errors] or ["- None."])
    lines.extend(["", "## Warnings", ""])
    warnings = data.get("warnings", [])
    lines.extend([f"- {item}" for item in warnings] or ["- None."])
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- Missing approval is the expected current safe state.",
            "- The approval template is not approval.",
            "- A valid approval file would only be valid for separate review, not direct real actuation.",
            "- Real HIL remains blocked.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval-file", default="docs/HIL_REAL_ACTUATION_APPROVAL.md")
    parser.add_argument("--output-dir", default="results/hil_approval_check")
    args = parser.parse_args()

    result = parse_hil_approval(args.approval_file)
    data = result.to_dict()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "hil_approval_report.json"
    report_path = output_dir / "hil_approval_report.md"
    json_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    report_path.write_text(render_report(data), encoding="utf-8")

    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Approval status: {result.approval_status}")
    print(f"Approval valid: {result.valid}")
    print("Real actuation approved: false")

    if result.valid and result.approval_status != "valid_for_separate_review":
        raise SystemExit(1)
    if "TEMPLATE" in Path(args.approval_file).name.upper() and result.valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
