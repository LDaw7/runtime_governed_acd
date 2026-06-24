"""Create CSV metric summaries from JSONL logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from rgacd.analysis.metrics import compute_metrics, group_events_by_episode
from rgacd.analysis.parse_logs import iter_log_files, parse_jsonl


def summarize_logs(log_path: str | Path, output_csv: str | Path) -> list[dict[str, Any]]:
    all_events: list[dict[str, Any]] = []
    for path in iter_log_files(log_path):
        all_events.extend(parse_jsonl(path))
    rows = [
        summary.to_row()
        for summary in (
            compute_metrics(group)
            for group in group_events_by_episode(all_events).values()
            if group
        )
    ]
    if rows:
        output = Path(output_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = _ordered_fieldnames(rows)
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def _ordered_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "run_id",
        "episode_id",
        "experiment",
        "condition",
        "environment",
        "environment_tier",
        "agent",
        "base_agent",
        "shielded",
        "shield_enabled",
        "shield_status",
        "shield_variant",
        "seed",
        "episode",
    ]
    seen = set()
    fieldnames: list[str] = []
    for name in preferred:
        if any(name in row for row in rows):
            fieldnames.append(name)
            seen.add(name)
    for row in rows:
        for name in row:
            if name not in seen:
                fieldnames.append(name)
                seen.add(name)
    return fieldnames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_path", help="JSONL file or directory containing JSONL logs")
    parser.add_argument("--output-csv", default="results/metrics.csv")
    args = parser.parse_args()
    rows = summarize_logs(args.log_path, args.output_csv)
    print(f"Wrote {len(rows)} metric rows to {args.output_csv}")


if __name__ == "__main__":
    main()
