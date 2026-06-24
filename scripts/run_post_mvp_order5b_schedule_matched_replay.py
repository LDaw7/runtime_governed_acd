"""Execute the reviewed, fixed Order 5b schedule-matched replay matrix."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rgacd.analysis.order5b_schedule_replay import run_order5b_schedule_matched_replay


if __name__ == "__main__":
    summary = run_order5b_schedule_matched_replay()
    print(
        "Order 5b complete: "
        f"{summary['episode_count']} episodes; "
        f"{summary['reconciliation']['mismatch_count']} reconciliation mismatches."
    )
