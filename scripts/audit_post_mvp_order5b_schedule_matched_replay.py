"""Write compact replay-schedule evidence from a completed Order 5b matrix."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rgacd.analysis.order5b_schedule_replay import write_completed_order5b_replay_audit


if __name__ == "__main__":
    summary = write_completed_order5b_replay_audit(
        result_dir=ROOT
        / "results"
        / "post_mvp_exposure_neutral_shield"
        / "order5b_schedule_matched_replay_matrix"
    )
    print(f"Order 5b replay schedule audit complete: {summary['replay_audit_count']} entries.")
