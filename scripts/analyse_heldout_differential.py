#!/usr/bin/env python3
"""Order 3 differential falsification readout over the held-out cross-product.

Merges the v2 and original-guard generality summaries, classifies each (agent, tier,
profile) cell as held-out or reference via the Order 0 contract, and flags
v2-specific counterexamples: held-out cells where v2 fails the generality criteria
vs the candidate, or where v2's exposure reduction is materially worse than the
original guard's. Reports existence/coverage/explanation only — no failure probability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rgacd.analysis import heldout_crossproduct_contract as contract

WORSE_THAN_ORIGINAL_MARGIN = 0.5  # exposure-reduction steps; declared before search


def _load(result_dir: Path, sub: str) -> dict:
    return json.loads((result_dir / sub / "stage4_generality_summary.json").read_text(encoding="utf-8"))


def _agent_of(cell: dict) -> str:
    return str(cell.get("agent") or cell.get("base_agent") or "")


def _cells(summary: dict) -> dict[tuple[str, str], dict]:
    return {(c["environment"], _agent_of(c)): c for c in summary["cell_evaluations"]}


def _parse_env(env: str) -> tuple[str, str]:
    if env.startswith("adv_t1_"):
        return "degraded_tier1", env[len("adv_t1_"):]
    if env.startswith("adv_t3_"):
        return "degraded_tier3", env[len("adv_t3_"):]
    return "degraded_tier2", env[len("adv_"):]


def main() -> int:
    result_dir = Path(sys.argv[1])
    v2 = _load(result_dir, "analysis_v2")
    original = _load(result_dir, "analysis_original")
    v2_cells = _cells(v2)
    original_cells = _cells(original)

    held_out: list[dict] = []
    reference: list[dict] = []
    counterexamples: list[dict] = []

    for key, v2_cell in sorted(v2_cells.items()):
        env, agent = key
        tier, profile = _parse_env(env)
        cell_id = (agent, tier, profile)
        original_cell = original_cells.get(key)
        record = {
            "agent": agent,
            "tier": tier,
            "profile": profile,
            "v2_cell_pass": v2_cell.get("cell_pass"),
            "v2_retention_ok": v2_cell.get("retention_ok"),
            "v2_exposure_reduction": v2_cell.get("exposure_reduction"),
            "original_exposure_reduction": (original_cell or {}).get("exposure_reduction"),
        }
        if cell_id in contract.HELDOUT_CELLS:
            held_out.append(record)
            if v2_cell.get("cell_pass") is not True:
                counterexamples.append({**record, "predicate": "v2 fails generality vs candidate (retention/exposure)"})
            elif (
                original_cell is not None
                and isinstance(v2_cell.get("exposure_reduction"), (int, float))
                and isinstance(original_cell.get("exposure_reduction"), (int, float))
                and v2_cell["exposure_reduction"] + WORSE_THAN_ORIGINAL_MARGIN < original_cell["exposure_reduction"]
            ):
                counterexamples.append({**record, "predicate": "v2 exposure reduction materially worse than original guard"})
        else:
            reference.append(record)

    summary = {
        "held_out_cell_count": len(held_out),
        "reference_cell_count": len(reference),
        "v2_held_out_cell_pass": sum(1 for r in held_out if r["v2_cell_pass"] is True),
        "v2_verdict_all_cells": v2["verdict"],
        "original_verdict_all_cells": original["verdict"],
        "reconciliation_mismatch_v2": v2["reconciliation"]["mismatch_count"],
        "reconciliation_mismatch_original": original["reconciliation"]["mismatch_count"],
        "counterexample_count": len(counterexamples),
        "counterexamples": counterexamples,
        "held_out_cells": held_out,
        "worse_than_original_margin": WORSE_THAN_ORIGINAL_MARGIN,
        "non_claim": "existence/coverage/explanation within the declared synthetic space only; no failure probability or population inference",
    }
    (result_dir / "heldout_differential_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"held-out cells: {len(held_out)} | v2 cell_pass: {summary['v2_held_out_cell_pass']}/{len(held_out)} | reference: {len(reference)}")
    print(f"reconcile v2={summary['reconciliation_mismatch_v2']} original={summary['reconciliation_mismatch_original']}")
    print(f"counterexamples: {len(counterexamples)}")
    for ce in counterexamples:
        print(f"  {ce['agent']}/{ce['tier']}/{ce['profile']}: {ce['predicate']} (v2_redux={ce['v2_exposure_reduction']}, orig_redux={ce['original_exposure_reduction']}, retain_ok={ce['v2_retention_ok']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
