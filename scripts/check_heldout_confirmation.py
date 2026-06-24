#!/usr/bin/env python3
"""Order 4 confirmation check: do the predeclared predicates hold on seeds 131-160?"""

from __future__ import annotations

import json
from pathlib import Path

H = Path("results/post_mvp_exposure_neutral_shield/stage4_heldout_confirm_heuristic")
R = Path("results/post_mvp_exposure_neutral_shield/stage4_heldout_confirm_risky")
MARGIN = 0.5
MATERIAL = 1.0


def cells(d: Path, sub: str):
    s = json.loads((d / sub / "stage4_generality_summary.json").read_text(encoding="utf-8"))
    return s, {c["environment"]: c for c in s["cell_evaluations"]}


def main() -> int:
    results: dict[tuple[str, str], dict] = {}
    for label, d in [("HEURISTIC", H), ("RISKY", R)]:
        sv, v = cells(d, "analysis_v2")
        so, o = cells(d, "analysis_original")
        rc = sv["reconciliation"]["mismatch_count"]
        rco = so["reconciliation"]["mismatch_count"]
        print(f"== {label} == reconcile v2={rc} orig={rco}")
        for env in sorted(v):
            vr = v[env]["exposure_reduction"]
            orr = o[env]["exposure_reduction"]
            gap = round(orr - vr, 4)
            ret = v[env]["retention_ok"]
            cp = v[env]["cell_pass"]
            print(f"  {env}: v2_redux={vr} orig_redux={orr} gap(orig-v2)={gap} v2_retain={ret} v2_cell_pass={cp}")
            results[(label, env)] = {"v2": vr, "orig": orr, "gap": gap, "retain": ret, "cell_pass": cp, "reconcile": rc}

    print("\n-- PREDICATES --")
    confirmed = {}
    for env in ("adv_early_persistent", "adv_fast_escalate"):
        r = results.get(("HEURISTIC", env))
        if r:
            ok = bool(r["gap"] >= MARGIN and r["retain"] and r["reconcile"] == 0)
            confirmed[env] = ok
            print(f"P1 {env}: gap={r['gap']} >= {MARGIN} AND retain={r['retain']} AND reconcile0 -> {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    r = results.get(("RISKY", "adv_t3_high_intensity"))
    if r:
        ok = bool(r["v2"] < MATERIAL and r["reconcile"] == 0)
        confirmed["adv_t3_high_intensity"] = ok
        print(f"P2 adv_t3_high_intensity: v2_redux={r['v2']} < {MATERIAL} AND reconcile0 -> {'CONFIRMED' if ok else 'NOT CONFIRMED'}")

    summary = {
        "confirmed": confirmed,
        "all_confirmed": all(confirmed.values()),
        "cells": {f"{k[0]}/{k[1]}": val for k, val in results.items()},
        "margin": MARGIN,
        "material_threshold": MATERIAL,
    }
    Path(H.parent / "stage4_heldout_confirmation_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nall_confirmed={summary['all_confirmed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
