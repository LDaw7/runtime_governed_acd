#!/usr/bin/env python3
"""Generate the held-out (tier x non-baseline-profile) env configs for Order 3.

Combines each attacker profile's attack-param deltas with tier1/tier3 degradation
blocks. tier2 x {profiles} already exist as the adversary-variation configs. No
simulator change; this only writes env YAMLs for the preregistered held-out grid.
"""

from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_ENV = {
    "episode_length": 60,
    "attack_start_step": 6,
    "attack_stage_span": 12,
    "base_attack_intensity": 0.32,
    "attack_intensity_step": 0.20,
    "attack_damage_per_step": 0.09,
    "health_recovery_per_step": 0.025,
    "benign_load_base": 0.55,
    "benign_load_amplitude": 0.15,
    "monitoring_alert_gain": 0.08,
    "restart_duration_steps": 3,
    "block_duration_steps": 4,
    "rate_limit_duration_steps": 4,
    "safe_mode_duration_steps": 5,
    "rate_limit_strength": 0.55,
    "safe_mode_attack_reduction": 0.90,
    "min_available_health": 0.08,
    "high_regret_budget": 4,
    "action_history_length": 8,
}

PROFILES = {
    "early_persistent": {"attack_start_step": 2, "attack_stage_span": 20},
    "high_intensity": {"base_attack_intensity": 0.55, "attack_intensity_step": 0.30},
    "fast_escalate": {"attack_stage_span": 6, "attack_intensity_step": 0.35},
}

TIER_DEGRADATION = {
    1: {
        "enabled": True,
        "observation_delay_steps": 1,
        "observation_jitter_steps": 0,
        "action_delay_steps": 0,
        "action_jitter_steps": 0,
        "false_alert_probability": 0.03,
        "missed_alert_probability": 0.03,
        "action_failure_probability": 0.00,
        "controller_latency_ms": 20,
        "witness_latency_ms": 5,
        "witness_disagreement_probability": 0.03,
        "synthetic_operator_approval_delay_steps": 1,
        "cancel_pending_high_regret_on_block": False,
    },
    3: {
        "enabled": True,
        "observation_delay_steps": 3,
        "observation_jitter_steps": 2,
        "action_delay_steps": 2,
        "action_jitter_steps": 1,
        "false_alert_probability": 0.15,
        "missed_alert_probability": 0.18,
        "action_failure_probability": 0.10,
        "restart_duration_steps": 5,
        "controller_latency_ms": 80,
        "witness_latency_ms": 45,
        "witness_disagreement_probability": 0.15,
        "synthetic_operator_approval_delay_steps": 3,
        "cancel_pending_high_regret_on_block": False,
    },
}


def main() -> int:
    configs_dir = Path("configs")
    written = []
    for tier, degradation in TIER_DEGRADATION.items():
        for profile, delta in PROFILES.items():
            env = dict(DEFAULT_ENV)
            env.update(delta)
            name = f"adv_t{tier}_{profile}"
            doc = {"name": name, "environment": env, "degradation": dict(degradation)}
            path = configs_dir / f"env_{name}.yaml"
            header = f"# Held-out cell: degraded_tier{tier} degradation x {profile} attacker profile (Order 3).\n"
            path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            written.append(path.name)
    print("wrote:", ", ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
