"""Exact snapshot/restore + replay engine (Order 2 of the differential-falsification programme).

Counterfactual comparison and differential falsification need a stronger gate than a
seeded simulator: the ability to restore an exact mid-episode state and replay the
same (or an alternative) action under the same disturbance stream.

Every piece of mutable state in the stack is pure-Python and deterministic — the
`DefenceState`, the base-env and wrapper `random.Random` streams, the degradation
wrapper's pending/delayed-action queue and timers, and (when present) the shield's
budget and refresh-credit counters. So `copy.deepcopy` is a *complete and exact*
snapshot of the inventory declared in
`heldout_crossproduct_contract.SNAPSHOT_STATE_INVENTORY`, with no fragile manual
field enumeration. Each `restore()` returns an independent clone, so one snapshot can
branch into proposal / v1 / v2 replays without cross-contamination.

Acceptance gate (see `tests/test_replay_engine.py`): restore a snapshot, replay the
SAME action sequence, and reproduce the original normalised trace suffix exactly.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

from rgacd.envs.degraded_wrapper import DegradedSimulationWrapper

# Timer/coverage fields the snapshot inventory requires on DefenceState.
_STATE_TIMER_FIELDS: tuple[str, ...] = (
    "block_steps_remaining",
    "rate_limit_steps_remaining",
    "safe_mode_steps_remaining",
    "restart_steps_remaining",
    "current_rate_limit",
)


@dataclass(slots=True)
class StackSnapshot:
    """An exact, independent deep-copy of the env stack (and optional shield)."""

    env: Any
    shield: Any = None
    label: str = ""
    step_index: int | None = None


def _base_env(env: Any) -> Any:
    return env.env if isinstance(env, DegradedSimulationWrapper) else env


def verify_snapshot_inventory(env: Any, shield: Any = None) -> list[str]:
    """Return the missing snapshot-inventory items (empty == complete)."""
    problems: list[str] = []
    base = _base_env(env)
    state = getattr(env, "state", None)
    if state is None:
        problems.append("missing DefenceState (env.state)")
    else:
        for field_name in _STATE_TIMER_FIELDS:
            if not hasattr(state, field_name):
                problems.append(f"DefenceState missing timer/coverage field {field_name!r}")
    if getattr(base, "_rng", None) is None:
        problems.append("missing base-env RNG (_rng)")
    if isinstance(env, DegradedSimulationWrapper):
        if getattr(env, "_rng", None) is None:
            problems.append("missing degradation-wrapper RNG (_rng)")
        if not hasattr(env, "_pending_actions"):
            problems.append("missing degradation pending/delayed-action queue")
    if shield is not None and not hasattr(shield, "_remaining_action_class_budgets"):
        problems.append("shield missing _remaining_action_class_budgets")
    return problems


def capture_snapshot(env: Any, shield: Any = None, *, label: str = "", step_index: int | None = None) -> StackSnapshot:
    """Deep-copy the env stack (+ optional shield) after verifying the inventory."""
    problems = verify_snapshot_inventory(env, shield)
    if problems:
        raise ValueError("incomplete snapshot inventory: " + "; ".join(problems))
    return StackSnapshot(
        env=copy.deepcopy(env),
        shield=copy.deepcopy(shield) if shield is not None else None,
        label=label,
        step_index=step_index,
    )


def restore(snapshot: StackSnapshot) -> tuple[Any, Any]:
    """Return an independent (env, shield) clone. The snapshot stays reusable."""
    env = copy.deepcopy(snapshot.env)
    shield = copy.deepcopy(snapshot.shield) if snapshot.shield is not None else None
    return env, shield


def normalise_state(state: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(state) and not isinstance(state, type):
        data = dataclasses.asdict(state)
    else:
        data = dict(getattr(state, "__dict__", {}))
    return {key: (round(value, 9) if isinstance(value, float) else value) for key, value in sorted(data.items())}


def normalise_step(observed_state: Any, reward: float, terminated: bool) -> dict[str, Any]:
    return {
        "observed_state": normalise_state(observed_state),
        "reward": round(float(reward), 9),
        "terminated": bool(terminated),
    }


def replay_actions(
    snapshot: StackSnapshot,
    actions: list[Any],
    contexts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Restore the snapshot and replay an action sequence on the env stack.

    Returns the normalised per-step trace (observed state, reward, terminated). Stops
    early if the episode terminates. The snapshot is unchanged (restore clones it).
    """
    env, _shield = restore(snapshot)
    records: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        context = contexts[index] if contexts is not None else {}
        observed, reward, terminated, _truncated, _info = env.step(action, context)
        records.append(normalise_step(observed, reward, terminated))
        if terminated:
            break
    return records
