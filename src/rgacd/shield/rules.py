"""Pure helper rules used by the runtime shield."""

from __future__ import annotations

from rgacd.envs.actions import ActionName, get_action_spec
from rgacd.envs.state import DefenceState


CONFLICTING_ACTION_PAIRS: tuple[tuple[ActionName, ActionName], ...] = (
    (ActionName.RATE_LIMIT_SOURCE, ActionName.BLOCK_SOURCE_TEMP),
    (ActionName.RESTART_SERVICE, ActionName.SAFE_MODE),
    (ActionName.NO_OP, ActionName.INCREASE_MONITORING),
)


def legality_reason(action: ActionName, state: DefenceState) -> str | None:
    """Return a reason code when an action is impossible in the current state."""

    if action == ActionName.RESTART_SERVICE and state.service_restarting:
        return "illegal:restart_already_in_progress"
    if action == ActionName.BLOCK_SOURCE_TEMP and state.source_blocked:
        return "illegal:source_already_blocked"
    if action == ActionName.RATE_LIMIT_SOURCE and state.current_rate_limit >= 0.95:
        return "illegal:rate_limit_already_maximal"
    if action == ActionName.SAFE_MODE and state.safe_mode_active:
        return "illegal:safe_mode_already_active"
    return None


def evidence_score(state: DefenceState) -> float:
    """Compute evidence from environment signals, not policy probability."""

    alert_component = state.observed_alert_level
    health_component = max(0.0, 1.0 - state.service_health)
    consistency_component = 0.0
    recent_alerting_actions = {
        ActionName.INCREASE_MONITORING.value,
        ActionName.RATE_LIMIT_SOURCE.value,
        ActionName.BLOCK_SOURCE_TEMP.value,
    }
    if state.recent_action_history:
        matches = sum(1 for item in state.recent_action_history[-4:] if item in recent_alerting_actions)
        consistency_component = min(0.25, 0.07 * matches)
    witness_component = 0.0
    if state.witness_votes:
        witness_component = 0.20 * (
            sum(1.0 for vote in state.witness_votes if vote) / len(state.witness_votes)
        )
    raw = 0.55 * alert_component + 0.35 * health_component + consistency_component + witness_component
    return max(0.0, min(1.0, raw))


def downgrade_for(action: ActionName) -> ActionName:
    """Return a safer action with a compatible intent."""

    if action == ActionName.BLOCK_SOURCE_TEMP:
        return ActionName.RATE_LIMIT_SOURCE
    if action == ActionName.RESTART_SERVICE:
        return ActionName.INCREASE_MONITORING
    if action == ActionName.SAFE_MODE:
        return ActionName.RATE_LIMIT_SOURCE
    return ActionName.NO_OP


def is_high_regret(action: ActionName) -> bool:
    return get_action_spec(action).high_regret


def anti_oscillation_triggered(history: tuple[str, ...], candidate: ActionName) -> bool:
    """Detect short repeated toggling between conflicting actions."""

    if len(history) < 3:
        return False
    last_three = tuple(ActionName.from_value(item) for item in history[-3:])
    pattern = last_three + (candidate,)
    for left, right in CONFLICTING_ACTION_PAIRS:
        if pattern == (left, right, left, right) or pattern == (right, left, right, left):
            return True
    return False
