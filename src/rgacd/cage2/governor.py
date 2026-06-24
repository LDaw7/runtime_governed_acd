"""Pure direct-Blue Restore-to-Remove governor.

The resolver has no CybORG import and no access to environment state. Concrete action
classes are injected so ordinary unit tests can use small fake actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


REASON_CODE = "cage2:restore_to_remove_observed_process_evidence"
REQUIRED_PARAMETERS = ("agent", "session", "hostname")


@dataclass(frozen=True)
class ActionTypes:
    """The two reviewed concrete action classes supplied by the integration layer."""

    restore: type[Any]
    remove: type[Any]


@dataclass(frozen=True)
class GovernorDecision:
    """A pure action resolution with no simulator or audit-only state."""

    proposed_action: Any
    final_action: Any
    intervened: bool
    reason_code: str | None


def action_parameters(action: Any) -> dict[str, Any]:
    """Return the complete reviewed parameter set for an action instance."""

    get_params = getattr(action, "get_params", None)
    if callable(get_params):
        params = dict(get_params())
    else:
        params = {
            name: getattr(action, name)
            for name in REQUIRED_PARAMETERS
            if hasattr(action, name)
        }
    return params


def target_has_observed_pid(observation: Mapping[str, Any], hostname: str) -> bool:
    """Find defender-visible PID evidence for exactly the proposed hostname.

    Direct Blue observations may be cumulative. This function deliberately checks the
    reported `System info.Hostname`, not a container key, and makes no freshness or
    ownership inference.
    """

    for host_info in observation.values():
        if not isinstance(host_info, Mapping):
            continue
        system_info = host_info.get("System info")
        if not isinstance(system_info, Mapping) or system_info.get("Hostname") != hostname:
            continue
        processes = host_info.get("Processes", ())
        if isinstance(processes, list) and any(
            isinstance(process, Mapping) and "PID" in process for process in processes
        ):
            return True
    return False


def remove_is_currently_legal(
    action_space: Mapping[str, Any],
    params: Mapping[str, Any],
    remove_type: type[Any],
) -> bool:
    """Check the direct dynamic class and parameter allowances without mutation."""

    actions = action_space.get("action")
    if not isinstance(actions, Mapping) or actions.get(remove_type) is not True:
        return False
    for name in REQUIRED_PARAMETERS:
        permitted = action_space.get(name)
        if not isinstance(permitted, Mapping) or permitted.get(params[name]) is not True:
            return False
    return True


def resolve_restore_to_remove(
    *,
    observation: Mapping[str, Any],
    proposed_action: Any,
    action_space: Mapping[str, Any],
    action_types: ActionTypes,
) -> GovernorDecision:
    """Apply the reviewed rule or preserve the exact candidate action."""

    if type(proposed_action) is not action_types.restore:
        return GovernorDecision(proposed_action, proposed_action, False, None)
    params = action_parameters(proposed_action)
    if set(params) != set(REQUIRED_PARAMETERS):
        return GovernorDecision(proposed_action, proposed_action, False, None)
    if not target_has_observed_pid(observation, str(params["hostname"])):
        return GovernorDecision(proposed_action, proposed_action, False, None)
    if not remove_is_currently_legal(action_space, params, action_types.remove):
        return GovernorDecision(proposed_action, proposed_action, False, None)
    final_action = action_types.remove(**params)
    return GovernorDecision(proposed_action, final_action, True, REASON_CODE)
