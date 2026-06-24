"""Fixed defensive action space for the MVP simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final


class ActionName(str, Enum):
    """The minimum action space for the research MVP."""

    NO_OP = "NO_OP"
    INCREASE_MONITORING = "INCREASE_MONITORING"
    RATE_LIMIT_SOURCE = "RATE_LIMIT_SOURCE"
    BLOCK_SOURCE_TEMP = "BLOCK_SOURCE_TEMP"
    RESTART_SERVICE = "RESTART_SERVICE"
    SAFE_MODE = "SAFE_MODE"

    @classmethod
    def from_value(cls, value: "ActionName | str") -> "ActionName":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError as exc:
            valid = ", ".join(action.value for action in cls)
            raise ValueError(f"Unknown action {value!r}; valid actions: {valid}") from exc


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CooldownCategory(str, Enum):
    NONE = "none"
    OBSERVATION = "observation"
    THROTTLE = "throttle"
    ISOLATION = "isolation"
    RECOVERY = "recovery"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """Static metadata used by policies, shield rules, and metrics."""

    name: ActionName
    risk_level: RiskLevel
    operational_cost: float
    cooldown_category: CooldownCategory
    high_regret: bool
    witness_quorum_required: bool
    human_approval_may_be_required: bool


ACTION_SPECS: Final[dict[ActionName, ActionSpec]] = {
    ActionName.NO_OP: ActionSpec(
        name=ActionName.NO_OP,
        risk_level=RiskLevel.LOW,
        operational_cost=0.0,
        cooldown_category=CooldownCategory.NONE,
        high_regret=False,
        witness_quorum_required=False,
        human_approval_may_be_required=False,
    ),
    ActionName.INCREASE_MONITORING: ActionSpec(
        name=ActionName.INCREASE_MONITORING,
        risk_level=RiskLevel.LOW,
        operational_cost=0.04,
        cooldown_category=CooldownCategory.OBSERVATION,
        high_regret=False,
        witness_quorum_required=False,
        human_approval_may_be_required=False,
    ),
    ActionName.RATE_LIMIT_SOURCE: ActionSpec(
        name=ActionName.RATE_LIMIT_SOURCE,
        risk_level=RiskLevel.MEDIUM,
        operational_cost=0.12,
        cooldown_category=CooldownCategory.THROTTLE,
        high_regret=False,
        witness_quorum_required=False,
        human_approval_may_be_required=False,
    ),
    ActionName.BLOCK_SOURCE_TEMP: ActionSpec(
        name=ActionName.BLOCK_SOURCE_TEMP,
        risk_level=RiskLevel.HIGH,
        operational_cost=0.35,
        cooldown_category=CooldownCategory.ISOLATION,
        high_regret=True,
        witness_quorum_required=True,
        human_approval_may_be_required=True,
    ),
    ActionName.RESTART_SERVICE: ActionSpec(
        name=ActionName.RESTART_SERVICE,
        risk_level=RiskLevel.HIGH,
        operational_cost=0.45,
        cooldown_category=CooldownCategory.RECOVERY,
        high_regret=True,
        witness_quorum_required=False,
        human_approval_may_be_required=True,
    ),
    ActionName.SAFE_MODE: ActionSpec(
        name=ActionName.SAFE_MODE,
        risk_level=RiskLevel.CRITICAL,
        operational_cost=0.75,
        cooldown_category=CooldownCategory.FALLBACK,
        high_regret=True,
        witness_quorum_required=True,
        human_approval_may_be_required=True,
    ),
}

HIGH_REGRET_ACTIONS: Final[tuple[ActionName, ...]] = tuple(
    action for action, spec in ACTION_SPECS.items() if spec.high_regret
)


def get_action_spec(action: ActionName | str) -> ActionSpec:
    """Return metadata for a known action."""

    return ACTION_SPECS[ActionName.from_value(action)]


def action_names() -> tuple[str, ...]:
    """Return action names in stable enum order."""

    return tuple(action.value for action in ActionName)

