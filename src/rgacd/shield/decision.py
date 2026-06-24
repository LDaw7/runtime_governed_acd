"""Runtime shield decision objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from rgacd.envs.actions import ActionName


class DecisionType(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    DOWNGRADE = "downgrade"
    DELAY = "delay"
    ESCALATE = "escalate"
    SAFE_MODE = "safe_mode"
    REDIRECT = "redirect"


@dataclass(frozen=True, slots=True)
class ShieldDecision:
    """Complete audit record for one shield evaluation."""

    original_action: ActionName
    final_action: ActionName
    decision_type: DecisionType
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    human_approval_requested: bool = False
    witness_quorum_requested: bool = False
    shield_state_after: dict[str, Any] = field(default_factory=dict)
    human_details: dict[str, Any] = field(default_factory=dict)
    witness_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        reason_codes = list(self.reason_codes)
        decision_type = self.decision_type.value
        if (
            self.decision_type == DecisionType.DOWNGRADE
            and self.original_action == self.final_action
        ):
            decision_type = DecisionType.ALLOW.value
            data["raw_decision_type"] = DecisionType.DOWNGRADE.value
            data["audit_normalization"] = "zero_delta_downgrade_to_allow"
            if "audit:zero_delta_downgrade_normalized" not in reason_codes:
                reason_codes.append("audit:zero_delta_downgrade_normalized")
        data["original_action"] = self.original_action.value
        data["final_action"] = self.final_action.value
        data["decision_type"] = decision_type
        data["reason_codes"] = reason_codes
        return data
