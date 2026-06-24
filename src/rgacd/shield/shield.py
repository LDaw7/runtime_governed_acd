"""Runtime safety shield for autonomous cyber-defence actions."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from rgacd.envs.actions import ActionName, get_action_spec
from rgacd.envs.state import DefenceState
from rgacd.shield.decision import DecisionType, ShieldDecision
from rgacd.shield.hitl import SyntheticHumanConfig, SyntheticHumanOperator
from rgacd.shield.rules import (
    anti_oscillation_triggered,
    downgrade_for,
    evidence_score,
    is_high_regret,
    legality_reason,
)
from rgacd.shield.witness import SimulatedWitnessQuorum, WitnessQuorumConfig


ACTION_CLASS_BUDGET_DEFAULTS = {
    "containment": 6,
    "recovery": 2,
    "fallback": 1,
    "observation": 999,
}

ACTION_CLASS_COOLDOWN_DEFAULTS = {
    "containment": 1,
    "recovery": 4,
    "fallback": 6,
    "observation": 0,
}

ACTION_CLASS_BY_ACTION = {
    ActionName.RATE_LIMIT_SOURCE: "containment",
    ActionName.BLOCK_SOURCE_TEMP: "containment",
    ActionName.RESTART_SERVICE: "recovery",
    ActionName.SAFE_MODE: "fallback",
    ActionName.INCREASE_MONITORING: "observation",
}


@dataclass(slots=True)
class ShieldConfig:
    enabled: bool = True
    enable_legality: bool = True
    enable_cooldown: bool = True
    enable_budget: bool = True
    enable_anti_oscillation: bool = True
    enable_risk_gate: bool = True
    enable_witness_quorum: bool = True
    enable_human_escalation: bool = True
    enable_safe_mode_fallback: bool = True
    enable_safe_mode_idempotence: bool = False
    enable_pending_safe_mode_awareness: bool = False
    enable_action_class_budgets: bool = False
    enable_coverage_continuity_guard: bool = False
    coverage_continuity_lapse_horizon: int = 1
    coverage_continuity_use_separate_refresh_budget: bool = False
    coverage_continuity_max_refreshes_per_episode: int = 0
    high_regret_cooldown_steps: int = 4
    high_regret_budget_per_episode: int = 3
    action_class_budget_per_episode: dict[str, int] = field(
        default_factory=lambda: dict(ACTION_CLASS_BUDGET_DEFAULTS)
    )
    action_class_cooldown_steps: dict[str, int] = field(
        default_factory=lambda: dict(ACTION_CLASS_COOLDOWN_DEFAULTS)
    )
    rolling_window_size: int = 10
    rolling_high_regret_limit: int = 2
    anti_oscillation_window: int = 4
    high_regret_evidence_threshold: float = 0.62
    safe_mode_evidence_threshold: float = 0.82
    safe_mode_health_threshold: float = 0.12
    max_interventions_before_safe_mode: int = 6
    witness: WitnessQuorumConfig | None = None
    human: SyntheticHumanConfig | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ShieldConfig":
        if not data:
            return cls()
        copied = dict(data)
        witness = WitnessQuorumConfig.from_dict(copied.pop("witness", None))
        human = SyntheticHumanConfig.from_dict(copied.pop("human", None))
        allowed = set(cls.__dataclass_fields__) - {"witness", "human"}
        unknown = set(copied) - allowed
        if unknown:
            raise ValueError(f"Unknown ShieldConfig keys: {sorted(unknown)}")
        cfg = cls(**copied, witness=witness, human=human)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        for name in (
            "high_regret_cooldown_steps",
            "high_regret_budget_per_episode",
            "rolling_window_size",
            "rolling_high_regret_limit",
            "anti_oscillation_window",
            "max_interventions_before_safe_mode",
            "coverage_continuity_lapse_horizon",
            "coverage_continuity_max_refreshes_per_episode",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.rolling_window_size > 1000:
            raise ValueError("rolling_window_size is bounded to 1000")
        if self.coverage_continuity_use_separate_refresh_budget:
            if not self.enable_coverage_continuity_guard:
                raise ValueError(
                    "coverage_continuity_use_separate_refresh_budget requires "
                    "enable_coverage_continuity_guard"
                )
            if self.coverage_continuity_max_refreshes_per_episode != 3:
                raise ValueError(
                    "coverage_continuity_use_separate_refresh_budget requires "
                    "coverage_continuity_max_refreshes_per_episode=3"
                )
        elif self.coverage_continuity_max_refreshes_per_episode != 0:
            raise ValueError(
                "coverage_continuity_max_refreshes_per_episode requires "
                "coverage_continuity_use_separate_refresh_budget"
            )
        for name in (
            "high_regret_evidence_threshold",
            "safe_mode_evidence_threshold",
            "safe_mode_health_threshold",
        ):
            value = getattr(self, name)
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.witness is not None:
            self.witness.validate()
        if self.human is not None:
            self.human.validate()
        self.action_class_budget_per_episode = _normalise_class_int_map(
            self.action_class_budget_per_episode,
            ACTION_CLASS_BUDGET_DEFAULTS,
            "action_class_budget_per_episode",
        )
        self.action_class_cooldown_steps = _normalise_class_int_map(
            self.action_class_cooldown_steps,
            ACTION_CLASS_COOLDOWN_DEFAULTS,
            "action_class_cooldown_steps",
        )


class RuntimeShield:
    """Safety-governance layer intercepting proposed defensive actions."""

    def __init__(self, config: ShieldConfig | None = None, seed: int = 0) -> None:
        self.config = config or ShieldConfig()
        self.config.validate()
        self._rng = random.Random(seed)
        self._witness = SimulatedWitnessQuorum(self.config.witness)
        self._human = SyntheticHumanOperator(self.config.human)
        self.reset()

    def reset(self) -> None:
        self._remaining_high_regret_budget = self.config.high_regret_budget_per_episode
        self._remaining_action_class_budgets = dict(
            self.config.action_class_budget_per_episode
        )
        self._remaining_coverage_continuity_refreshes = (
            self.config.coverage_continuity_max_refreshes_per_episode
            if self.config.coverage_continuity_use_separate_refresh_budget
            else 0
        )
        self._last_action_class_evaluation: dict[str, int] = {}
        self._recent_final_actions: list[ActionName] = []
        self._intervention_count = 0
        self._evaluations = 0

    def evaluate(
        self,
        proposed_action: ActionName | str,
        state: DefenceState,
        metadata: dict[str, Any] | None = None,
    ) -> ShieldDecision:
        """Evaluate one proposed action and return an auditable decision."""

        self._evaluations += 1
        metadata = metadata or {}
        original = ActionName.from_value(proposed_action)
        final = original
        decision_type = DecisionType.ALLOW
        reason_codes: list[str] = []
        witness_details: dict[str, Any] = {}
        human_details: dict[str, Any] = {}
        witness_requested = False
        human_requested = False

        if not self.config.enabled:
            decision = self._decision(
                original,
                final,
                DecisionType.ALLOW,
                ("shield_disabled",),
                False,
                False,
                human_details,
                witness_details,
            )
            self._record_final_action(final, intervened=False)
            return decision

        safe_mode_idempotence_enabled = (
            self.config.enable_safe_mode_idempotence
            or self.config.enable_pending_safe_mode_awareness
        )
        pending_safe_mode_count = int(metadata.get("pending_safe_mode_count", 0) or 0)
        if safe_mode_idempotence_enabled and final == ActionName.SAFE_MODE and state.safe_mode_active:
            reason_codes.append("safe_mode:already_active_idempotent")
            final = ActionName.NO_OP
            decision_type = DecisionType.DOWNGRADE
        elif (
            self.config.enable_pending_safe_mode_awareness
            and final == ActionName.SAFE_MODE
            and pending_safe_mode_count > 0
        ):
            reason_codes.append("safe_mode:already_queued_coalesced")
            final = ActionName.NO_OP
            decision_type = DecisionType.DOWNGRADE

        critical_safe_mode = (
            self.config.enable_safe_mode_fallback
            and final == ActionName.NO_OP
            and
            state.service_health <= self.config.safe_mode_health_threshold
            and not state.safe_mode_active
            and not state.service_restarting
        )
        if critical_safe_mode:
            final = ActionName.SAFE_MODE
            decision_type = DecisionType.SAFE_MODE
            reason_codes.append("fallback:critical_service_health")

        illegal = legality_reason(final, state) if self.config.enable_legality else None
        if illegal is not None:
            reason_codes.append(illegal)
            final = ActionName.NO_OP
            decision_type = DecisionType.BLOCK

        if self.config.enable_anti_oscillation and final != ActionName.NO_OP and anti_oscillation_triggered(
            tuple(action.value for action in self._recent_final_actions[-3:]), final
        ):
            reason_codes.append("anti_oscillation:conflicting_toggle_pattern")
            final = ActionName.NO_OP
            decision_type = DecisionType.DOWNGRADE

        if (
            self.config.enable_coverage_continuity_guard
            and state.attack_active
            and final
            in (
                ActionName.NO_OP,
                ActionName.INCREASE_MONITORING,
                ActionName.RESTART_SERVICE,
            )
        ):
            refreshed = self._evaluate_coverage_continuity(state, reason_codes)
            if refreshed is not None:
                final = refreshed
                decision_type = DecisionType.REDIRECT

        if is_high_regret(final) and "fallback:critical_service_health" not in reason_codes:
            final, decision_type = self._evaluate_high_regret(
                original=original,
                current=final,
                state=state,
                decision_type=decision_type,
                reason_codes=reason_codes,
                metadata=metadata,
            )

        if (
            self.config.enable_witness_quorum
            and is_high_regret(final)
            and get_action_spec(final).witness_quorum_required
        ):
            witness_result = self._witness.query(final, state, self._rng)
            witness_requested = witness_result.requested
            witness_details = witness_result.to_dict()
            if witness_result.requested and not witness_result.approved:
                reason_codes.append("witness:quorum_denied")
                final = downgrade_for(final)
                decision_type = DecisionType.DOWNGRADE
            elif witness_result.requested:
                reason_codes.append("witness:quorum_approved")

        if (
            self.config.enable_human_escalation
            and is_high_regret(final)
            and get_action_spec(final).human_approval_may_be_required
        ):
            human_result = self._human.evaluate(final, state, self._rng)
            human_requested = human_result.requested
            human_details = human_result.to_dict()
            if human_result.requested:
                decision_type = DecisionType.ESCALATE
                reason_codes.append(f"human:{human_result.reason}")
                if human_result.delay_steps > 0:
                    reason_codes.append("human:approval_delay_modelled")
                if not human_result.approved:
                    final = downgrade_for(final)
                    decision_type = DecisionType.DOWNGRADE
                    reason_codes.append("human:approval_denied")

        if self._repeated_intervention_fallback_would_trigger(state):
            reason_codes.append("fallback:repeated_interventions_low_health")
            if self.config.enable_action_class_budgets:
                final, decision_type = self._evaluate_action_class_constraints(
                    current=ActionName.SAFE_MODE,
                    decision_type=DecisionType.SAFE_MODE,
                    reason_codes=reason_codes,
                )
            else:
                final = ActionName.SAFE_MODE
                decision_type = DecisionType.SAFE_MODE

        intervened = final != original or decision_type != DecisionType.ALLOW
        if intervened and not reason_codes:
            reason_codes.append("shield:intervened")
        if is_high_regret(final):
            if self.config.enable_action_class_budgets:
                action_class = _action_class_for(final)
                self._remaining_action_class_budgets[action_class] = max(
                    0, self._remaining_action_class_budgets.get(action_class, 0) - 1
                )
                self._last_action_class_evaluation[action_class] = self._evaluations
            else:
                self._remaining_high_regret_budget = max(0, self._remaining_high_regret_budget - 1)
        self._record_final_action(final, intervened=intervened)
        return self._decision(
            original,
            final,
            decision_type,
            tuple(reason_codes) if reason_codes else ("allow",),
            human_requested,
            witness_requested,
            human_details,
            witness_details,
        )

    def _evaluate_high_regret(
        self,
        original: ActionName,
        current: ActionName,
        state: DefenceState,
        decision_type: DecisionType,
        reason_codes: list[str],
        metadata: dict[str, Any],
    ) -> tuple[ActionName, DecisionType]:
        if self.config.enable_action_class_budgets:
            constrained, decision_type = self._evaluate_action_class_constraints(
                current=current,
                decision_type=decision_type,
                reason_codes=reason_codes,
            )
            if constrained != current:
                return constrained, decision_type
            current = constrained
        elif (
            self.config.enable_cooldown
            and state.time_since_high_regret_action < self.config.high_regret_cooldown_steps
        ):
            reason_codes.append("cooldown:high_regret_window")
            return downgrade_for(current), DecisionType.DOWNGRADE
        else:
            if (
                self.config.enable_budget
                and (self._remaining_high_regret_budget <= 0 or state.action_budget_remaining <= 0)
            ):
                reason_codes.append("budget:high_regret_exhausted")
                return downgrade_for(current), DecisionType.DOWNGRADE

            recent = self._recent_final_actions[-self.config.rolling_window_size :]
            recent_high_regret = sum(1 for action in recent if is_high_regret(action))
            if (
                self.config.enable_budget
                and recent_high_regret >= self.config.rolling_high_regret_limit
            ):
                reason_codes.append("budget:rolling_high_regret_limit")
                return downgrade_for(current), DecisionType.DOWNGRADE

        evidence = evidence_score(state)
        threshold = (
            self.config.safe_mode_evidence_threshold
            if current == ActionName.SAFE_MODE
            else self.config.high_regret_evidence_threshold
        )
        if self.config.enable_risk_gate and evidence < threshold:
            reason_codes.append(f"risk_gate:evidence_{evidence:.3f}_below_{threshold:.3f}")
            return downgrade_for(current), DecisionType.DOWNGRADE
        if "policy_probability_uncalibrated" in metadata:
            reason_codes.append("risk_gate:ignored_uncalibrated_policy_probability")
        if original != current and decision_type == DecisionType.SAFE_MODE:
            return current, DecisionType.SAFE_MODE
        return current, decision_type

    def _evaluate_action_class_constraints(
        self,
        *,
        current: ActionName,
        decision_type: DecisionType,
        reason_codes: list[str],
    ) -> tuple[ActionName, DecisionType]:
        action_class = _action_class_for(current)
        if self.config.enable_cooldown:
            last_eval = self._last_action_class_evaluation.get(action_class)
            cooldown = self.config.action_class_cooldown_steps.get(action_class, 0)
            if last_eval is not None and self._evaluations - last_eval <= cooldown:
                reason_codes.append(f"cooldown:{action_class}_active")
                return downgrade_for(current), DecisionType.DOWNGRADE
        if self.config.enable_budget:
            remaining = self._remaining_action_class_budgets.get(action_class, 0)
            if remaining <= 0:
                reason_codes.append(f"budget:{action_class}_exhausted")
                return downgrade_for(current), DecisionType.DOWNGRADE
        return current, decision_type

    def _evaluate_coverage_continuity(
        self,
        state: DefenceState,
        reason_codes: list[str],
    ) -> ActionName | None:
        """Redirect a too-passive proposal to a rate-limit coverage refresh.

        Opt-in via ``enable_coverage_continuity_guard``. Fires only at
        attack-active steps where containment coverage is absent or about to
        lapse, the containment action-class budget still affords a refresh, and
        the refresh is legal. The redirect explicitly consumes containment
        budget so the guard is self-limiting and consistent with the Stage 4a
        feasibility framing. Returns the refresh action or ``None`` if no
        redirect applies.
        """

        horizon = self.config.coverage_continuity_lapse_horizon
        exposed = (
            not state.source_blocked
            and state.current_rate_limit <= 0.0
            and not state.safe_mode_active
        )
        lapse_imminent = (
            state.current_rate_limit > 0.0
            and state.rate_limit_steps_remaining <= horizon
        ) or (state.source_blocked and state.block_steps_remaining <= horizon)
        if not (exposed or lapse_imminent):
            return None
        if (
            self.config.coverage_continuity_use_separate_refresh_budget
            and self._repeated_intervention_fallback_would_trigger(state)
        ):
            return None
        if self.config.coverage_continuity_use_separate_refresh_budget:
            if self._remaining_coverage_continuity_refreshes <= 0:
                return None
        elif (
            self.config.enable_action_class_budgets
            and self._remaining_action_class_budgets.get("containment", 0) <= 0
        ):
            return None
        if legality_reason(ActionName.RATE_LIMIT_SOURCE, state) is not None:
            return None
        reason_codes.append("coverage_continuity:refresh_rate_limit")
        reason_codes.append(
            "coverage_continuity:exposed" if exposed else "coverage_continuity:lapse_imminent"
        )
        if self.config.coverage_continuity_use_separate_refresh_budget:
            self._remaining_coverage_continuity_refreshes -= 1
            reason_codes.append("coverage_continuity:separate_refresh_budget")
        elif self.config.enable_action_class_budgets:
            self._remaining_action_class_budgets["containment"] = max(
                0, self._remaining_action_class_budgets.get("containment", 0) - 1
            )
            self._last_action_class_evaluation["containment"] = self._evaluations
        return ActionName.RATE_LIMIT_SOURCE

    def _repeated_intervention_fallback_would_trigger(self, state: DefenceState) -> bool:
        return (
            self.config.enable_safe_mode_fallback
            and self._intervention_count >= self.config.max_interventions_before_safe_mode
            and state.service_health < 0.30
            and not state.safe_mode_active
        )

    def _record_final_action(self, action: ActionName, intervened: bool) -> None:
        self._recent_final_actions.append(action)
        if len(self._recent_final_actions) > max(32, self.config.rolling_window_size):
            self._recent_final_actions = self._recent_final_actions[-max(32, self.config.rolling_window_size) :]
        if intervened:
            self._intervention_count += 1

    def _decision(
        self,
        original: ActionName,
        final: ActionName,
        decision_type: DecisionType,
        reason_codes: tuple[str, ...],
        human_requested: bool,
        witness_requested: bool,
        human_details: dict[str, Any],
        witness_details: dict[str, Any],
    ) -> ShieldDecision:
        shield_state_after = {
            "remaining_high_regret_budget": self._remaining_high_regret_budget,
            "remaining_action_class_budgets": dict(
                self._remaining_action_class_budgets
            ),
            "last_action_class_evaluation": dict(
                self._last_action_class_evaluation
            ),
            "recent_final_actions": [action.value for action in self._recent_final_actions],
            "intervention_count": self._intervention_count,
            "evaluations": self._evaluations,
            "safe_mode_idempotence_enabled": self.config.enable_safe_mode_idempotence,
            "pending_safe_mode_awareness_enabled": self.config.enable_pending_safe_mode_awareness,
            "action_class_budgets_enabled": self.config.enable_action_class_budgets,
            "coverage_continuity_guard_enabled": self.config.enable_coverage_continuity_guard,
        }
        if self.config.coverage_continuity_use_separate_refresh_budget:
            shield_state_after.update(
                {
                    "coverage_continuity_separate_refresh_budget_enabled": True,
                    "coverage_continuity_refreshes_used": (
                        self.config.coverage_continuity_max_refreshes_per_episode
                        - self._remaining_coverage_continuity_refreshes
                    ),
                    "coverage_continuity_refreshes_remaining": (
                        self._remaining_coverage_continuity_refreshes
                    ),
                }
            )
        return ShieldDecision(
            original_action=original,
            final_action=final,
            decision_type=decision_type,
            reason_codes=reason_codes,
            human_approval_requested=human_requested,
            witness_quorum_requested=witness_requested,
            shield_state_after=shield_state_after,
            human_details=human_details,
            witness_details=witness_details,
        )


def _action_class_for(action: ActionName) -> str:
    return ACTION_CLASS_BY_ACTION.get(action, "observation")


def _normalise_class_int_map(
    raw: dict[str, int],
    defaults: dict[str, int],
    field_name: str,
) -> dict[str, int]:
    if raw is None:
        raw = {}
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown {field_name} classes: {sorted(unknown)}")
    merged = dict(defaults)
    for key, value in raw.items():
        if int(value) < 0:
            raise ValueError(f"{field_name}.{key} must be non-negative")
        merged[key] = int(value)
    return merged
