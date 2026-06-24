"""Clean deterministic cyber-defence simulator.

The environment models a single victim service, benign load, a synthetic
attacker process, and the six allowed defensive actions. It intentionally does
not generate or transmit network traffic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

from rgacd.envs.actions import ActionName, get_action_spec
from rgacd.envs.inference_attacker import (
    PublicAttackObservation,
    TransparentInferenceAttacker,
)
from rgacd.envs.rewards import RewardBreakdown, RewardConfig, compute_reward
from rgacd.envs.state import DefenceState, append_action_history


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


@dataclass(slots=True)
class BaseEnvConfig:
    episode_length: int = 60
    attack_start_step: int = 6
    attack_end_step: int | None = None
    attack_stage_span: int = 12
    base_attack_intensity: float = 0.32
    attack_intensity_step: float = 0.20
    attack_damage_per_step: float = 0.09
    health_recovery_per_step: float = 0.025
    benign_load_base: float = 0.55
    benign_load_amplitude: float = 0.15
    monitoring_alert_gain: float = 0.08
    restart_duration_steps: int = 3
    block_duration_steps: int = 4
    rate_limit_duration_steps: int = 4
    safe_mode_duration_steps: int = 5
    rate_limit_strength: float = 0.55
    safe_mode_attack_reduction: float = 0.90
    min_available_health: float = 0.08
    high_regret_budget: int = 4
    action_history_length: int = 8
    # Opt-in closed-loop ("adaptive") attacker. Default off => the open-loop
    # attacker is byte-identical to all prior results. When enabled, the attacker
    # observes the entering containment posture and scales its intensity:
    # higher in a coverage lapse (uncontained), lower when contained.
    attack_adaptive: bool = False
    attack_adaptive_lapse_intensity_scale: float = 1.6
    attack_adaptive_contained_intensity_scale: float = 0.4
    attack_adaptive_containment_threshold: float = 0.5
    # Budget-baiting variant of the adaptive attacker: feint at low intensity before
    # attack_adaptive_bait_until_step to provoke the guard into spending its coverage
    # refreshes, then lapse-strike afterwards. Requires attack_adaptive.
    attack_adaptive_budget_baiting: bool = False
    attack_adaptive_bait_until_step: int = 20
    attack_adaptive_bait_intensity_scale: float = 0.5
    # Opt-in transparent attacker that infers a coverage/refresh-credit belief
    # from public action effects and timing only. The blind schedule uses the
    # same intensity range as an observation-free control.
    attack_transparent_inference_enabled: bool = False
    attack_transparent_inference_mode: str = "public_belief"
    attack_transparent_inference_initial_refresh_credits: int = 3
    attack_transparent_inference_low_credit_threshold: int = 1
    attack_transparent_inference_probe_scale: float = 1.25
    attack_transparent_inference_exploit_scale: float = 1.8
    attack_transparent_inference_blind_cycle_steps: int = 8
    attack_transparent_inference_blind_probe_steps: int = 2
    attack_transparent_inference_blind_exploit_steps: int = 2
    # Order 5b only: a source-seed public schedule, replayed under an inverse
    # seed permutation with no current public observation available to the attacker.
    attack_transparent_inference_replay_schedule: dict[int, float] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BaseEnvConfig":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown BaseEnvConfig keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.episode_length <= 0 or self.episode_length > 10_000:
            raise ValueError("episode_length must be in [1, 10000]")
        if self.attack_start_step < 0:
            raise ValueError("attack_start_step must be non-negative")
        if self.attack_end_step is not None and self.attack_end_step <= self.attack_start_step:
            raise ValueError("attack_end_step must be greater than attack_start_step")
        for name in (
            "attack_stage_span",
            "restart_duration_steps",
            "block_duration_steps",
            "rate_limit_duration_steps",
            "safe_mode_duration_steps",
            "high_regret_budget",
            "action_history_length",
            "attack_adaptive_bait_until_step",
            "attack_transparent_inference_initial_refresh_credits",
            "attack_transparent_inference_low_credit_threshold",
            "attack_transparent_inference_blind_cycle_steps",
            "attack_transparent_inference_blind_probe_steps",
            "attack_transparent_inference_blind_exploit_steps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.action_history_length > 32:
            raise ValueError("action_history_length must be at most 32")
        for name in (
            "base_attack_intensity",
            "attack_intensity_step",
            "attack_damage_per_step",
            "health_recovery_per_step",
            "benign_load_base",
            "benign_load_amplitude",
            "monitoring_alert_gain",
            "rate_limit_strength",
            "safe_mode_attack_reduction",
            "min_available_health",
            "attack_adaptive_containment_threshold",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        for name in (
            "attack_adaptive_lapse_intensity_scale",
            "attack_adaptive_contained_intensity_scale",
            "attack_adaptive_bait_intensity_scale",
            "attack_transparent_inference_probe_scale",
            "attack_transparent_inference_exploit_scale",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0 or value > 10.0:
                raise ValueError(f"{name} must be finite and in [0, 10]")
        if self.attack_adaptive and self.attack_transparent_inference_enabled:
            raise ValueError(
                "attack_adaptive and attack_transparent_inference_enabled are mutually exclusive"
            )
        if self.attack_transparent_inference_mode not in {
            "public_belief",
            "blind_schedule",
            "seed_permuted_replay",
        }:
            raise ValueError(
                "attack_transparent_inference_mode must be public_belief, blind_schedule, "
                "or seed_permuted_replay"
            )
        replay_schedule = self.attack_transparent_inference_replay_schedule
        if self.attack_transparent_inference_mode == "seed_permuted_replay":
            if not replay_schedule:
                raise ValueError("seed_permuted_replay requires a non-empty replay schedule")
        elif replay_schedule is not None:
            raise ValueError("replay schedule is only valid for seed_permuted_replay")
        if (
            self.attack_transparent_inference_low_credit_threshold
            > self.attack_transparent_inference_initial_refresh_credits
        ):
            raise ValueError(
                "attack_transparent_inference_low_credit_threshold cannot exceed initial credits"
            )
        if (
            self.attack_transparent_inference_blind_probe_steps
            + self.attack_transparent_inference_blind_exploit_steps
            > self.attack_transparent_inference_blind_cycle_steps
        ):
            raise ValueError("blind probe plus exploit steps cannot exceed blind cycle steps")


class CyberDefenceEnv:
    """Gymnasium-style synthetic autonomous cyber-defence environment."""

    metadata = {"render_modes": []}

    def __init__(
        self, config: BaseEnvConfig | None = None, reward_config: RewardConfig | None = None
    ) -> None:
        self.config = config or BaseEnvConfig()
        self.config.validate()
        self.reward_config = reward_config or RewardConfig()
        self.reward_config.validate()
        self._rng = random.Random(0)
        self._state = DefenceState(action_budget_remaining=self.config.high_regret_budget)
        self._terminated = False
        self._transparent_inference_attacker = self._build_transparent_inference_attacker()
        self._last_transparent_inference: dict[str, Any] | None = None

    @property
    def action_space(self) -> tuple[str, ...]:
        return tuple(action.value for action in ActionName)

    @property
    def observation_space_shape(self) -> tuple[int, ...]:
        return (len(self._state.to_vector()),)

    @property
    def state(self) -> DefenceState:
        return self._state

    def set_operator_burden(self, value: float) -> None:
        """Update synthetic operator burden injected by the HiTL model."""

        if value < 0.0:
            raise ValueError("operator burden must be non-negative")
        self._state = self._state.with_updates(operator_burden=round(value, 6))

    def set_witness_votes(self, votes: tuple[bool, ...]) -> None:
        """Update latest witness votes for observability and metrics."""

        self._state = self._state.with_updates(witness_votes=tuple(bool(vote) for vote in votes))

    def reset(self, seed: int | None = None) -> tuple[DefenceState, dict[str, Any]]:
        if seed is not None:
            self._rng.seed(seed)
        self._terminated = False
        self._last_transparent_inference = None
        if self._transparent_inference_attacker is not None:
            self._transparent_inference_attacker.reset()
        self._state = DefenceState(
            benign_load=self.config.benign_load_base,
            action_budget_remaining=self.config.high_regret_budget,
        )
        return self._state, {"seed": seed, "action_space": self.action_space}

    def step(
        self, action: ActionName | str, action_context: dict[str, Any] | None = None
    ) -> tuple[DefenceState, float, bool, bool, dict[str, Any]]:
        if self._terminated:
            raise RuntimeError("Episode already terminated; call reset() before step().")
        action_name = ActionName.from_value(action)
        action_context = dict(action_context or {})
        previous = self._state
        after_action, action_notes = self._apply_action(previous, action_name)
        next_state, dynamics_notes = self._advance_dynamics(after_action, action_name)
        reward = compute_reward(
            previous,
            next_state,
            action_name,
            action_success=True,
            config=self.reward_config,
            action_context=action_context,
        )
        terminated = next_state.timestep >= self.config.episode_length
        self._terminated = terminated
        self._state = next_state
        info: dict[str, Any] = {
            "action_executed": action_name.value,
            "effective_action": action_name.value,
            "effective_action_context": action_context,
            "queued_action": None,
            "canceled_pending_actions": [],
            "applied_from_queue": False,
            "action_success": True,
            "action_notes": action_notes,
            "dynamics_notes": dynamics_notes,
            "reward_breakdown": reward.components,
            "reward_config": self.reward_config.name,
        }
        return next_state, reward.total, terminated, False, info

    def _apply_action(
        self, state: DefenceState, action: ActionName
    ) -> tuple[DefenceState, dict[str, Any]]:
        notes: dict[str, Any] = {
            "entered_restart": False,
            "entered_safe_mode": False,
            "false_isolation": False,
        }
        monitoring_level = state.monitoring_level
        current_rate_limit = state.current_rate_limit
        source_blocked = state.source_blocked
        service_restarting = state.service_restarting
        safe_mode_active = state.safe_mode_active
        restart_steps = state.restart_steps_remaining
        block_steps = state.block_steps_remaining
        rate_limit_steps = state.rate_limit_steps_remaining
        safe_mode_steps = state.safe_mode_steps_remaining
        budget = state.action_budget_remaining

        if action == ActionName.INCREASE_MONITORING:
            monitoring_level = min(3, monitoring_level + 1)
        elif action == ActionName.RATE_LIMIT_SOURCE:
            current_rate_limit = max(current_rate_limit, self.config.rate_limit_strength)
            rate_limit_steps = max(rate_limit_steps, self.config.rate_limit_duration_steps)
        elif action == ActionName.BLOCK_SOURCE_TEMP:
            source_blocked = True
            block_steps = max(block_steps, self.config.block_duration_steps)
            notes["false_isolation"] = not state.attack_active
        elif action == ActionName.RESTART_SERVICE:
            service_restarting = True
            restart_steps = max(restart_steps, self.config.restart_duration_steps)
            notes["entered_restart"] = True
        elif action == ActionName.SAFE_MODE:
            safe_mode_active = True
            safe_mode_steps = max(safe_mode_steps, self.config.safe_mode_duration_steps)
            notes["entered_safe_mode"] = True

        if get_action_spec(action).high_regret and budget > 0:
            budget -= 1

        return (
            state.with_updates(
                monitoring_level=monitoring_level,
                current_rate_limit=current_rate_limit,
                source_blocked=source_blocked,
                service_restarting=service_restarting,
                safe_mode_active=safe_mode_active,
                restart_steps_remaining=restart_steps,
                block_steps_remaining=block_steps,
                rate_limit_steps_remaining=rate_limit_steps,
                safe_mode_steps_remaining=safe_mode_steps,
                action_budget_remaining=budget,
            ),
            notes,
        )

    def _advance_dynamics(
        self, state: DefenceState, action: ActionName
    ) -> tuple[DefenceState, dict[str, Any]]:
        next_timestep = state.timestep + 1
        attack_active, attack_stage, attacker_intensity = self._attack_process(
            next_timestep, state, public_action=action
        )
        benign_load = self._benign_load(next_timestep)

        restart_steps = state.restart_steps_remaining
        block_steps = state.block_steps_remaining
        rate_limit_steps = state.rate_limit_steps_remaining
        safe_mode_steps = state.safe_mode_steps_remaining
        service_restarting = state.service_restarting
        source_blocked = state.source_blocked
        safe_mode_active = state.safe_mode_active
        current_rate_limit = state.current_rate_limit
        service_health = state.service_health

        if service_restarting:
            restart_steps = max(0, restart_steps - 1)
            service_available = False
            if restart_steps == 0:
                service_restarting = False
                service_health = max(service_health, 0.86)
        else:
            attack_reduction = 0.0
            if source_blocked:
                attack_reduction = 1.0
            elif current_rate_limit > 0.0:
                attack_reduction = max(attack_reduction, current_rate_limit)
            if safe_mode_active:
                attack_reduction = max(attack_reduction, self.config.safe_mode_attack_reduction)

            damage = (
                attacker_intensity
                * self.config.attack_damage_per_step
                * (1.0 - attack_reduction)
                if attack_active
                else 0.0
            )
            recovery = self.config.health_recovery_per_step
            if attack_active and attack_reduction < 0.5:
                recovery = 0.0
            safe_mode_overhead = 0.015 if safe_mode_active else 0.0
            monitoring_overhead = 0.004 * state.monitoring_level
            load_overhead = 0.025 * current_rate_limit * benign_load
            service_health = _clamp(
                service_health + recovery - damage - safe_mode_overhead - monitoring_overhead - load_overhead
            )
            service_available = service_health > self.config.min_available_health

        block_steps = max(0, block_steps - 1)
        rate_limit_steps = max(0, rate_limit_steps - 1)
        safe_mode_steps = max(0, safe_mode_steps - 1)
        if block_steps == 0:
            source_blocked = False
        if rate_limit_steps == 0:
            current_rate_limit = 0.0
        if safe_mode_steps == 0:
            safe_mode_active = False

        true_alert_level = self._true_alert_level(
            attack_active=attack_active,
            attacker_intensity=attacker_intensity,
            service_health=service_health,
        )
        observed_alert_level = _clamp(
            true_alert_level + self.config.monitoring_alert_gain * state.monitoring_level
        )
        high_regret = get_action_spec(action).high_regret
        next_state = state.with_updates(
            timestep=next_timestep,
            service_health=round(service_health, 6),
            service_available=service_available,
            attack_active=attack_active,
            attack_stage=attack_stage,
            attacker_intensity=round(attacker_intensity, 6),
            benign_load=round(benign_load, 6),
            observed_alert_level=round(observed_alert_level, 6),
            true_alert_level=round(true_alert_level, 6),
            false_alert_flag=False,
            missed_alert_flag=False,
            current_rate_limit=round(current_rate_limit, 6),
            source_blocked=source_blocked,
            service_restarting=service_restarting,
            safe_mode_active=safe_mode_active,
            recent_action_history=append_action_history(
                state, action, max_length=self.config.action_history_length
            ),
            time_since_high_regret_action=0
            if high_regret
            else min(state.time_since_high_regret_action + 1, 999),
            restart_steps_remaining=restart_steps,
            block_steps_remaining=block_steps,
            rate_limit_steps_remaining=rate_limit_steps,
            safe_mode_steps_remaining=safe_mode_steps,
            last_action_success=True,
        )
        dynamics_notes: dict[str, Any] = {
            "attack_reduced": state.source_blocked or state.current_rate_limit > 0.0
        }
        if self._last_transparent_inference is not None:
            dynamics_notes["transparent_inference_attacker"] = dict(
                self._last_transparent_inference
            )
        return next_state, dynamics_notes

    def _attack_process(
        self,
        timestep: int,
        state: DefenceState | None = None,
        *,
        public_action: ActionName | None = None,
    ) -> tuple[bool, int, float]:
        attack_end = self.config.attack_end_step
        attack_active = timestep >= self.config.attack_start_step and (
            attack_end is None or timestep <= attack_end
        )
        if not attack_active:
            return False, 0, 0.0
        elapsed = max(0, timestep - self.config.attack_start_step)
        stage = min(3, 1 + elapsed // self.config.attack_stage_span)
        intensity = _clamp(
            self.config.base_attack_intensity + (stage - 1) * self.config.attack_intensity_step
        )
        if self._transparent_inference_attacker is not None and state is not None:
            if self._transparent_inference_attacker.mode in {
                "blind_schedule",
                "seed_permuted_replay",
            }:
                # The fixed schedule control receives no current public effects.
                # Keep the record schema stable while passing a neutral projection.
                public_observation = PublicAttackObservation(
                    timestep=timestep,
                    last_public_action=None,
                    observed_alert_level=0.0,
                    service_available=True,
                )
            else:
                public_observation = PublicAttackObservation(
                    timestep=timestep,
                    last_public_action=public_action.value if public_action is not None else None,
                    observed_alert_level=state.observed_alert_level,
                    service_available=state.service_available,
                )
            inference = self._transparent_inference_attacker.decide(public_observation)
            self._last_transparent_inference = inference.to_dict()
            intensity = _clamp(intensity * inference.intensity_scale)
        elif self.config.attack_adaptive and state is not None:
            # Closed-loop: react to the entering containment posture. Press the
            # advantage in a coverage lapse; ease off when contained.
            contained = (
                state.source_blocked
                or state.current_rate_limit >= self.config.attack_adaptive_containment_threshold
                or state.safe_mode_active
            )
            if (
                self.config.attack_adaptive_budget_baiting
                and timestep < self.config.attack_adaptive_bait_until_step
            ):
                # Feint phase: cheap activity to bait the guard into spending its
                # coverage-refresh budget before the real strike.
                scale = self.config.attack_adaptive_bait_intensity_scale
            elif contained:
                scale = self.config.attack_adaptive_contained_intensity_scale
            else:
                scale = self.config.attack_adaptive_lapse_intensity_scale
            intensity = _clamp(intensity * scale)
        return True, stage, intensity

    def _build_transparent_inference_attacker(self) -> TransparentInferenceAttacker | None:
        if not self.config.attack_transparent_inference_enabled:
            return None
        return TransparentInferenceAttacker(
            mode=self.config.attack_transparent_inference_mode,  # type: ignore[arg-type]
            initial_refresh_credits=self.config.attack_transparent_inference_initial_refresh_credits,
            low_credit_threshold=self.config.attack_transparent_inference_low_credit_threshold,
            rate_limit_duration_steps=self.config.rate_limit_duration_steps,
            block_duration_steps=self.config.block_duration_steps,
            safe_mode_duration_steps=self.config.safe_mode_duration_steps,
            probe_scale=self.config.attack_transparent_inference_probe_scale,
            exploit_scale=self.config.attack_transparent_inference_exploit_scale,
            blind_cycle_steps=self.config.attack_transparent_inference_blind_cycle_steps,
            blind_probe_steps=self.config.attack_transparent_inference_blind_probe_steps,
            blind_exploit_steps=self.config.attack_transparent_inference_blind_exploit_steps,
            replay_schedule=self.config.attack_transparent_inference_replay_schedule,
        )

    def assert_transparent_inference_complete(self) -> None:
        """Validate an exact Order 5b replay after a completed episode."""

        if self._transparent_inference_attacker is not None:
            self._transparent_inference_attacker.assert_replay_complete()

    def _benign_load(self, timestep: int) -> float:
        deterministic_wave = math.sin(timestep / 5.0)
        seeded_noise = self._rng.uniform(-0.03, 0.03)
        return _clamp(
            self.config.benign_load_base
            + self.config.benign_load_amplitude * deterministic_wave
            + seeded_noise
        )

    @staticmethod
    def _true_alert_level(
        attack_active: bool, attacker_intensity: float, service_health: float
    ) -> float:
        if not attack_active:
            return _clamp((1.0 - service_health) * 0.15)
        health_signal = (1.0 - service_health) * 0.45
        return _clamp(0.20 + attacker_intensity * 0.65 + health_signal)
