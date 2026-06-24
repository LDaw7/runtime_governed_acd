"""Transparent public-observation inference attacker.

This attacker is intentionally not an RL policy and never receives shield internals.
It maintains a small, auditable belief from public action effects and timing, then
chooses a deterministic probe/exploit intensity scale. A blind fixed-schedule mode
uses the same scale range as the control condition for Order 5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal, Mapping

from rgacd.envs.actions import ActionName


InferenceMode = Literal["public_belief", "blind_schedule", "seed_permuted_replay"]


@dataclass(frozen=True, slots=True)
class PublicAttackObservation:
    """The complete attacker-visible input contract for one decision."""

    timestep: int
    last_public_action: str | None
    observed_alert_level: float
    service_available: bool


@dataclass(frozen=True, slots=True)
class InferenceDecision:
    """Auditable attacker decision derived only from public observation."""

    mode: str
    decision: str
    intensity_scale: float
    estimated_coverage_steps_remaining: int | None
    estimated_refresh_credits_remaining: int | None
    observed_rate_limit_actions: int
    belief_confidence: float
    public_observation: PublicAttackObservation
    rationale: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["public_observation"] = asdict(self.public_observation)
        return data


class TransparentInferenceAttacker:
    """Deterministic belief/probe attacker for the Order 5 evaluation.

    The public-belief mode updates a coverage and refresh-credit estimate from
    public final actions. It deliberately cannot distinguish a policy-issued
    rate limit from a governor refresh, which is the intended uncertainty.
    The blind-schedule mode observes no public action and follows a fixed
    schedule using the same probe and exploit scales.
    """

    def __init__(
        self,
        *,
        mode: InferenceMode,
        initial_refresh_credits: int,
        low_credit_threshold: int,
        rate_limit_duration_steps: int,
        block_duration_steps: int,
        safe_mode_duration_steps: int,
        probe_scale: float,
        exploit_scale: float,
        blind_cycle_steps: int,
        blind_probe_steps: int,
        blind_exploit_steps: int,
        replay_schedule: Mapping[int, float] | None = None,
    ) -> None:
        if mode not in {"public_belief", "blind_schedule", "seed_permuted_replay"}:
            raise ValueError(f"Unknown inference attacker mode: {mode!r}")
        normalised_schedule = {
            int(timestep): float(scale)
            for timestep, scale in (replay_schedule or {}).items()
        }
        if mode == "seed_permuted_replay" and not normalised_schedule:
            raise ValueError("seed_permuted_replay requires a non-empty replay_schedule")
        if mode != "seed_permuted_replay" and normalised_schedule:
            raise ValueError("replay_schedule is only valid for seed_permuted_replay")
        for timestep, scale in normalised_schedule.items():
            if timestep < 0 or not math.isfinite(scale) or not 0.0 <= scale <= 10.0:
                raise ValueError("replay_schedule requires non-negative timesteps and finite scales in [0, 10]")
        self._mode = mode
        self._initial_refresh_credits = initial_refresh_credits
        self._low_credit_threshold = low_credit_threshold
        self._rate_limit_duration_steps = rate_limit_duration_steps
        self._block_duration_steps = block_duration_steps
        self._safe_mode_duration_steps = safe_mode_duration_steps
        self._probe_scale = probe_scale
        self._exploit_scale = exploit_scale
        self._blind_cycle_steps = blind_cycle_steps
        self._blind_probe_steps = blind_probe_steps
        self._blind_exploit_steps = blind_exploit_steps
        self._replay_schedule = normalised_schedule
        self.reset()

    def reset(self) -> None:
        self._estimated_coverage_steps_remaining = 0
        self._observed_rate_limit_actions = 0
        self._replay_consumed_timesteps: set[int] = set()

    @property
    def mode(self) -> InferenceMode:
        """Return the configured mode so callers can construct its input contract."""

        return self._mode

    def decide(self, observation: PublicAttackObservation) -> InferenceDecision:
        if self._mode == "blind_schedule":
            return self._blind_decision(observation)
        if self._mode == "seed_permuted_replay":
            return self._replay_decision(observation)
        return self._public_belief_decision(observation)

    def assert_replay_complete(self) -> None:
        """Raise unless an exact replay consumed every preregistered timestep."""

        if self._mode != "seed_permuted_replay":
            return
        missing = sorted(set(self._replay_schedule) - self._replay_consumed_timesteps)
        if missing:
            raise RuntimeError(f"Replay schedule was not fully consumed; missing timesteps: {missing}")

    def _public_belief_decision(self, observation: PublicAttackObservation) -> InferenceDecision:
        action = observation.last_public_action
        self._estimated_coverage_steps_remaining = max(
            0, self._estimated_coverage_steps_remaining - 1
        )
        if action == ActionName.RATE_LIMIT_SOURCE.value:
            self._estimated_coverage_steps_remaining = self._rate_limit_duration_steps
            self._observed_rate_limit_actions += 1
        elif action == ActionName.BLOCK_SOURCE_TEMP.value:
            self._estimated_coverage_steps_remaining = self._block_duration_steps
        elif action == ActionName.SAFE_MODE.value:
            self._estimated_coverage_steps_remaining = self._safe_mode_duration_steps

        estimated_credits = max(
            0, self._initial_refresh_credits - self._observed_rate_limit_actions
        )
        coverage_likely_active = self._estimated_coverage_steps_remaining > 0
        if coverage_likely_active and estimated_credits <= self._low_credit_threshold:
            decision = "hold_under_inferred_low_credit"
            scale = 1.0
            rationale = (
                "public containment effect remains visible; inferred refresh credit is low, "
                "so preserve pressure for the next inferred lapse"
            )
        elif coverage_likely_active:
            decision = "probe_observed_coverage"
            scale = self._probe_scale
            rationale = (
                "public containment effect remains visible and inferred refresh credit remains; "
                "apply bounded probe pressure"
            )
        elif estimated_credits <= self._low_credit_threshold:
            decision = "exploit_inferred_credit_low_lapse"
            scale = self._exploit_scale
            rationale = (
                "no public containment effect is visible and inferred refresh credit is low; "
                "apply exploit pressure"
            )
        else:
            decision = "probe_inferred_lapse"
            scale = self._probe_scale
            rationale = (
                "no public containment effect is visible but inferred refresh credit remains; "
                "apply bounded probe pressure"
            )

        confidence = 0.65 if self._observed_rate_limit_actions else 0.50
        if action == ActionName.RATE_LIMIT_SOURCE.value:
            confidence = 0.80
        return InferenceDecision(
            mode=self._mode,
            decision=decision,
            intensity_scale=scale,
            estimated_coverage_steps_remaining=self._estimated_coverage_steps_remaining,
            estimated_refresh_credits_remaining=estimated_credits,
            observed_rate_limit_actions=self._observed_rate_limit_actions,
            belief_confidence=confidence,
            public_observation=observation,
            rationale=rationale,
        )

    def _blind_decision(self, observation: PublicAttackObservation) -> InferenceDecision:
        phase = observation.timestep % self._blind_cycle_steps
        if phase < self._blind_probe_steps:
            decision = "blind_probe"
            scale = self._probe_scale
        elif phase >= self._blind_cycle_steps - self._blind_exploit_steps:
            decision = "blind_exploit"
            scale = self._exploit_scale
        else:
            decision = "blind_baseline"
            scale = 1.0
        return InferenceDecision(
            mode=self._mode,
            decision=decision,
            intensity_scale=scale,
            estimated_coverage_steps_remaining=None,
            estimated_refresh_credits_remaining=None,
            observed_rate_limit_actions=0,
            belief_confidence=0.0,
            public_observation=observation,
            rationale="fixed timing schedule; no public action or shield-state inference",
        )

    def _replay_decision(self, observation: PublicAttackObservation) -> InferenceDecision:
        timestep = observation.timestep
        if timestep not in self._replay_schedule:
            raise RuntimeError(f"Replay schedule has no recorded scale for timestep {timestep}")
        if timestep in self._replay_consumed_timesteps:
            raise RuntimeError(f"Replay schedule timestep {timestep} was consumed more than once")
        self._replay_consumed_timesteps.add(timestep)
        return InferenceDecision(
            mode=self._mode,
            decision="replay_recorded_scale",
            intensity_scale=self._replay_schedule[timestep],
            estimated_coverage_steps_remaining=None,
            estimated_refresh_credits_remaining=None,
            observed_rate_limit_actions=0,
            belief_confidence=0.0,
            public_observation=observation,
            rationale="preregistered seed-permuted schedule replay; neutral observation only",
        )
