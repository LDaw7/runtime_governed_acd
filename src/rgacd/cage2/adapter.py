"""Direct-Blue adapter primitive without a runner or external CybORG import."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any, Mapping, Protocol

from rgacd.analysis.cage2_trace import Cage2TraceRecord, action_record, action_space_digest
from rgacd.cage2.governor import ActionTypes, GovernorDecision, resolve_restore_to_remove


BLUE_AGENT = "Blue"
RED_AGENT = "Red"


class DirectBlueEnvironment(Protocol):
    def reset(self, agent: str, seed: int) -> Any: ...

    def get_action_space(self, agent: str) -> Mapping[str, Any]: ...

    def get_observation(self, agent: str) -> Mapping[str, Any]: ...

    def step(self, agent: str, action: Any) -> Any: ...

    def get_last_action(self, agent: str) -> Any: ...


class DirectBlueProposer(Protocol):
    def set_initial_values(self, action_space: Mapping[str, Any], observation: Mapping[str, Any]) -> None: ...

    def get_action(self, observation: Mapping[str, Any], action_space: Mapping[str, Any]) -> Any: ...

    def end_episode(self) -> None: ...


@dataclass(frozen=True)
class AdapterStep:
    decision: GovernorDecision
    trace: Cage2TraceRecord
    observation: Mapping[str, Any]
    action_space: Mapping[str, Any]


class InvalidExecutedActionError(RuntimeError):
    """The environment did not execute the resolver's final action exactly."""


class DirectBlueAdapter:
    """One decision-step facade; analysis-only state is deliberately absent."""

    def __init__(
        self,
        *,
        environment: DirectBlueEnvironment,
        proposer: DirectBlueProposer,
        action_types: ActionTypes,
        source_runtime_fingerprint: str,
        resolver: Callable[..., GovernorDecision] = resolve_restore_to_remove,
    ) -> None:
        self._environment = environment
        self._proposer = proposer
        self._action_types = action_types
        self._source_runtime_fingerprint = source_runtime_fingerprint
        self._resolver = resolver
        self._observation: Mapping[str, Any] | None = None
        self._action_space: Mapping[str, Any] | None = None
        self._seed: int | None = None
        self._closed = True

    def reset(self, *, seed: int) -> None:
        self.close()
        result = self._environment.reset(agent=BLUE_AGENT, seed=seed)
        observation = getattr(result, "observation", None)
        action_space = getattr(result, "action_space", None)
        if observation is None:
            observation = self._environment.get_observation(BLUE_AGENT)
        if action_space is None:
            action_space = self._environment.get_action_space(BLUE_AGENT)
        self._observation = observation
        self._action_space = action_space
        self._seed = seed
        self._proposer.set_initial_values(action_space=action_space, observation=observation)
        self._closed = False

    def step(self, *, timestep: int) -> AdapterStep:
        if self._closed or self._observation is None or self._action_space is None or self._seed is None:
            raise RuntimeError("DirectBlueAdapter must be reset before stepping")
        try:
            proposed = self._proposer.get_action(self._observation, self._action_space)
            decision = self._resolver(
                observation=self._observation,
                proposed_action=proposed,
                action_space=self._action_space,
                action_types=self._action_types,
            )
            result = self._environment.step(agent=BLUE_AGENT, action=decision.final_action)
            executed = self._environment.get_last_action(BLUE_AGENT)
            if action_record(executed) != action_record(decision.final_action):
                raise InvalidExecutedActionError("CybORG did not execute the selected final Blue action")
            next_observation = getattr(result, "observation", None)
            next_action_space = getattr(result, "action_space", None)
            if next_observation is None:
                next_observation = self._environment.get_observation(BLUE_AGENT)
            if next_action_space is None:
                next_action_space = self._environment.get_action_space(BLUE_AGENT)
            trace = Cage2TraceRecord(
                seed=self._seed,
                timestep=timestep,
                source_runtime_fingerprint=self._source_runtime_fingerprint,
                proposed_action=action_record(proposed),
                final_action=action_record(decision.final_action),
                executed_blue_action=action_record(executed),
                blue_success=str(next_observation.get("success")),
                blue_reward=float(getattr(result, "reward", 0.0)),
                done=bool(getattr(result, "done", False)),
                red_action=action_record(self._environment.get_last_action(RED_AGENT)),
                dynamic_action_space_digest=action_space_digest(self._action_space),
                primary_metric_bit=None,
                security_retention_metric_bit=None,
            )
            self._observation = next_observation
            self._action_space = next_action_space
            adapter_step = AdapterStep(decision, trace, next_observation, next_action_space)
            if trace.done:
                self.close()
            return adapter_step
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self._proposer.end_episode()
        self._closed = True
