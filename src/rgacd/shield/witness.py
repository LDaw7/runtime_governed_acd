"""Simulated Pico-like witness quorum for high-regret actions."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState
from rgacd.shield.rules import evidence_score


@dataclass(slots=True)
class WitnessQuorumConfig:
    enabled: bool = False
    witness_count: int = 4
    quorum_threshold: int = 2
    disagreement_probability: float = 0.05
    latency_ms: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "WitnessQuorumConfig":
        if not data:
            return cls()
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown WitnessQuorumConfig keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.witness_count <= 0 or self.witness_count > 32:
            raise ValueError("witness_count must be in [1, 32]")
        if self.quorum_threshold <= 0 or self.quorum_threshold > self.witness_count:
            raise ValueError("quorum_threshold must be in [1, witness_count]")
        if self.disagreement_probability < 0.0 or self.disagreement_probability > 1.0:
            raise ValueError("disagreement_probability must be in [0, 1]")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")


@dataclass(frozen=True, slots=True)
class WitnessResult:
    requested: bool
    approved: bool
    votes: tuple[bool, ...]
    threshold: int
    latency_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "approved": self.approved,
            "votes": list(self.votes),
            "threshold": self.threshold,
            "latency_ms": self.latency_ms,
        }


class SimulatedWitnessQuorum:
    """Deterministic, local-only quorum model for Pico-like witnesses."""

    def __init__(self, config: WitnessQuorumConfig | None = None) -> None:
        self.config = config or WitnessQuorumConfig()
        self.config.validate()

    def query(
        self, action: ActionName, state: DefenceState, rng: random.Random
    ) -> WitnessResult:
        if not self.config.enabled:
            return WitnessResult(
                requested=False,
                approved=True,
                votes=tuple(),
                threshold=self.config.quorum_threshold,
                latency_ms=0,
            )
        evidence = evidence_score(state)
        base_vote = evidence >= (0.62 if action != ActionName.SAFE_MODE else 0.78)
        votes: list[bool] = []
        for _ in range(self.config.witness_count):
            vote = base_vote
            if rng.random() < self.config.disagreement_probability:
                vote = not vote
            votes.append(vote)
        approved = sum(1 for vote in votes if vote) >= self.config.quorum_threshold
        return WitnessResult(
            requested=True,
            approved=approved,
            votes=tuple(votes),
            threshold=self.config.quorum_threshold,
            latency_ms=self.config.latency_ms,
        )

