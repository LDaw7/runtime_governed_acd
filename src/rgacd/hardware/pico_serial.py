"""RP2040 Pico witness serial stub."""

from __future__ import annotations

from dataclasses import dataclass

from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


@dataclass(frozen=True, slots=True)
class PicoWitnessVote:
    witness_id: str
    approved: bool
    latency_ms: int


class PicoSerialWitnessClient:
    """Optional serial boundary for future Pico witness quorum experiments."""

    def __init__(self, dry_run: bool = True) -> None:
        self.dry_run = dry_run

    def query(self, action: ActionName | str, state: DefenceState) -> tuple[PicoWitnessVote, ...]:
        action_name = ActionName.from_value(action)
        if not self.dry_run:
            raise NotImplementedError("Real Pico serial witness queries are not implemented in the MVP")
        approved = state.observed_alert_level >= 0.60 or state.service_health < 0.35
        return tuple(
            PicoWitnessVote(
                witness_id=f"pico_stub_{index}",
                approved=approved if index != 3 else approved or action_name == ActionName.RESTART_SERVICE,
                latency_ms=0,
            )
            for index in range(4)
        )

