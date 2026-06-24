"""JSONL logging for Pico witness dry-run discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rgacd.hil.pico_serial import now_iso
from rgacd.logging.jsonl_logger import JSONLLogger


class PicoWitnessLogger:
    def __init__(self, path: str | Path, *, run_id: str, episode_id: str = "episode_000") -> None:
        self._logger = JSONLLogger(path)
        self.run_id = run_id
        self.episode_id = episode_id

    def log(self, event_type: str, *, step: int, payload: dict[str, Any]) -> None:
        final_payload = {"dry_run": True, **payload}
        self._logger.log(
            run_id=self.run_id,
            episode_id=self.episode_id,
            step=step,
            component="pico_witness",
            event_type=event_type,
            timestamp=now_iso(),
            payload=final_payload,
        )

    def log_episode_finished(self, step: int) -> None:
        self._logger.log(
            run_id=self.run_id,
            episode_id=self.episode_id,
            step=step,
            component="pico_witness",
            event_type="episode_finished",
            timestamp=now_iso(),
            payload={"steps": step, "dry_run": True},
        )

    def close(self) -> None:
        self._logger.close()

    def __enter__(self) -> "PicoWitnessLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
