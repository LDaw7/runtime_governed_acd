"""Deterministic JSONL logger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO

from rgacd.logging.schema import deterministic_timestamp, validate_event


class JSONLLogger:
    """Write schema-validated JSONL events."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO = self.path.open("w", encoding="utf-8")

    def log(
        self,
        *,
        run_id: str,
        episode_id: str,
        step: int,
        component: str,
        event_type: str,
        payload: dict[str, Any],
        timestamp: str | None = None,
        offset_ms: int = 0,
    ) -> dict[str, Any]:
        event = {
            "run_id": run_id,
            "episode_id": episode_id,
            "step": step,
            "timestamp": timestamp or deterministic_timestamp(step, offset_ms=offset_ms),
            "component": component,
            "event_type": event_type,
            "payload": payload,
        }
        validate_event(event)
        self._handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
        self._handle.flush()
        return event

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JSONLLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

