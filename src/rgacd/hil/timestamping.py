"""Timestamp helpers for HIL dry-run instrumentation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import time

from rgacd.logging.schema import deterministic_timestamp


@dataclass(frozen=True, slots=True)
class TimestampSample:
    wall_clock: str
    monotonic_ns: int


def now_sample() -> TimestampSample:
    """Return wall-clock and monotonic timestamps for future real HIL use."""

    return TimestampSample(
        wall_clock=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        monotonic_ns=time.monotonic_ns(),
    )


def deterministic_hil_timestamp(step: int, offset_ms: int = 0) -> str:
    """Return deterministic timestamps for reproducible dry-run logs."""

    return deterministic_timestamp(step, offset_ms=offset_ms)
