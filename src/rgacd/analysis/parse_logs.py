"""Parse JSONL experiment logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from rgacd.logging.schema import validate_event


def parse_jsonl(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            event = json.loads(stripped)
            try:
                validate_event(event)
            except ValueError as exc:
                raise ValueError(f"Invalid event at {path}:{line_number}: {exc}") from exc
            events.append(event)
    return events


def iter_log_files(path: str | Path) -> Iterable[Path]:
    source = Path(path)
    if source.is_file():
        yield source
        return
    yield from sorted(source.rglob("*.jsonl"))

