"""Deterministic seeding helpers."""

from __future__ import annotations

import hashlib


def make_run_id(*parts: object) -> str:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    safe = "_".join(str(part).replace(" ", "_") for part in parts if part is not None)
    return f"{safe}_{digest}"

