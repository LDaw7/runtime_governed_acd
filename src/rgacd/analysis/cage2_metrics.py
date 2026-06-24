"""Analysis-only CAGE-2 state predicates and reconciliation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


OPERATIONAL_SERVER = "Op_Server0"
OT_SERVICE = "OTService"
PRIVILEGED_RED_USERNAMES = frozenset({"root", "SYSTEM"})


def operational_server_ot_service_unavailable(snapshot: Mapping[str, Any]) -> int:
    """Return the frozen primary metric bit from one post-round true-state snapshot."""

    host = snapshot.get(OPERATIONAL_SERVER, {})
    processes = host.get("Processes", ()) if isinstance(host, Mapping) else ()
    active = any(
        isinstance(process, Mapping) and process.get("Process Name") == OT_SERVICE
        for process in processes
    )
    return int(not active)


def red_operational_server_privileged(snapshot: Mapping[str, Any]) -> int:
    """Return the frozen security-retention metric bit from one true-state snapshot."""

    host = snapshot.get(OPERATIONAL_SERVER, {})
    sessions = host.get("Sessions", ()) if isinstance(host, Mapping) else ()
    return int(
        any(
            isinstance(session, Mapping)
            and session.get("Agent") == "Red"
            and session.get("Username") in PRIVILEGED_RED_USERNAMES
            for session in sessions
        )
    )


def reconcile_metric_bits(bits: Iterable[int], reported_duration: int) -> None:
    """Fail closed when a reported duration disagrees with trace-level bits."""

    observed = sum(bits)
    if observed != reported_duration:
        raise ValueError(
            f"CAGE-2 metric reconciliation mismatch: trace={observed}, reported={reported_duration}"
        )
