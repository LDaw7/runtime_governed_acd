"""Host-monotonic Pico shadow observability bridge (no-device, shadow-only).

This bridge extends the existing dry-run shadow-witness instrumentation with:

* host-monotonic query timing provenance (`time.perf_counter_ns` by default,
  injectable for deterministic no-device tests) recorded as start / completion /
  elapsed plus clock source and resolution;
* device-reported latency kept as a *separately labelled* telemetry field, never
  conflated with host timing;
* query-resource cleanup attempted and recorded on the normal, timeout,
  parse-failure, and exception paths;
* fixed-inventory identity attribution (role / node_id / port) with no discovery.

It is observe-only by construction: it never returns a decision, never feeds the
proposer/shield/final action, and raises if any event would claim action
influence. Hypothetical quorum summaries are emitted strictly as
``observational_only`` telemetry.

It emits its own ``pico_shadow_v2_*`` event schema so the existing v1 shadow
events and their validation remain untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from rgacd.hil import pico_serial
from rgacd.hil.pico_shadow_v2_inventory import (
    FixedWitness,
    validate_fixed_witness_inventory,
)
from rgacd.hil.pico_shadow_witness import CORE_ROLES
from rgacd.logging.jsonl_logger import JSONLLogger


OBSERVABILITY_SCHEMA = "pico_shadow_v2"
DEFAULT_CLOCK_SOURCE = "time.perf_counter_ns"

QUERY_STARTED = "pico_shadow_v2_query_started"
VOTE_RECEIVED = "pico_shadow_v2_vote_received"
VOTE_TIMEOUT = "pico_shadow_v2_vote_timeout"
QUORUM_COMPUTED = "pico_shadow_v2_quorum_computed"
QUERY_COMPLETED = "pico_shadow_v2_query_completed"

V2_EVENT_TYPES: frozenset[str] = frozenset(
    {QUERY_STARTED, VOTE_RECEIVED, VOTE_TIMEOUT, QUORUM_COMPUTED, QUERY_COMPLETED}
)

# Resolved once at import; pure metadata, no device access.
_DEFAULT_CLOCK_RESOLUTION_NS = int(time.get_clock_info("perf_counter").resolution * 1_000_000_000)


@dataclass(frozen=True, slots=True)
class HostTiming:
    monotonic_start_ns: int
    monotonic_completion_ns: int
    elapsed_ns: int
    clock_source: str
    clock_resolution_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "monotonic_start_ns": self.monotonic_start_ns,
            "monotonic_completion_ns": self.monotonic_completion_ns,
            "elapsed_ns": self.elapsed_ns,
            "clock_source": self.clock_source,
            "clock_resolution_ns": self.clock_resolution_ns,
        }


@dataclass(frozen=True, slots=True)
class ShadowV2Vote:
    role: str
    node_id: str
    port: str
    status: str | None
    safe: bool | None
    timed_out: bool
    parse_ok: bool
    error: str | None
    device_reported_latency_ms: int | None
    host_timing: HostTiming
    cleanup_status: str


@dataclass(frozen=True, slots=True)
class ShadowV2Observation:
    witness_count: int
    votes_received: int
    timeouts: int
    parse_failures: int
    errors: int
    safe_count: int
    unsafe_count: int
    quorum_2_of_3_core_pass: bool
    quorum_3_of_4_pass: bool
    aggregate_host_timing: HostTiming
    votes: tuple[ShadowV2Vote, ...] = field(default_factory=tuple)
    affects_action: bool = False
    action_unchanged: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "witness_count": self.witness_count,
            "votes_received": self.votes_received,
            "timeouts": self.timeouts,
            "parse_failures": self.parse_failures,
            "errors": self.errors,
            "safe_count": self.safe_count,
            "unsafe_count": self.unsafe_count,
            "quorum_2_of_3_core_pass": self.quorum_2_of_3_core_pass,
            "quorum_3_of_4_pass": self.quorum_3_of_4_pass,
            "quorum_observational_only": True,
            "affects_action": self.affects_action,
            "action_unchanged": self.action_unchanged,
        }


class HostMonotonicShadowBridge:
    """Observe-only shadow bridge with host-monotonic timing and cleanup records."""

    def __init__(
        self,
        inventory: dict[str, Any],
        *,
        query_vote_fn: Callable[..., dict[str, Any] | None] | None = None,
        clock_ns: Callable[[], int] | None = None,
        clock_source: str = DEFAULT_CLOCK_SOURCE,
        clock_resolution_ns: int | None = None,
        cleanup_fn: Callable[[FixedWitness], None] | None = None,
        command: str = "QUERY",
        timeout_ms: int = 1000,
        baudrate: int = 115200,
        logger: JSONLLogger | None = None,
    ) -> None:
        validation = validate_fixed_witness_inventory(inventory)
        if not validation.ok:
            raise RuntimeError(
                "Pico shadow v2 inventory invalid: " + "; ".join(validation.errors)
            )
        if command not in pico_serial.ALLOWED_PICO_COMMANDS:
            raise RuntimeError("Configured Pico shadow v2 query command is not allowed")
        self.witnesses: tuple[FixedWitness, ...] = validation.witnesses
        self._query_function_owns_transport_lifecycle = query_vote_fn is None
        self.query_vote_fn = query_vote_fn or pico_serial.query_vote
        self.clock_ns = clock_ns or time.perf_counter_ns
        self.clock_source = clock_source
        self.clock_resolution_ns = (
            clock_resolution_ns if clock_resolution_ns is not None else _DEFAULT_CLOCK_RESOLUTION_NS
        )
        self.cleanup_fn = cleanup_fn
        self.command = command
        self.timeout_ms = int(timeout_ms)
        self.baudrate = int(baudrate)
        self.logger = logger

    def with_logger(self, logger: JSONLLogger) -> "HostMonotonicShadowBridge":
        clone = HostMonotonicShadowBridge.__new__(HostMonotonicShadowBridge)
        clone.witnesses = self.witnesses
        clone._query_function_owns_transport_lifecycle = self._query_function_owns_transport_lifecycle
        clone.query_vote_fn = self.query_vote_fn
        clone.clock_ns = self.clock_ns
        clone.clock_source = self.clock_source
        clone.clock_resolution_ns = self.clock_resolution_ns
        clone.cleanup_fn = self.cleanup_fn
        clone.command = self.command
        clone.timeout_ms = self.timeout_ms
        clone.baudrate = self.baudrate
        clone.logger = logger
        return clone

    def query(
        self,
        run_id: str,
        episode_id: str,
        step: int,
        action: str,
        metadata: dict[str, Any] | None = None,
    ) -> ShadowV2Observation:
        metadata = dict(metadata or {})
        if metadata.get("dry_run") is False:
            raise RuntimeError("Pico shadow v2 metadata cannot set dry_run=false")

        shadow_query_id = f"{run_id}:pico_shadow_v2:{step}"
        aggregate_start = self.clock_ns()
        self._log(
            run_id,
            episode_id,
            step,
            QUERY_STARTED,
            {
                "shadow_query_id": shadow_query_id,
                "action": action,
                "role": "aggregate",
                "node_id": "",
                "port": "aggregate",
                "status": "STARTED",
                "expected_witnesses": [w.role for w in self.witnesses],
                "monotonic_start_ns": aggregate_start,
                "clock_source": self.clock_source,
                "clock_resolution_ns": self.clock_resolution_ns,
                "metadata": _safe_metadata(metadata),
            },
        )

        votes: list[ShadowV2Vote] = []
        for witness in self.witnesses:
            votes.append(self._query_witness(run_id, episode_id, step, action, shadow_query_id, witness))

        aggregate_completion = self.clock_ns()
        aggregate_timing = HostTiming(
            monotonic_start_ns=aggregate_start,
            monotonic_completion_ns=aggregate_completion,
            elapsed_ns=max(0, aggregate_completion - aggregate_start),
            clock_source=self.clock_source,
            clock_resolution_ns=self.clock_resolution_ns,
        )
        observation = _compute_observation(self.witnesses, votes, aggregate_timing)

        quorum_payload = {
            "shadow_query_id": shadow_query_id,
            "action": action,
            "role": "aggregate",
            "node_id": "",
            "port": "aggregate",
            "status": "COMPUTED",
            "quorum_observational_only": True,
            "final_action_changed": False,
            **observation.to_dict(),
            "aggregate_host_timing": aggregate_timing.to_dict(),
        }
        self._log(run_id, episode_id, step, QUORUM_COMPUTED, quorum_payload)
        self._log(
            run_id,
            episode_id,
            step,
            QUERY_COMPLETED,
            {**quorum_payload, "status": "COMPLETED"},
        )

        if observation.affects_action or not observation.action_unchanged:
            raise RuntimeError("Pico shadow v2 witness attempted to affect action")
        return observation

    def _query_witness(
        self,
        run_id: str,
        episode_id: str,
        step: int,
        action: str,
        shadow_query_id: str,
        witness: FixedWitness,
    ) -> ShadowV2Vote:
        start = self.clock_ns()
        status: str | None = None
        safe: bool | None = None
        timed_out = False
        parse_ok = True
        error: str | None = None
        device_latency: int | None = None
        try:
            raw = self.query_vote_fn(
                witness.port,
                command=self.command,
                timeout_ms=self.timeout_ms,
                baudrate=self.baudrate,
            )
            if raw is None:
                timed_out = True
            else:
                status = str(raw.get("status", "")).upper()
                parse_ok = bool(raw.get("parse_ok", status in {"SAFE", "UNSAFE"}))
                safe = (status == "SAFE") if parse_ok else None
                raw_latency = raw.get("latency_ms")
                device_latency = int(raw_latency) if isinstance(raw_latency, (int, float)) else None
        except Exception as exc:  # noqa: BLE001 - record any query failure, never propagate
            parse_ok = False
            status = "ERROR"
            error = type(exc).__name__
        finally:
            cleanup_status = self._cleanup(witness)
            completion = self.clock_ns()

        host_timing = HostTiming(
            monotonic_start_ns=start,
            monotonic_completion_ns=completion,
            elapsed_ns=max(0, completion - start),
            clock_source=self.clock_source,
            clock_resolution_ns=self.clock_resolution_ns,
        )
        vote = ShadowV2Vote(
            role=witness.role,
            node_id=witness.node_id,
            port=witness.port,
            status=status,
            safe=safe,
            timed_out=timed_out,
            parse_ok=parse_ok,
            error=error,
            device_reported_latency_ms=device_latency,
            host_timing=host_timing,
            cleanup_status=cleanup_status,
        )
        event_type = VOTE_TIMEOUT if timed_out else VOTE_RECEIVED
        self._log(
            run_id,
            episode_id,
            step,
            event_type,
            {
                "shadow_query_id": shadow_query_id,
                "action": action,
                "role": vote.role,
                "node_id": vote.node_id,
                "port": vote.port,
                "status": vote.status if vote.status is not None else "TIMEOUT",
                "safe": vote.safe,
                "parse_ok": vote.parse_ok,
                "error": vote.error,
                "device_reported_latency_ms": vote.device_reported_latency_ms,
                "host_timing": host_timing.to_dict(),
                "cleanup_attempted": True,
                "cleanup_status": vote.cleanup_status,
            },
        )
        return vote

    def _cleanup(self, witness: FixedWitness) -> str:
        if self.cleanup_fn is None:
            if self._query_function_owns_transport_lifecycle:
                return "query_function_owns_transport_lifecycle"
            return "no_transport_resource"
        try:
            self.cleanup_fn(witness)
        except Exception as exc:  # noqa: BLE001 - cleanup is best-effort and always recorded
            return f"cleanup_error:{type(exc).__name__}"
        return "released"

    def _log(
        self,
        run_id: str,
        episode_id: str,
        step: int,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        if self.logger is None:
            return
        final_payload = {
            "run_id": run_id,
            "episode_id": episode_id,
            "step": step,
            "observability_schema": OBSERVABILITY_SCHEMA,
            "dry_run": True,
            "shadow_only": True,
            "quorum_used_for_decision": False,
            "shield_dependency": False,
            "affects_action": False,
            "action_unchanged": True,
            **payload,
        }
        self.logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="pico_shadow_v2_observability",
            event_type=event_type,
            payload=final_payload,
            offset_ms=29,
        )


def _compute_observation(
    witnesses: tuple[FixedWitness, ...],
    votes: list[ShadowV2Vote],
    aggregate_timing: HostTiming,
) -> ShadowV2Observation:
    # A "received" vote is one where a response object came back: not a timeout
    # and not a transport exception. Malformed responses are received-but-unparsed.
    received = [vote for vote in votes if not vote.timed_out and vote.error is None]
    parse_failures = sum(1 for vote in received if not vote.parse_ok)
    errors = sum(1 for vote in votes if vote.error is not None)
    safe_count = sum(1 for vote in received if vote.parse_ok and vote.status == "SAFE")
    unsafe_count = sum(1 for vote in received if vote.parse_ok and vote.status == "UNSAFE")
    core_safe = sum(
        1
        for vote in received
        if vote.parse_ok and vote.role in CORE_ROLES and vote.status == "SAFE"
    )
    return ShadowV2Observation(
        witness_count=len(witnesses),
        votes_received=len(received),
        timeouts=sum(1 for vote in votes if vote.timed_out),
        parse_failures=parse_failures,
        errors=errors,
        safe_count=safe_count,
        unsafe_count=unsafe_count,
        quorum_2_of_3_core_pass=core_safe >= 2,
        quorum_3_of_4_pass=safe_count >= 3,
        aggregate_host_timing=aggregate_timing,
        votes=tuple(votes),
    )


def _safe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    forbidden = {"shield_decision_id", "shield_dependency", "affects_shield", "applied_to_shield"}
    return {key: value for key, value in metadata.items() if key not in forbidden}


def dry_run_safe_vote(port: str, **kwargs: Any) -> dict[str, Any]:
    """Deterministic no-device synthetic witness vote (always SAFE).

    Never opens a serial device. Used as the default query function for the
    config-driven bridge so that enabling shadow v2 without an explicit device
    authorization stays no-device by construction.
    """

    return {"status": "SAFE", "safe": True, "latency_ms": 11, "dry_run": True}
