"""Canonical trace records and strict candidate/no-op parity comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Any, Mapping, Sequence

from rgacd.cage2.governor import action_parameters


def _canonical_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted((_canonical_value(item) for item in value), key=repr)
    if hasattr(value, "name") and hasattr(value, "value"):
        return str(value.name)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json(value: Any) -> str:
    """Stable JSON encoding for semantic trace fields."""

    return json.dumps(_canonical_value(value), sort_keys=True, separators=(",", ":"))


def action_record(action: Any) -> dict[str, Any]:
    return {
        "class": f"{type(action).__module__}.{type(action).__qualname__}",
        "parameters": _canonical_value(action_parameters(action)),
    }


def action_space_digest(action_space: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(action_space).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Cage2TraceRecord:
    seed: int
    timestep: int
    source_runtime_fingerprint: str
    proposed_action: dict[str, Any]
    final_action: dict[str, Any]
    executed_blue_action: dict[str, Any]
    blue_success: str
    blue_reward: float
    done: bool
    red_action: dict[str, Any]
    dynamic_action_space_digest: str
    primary_metric_bit: int | None
    security_retention_metric_bit: int | None

    def canonical(self) -> str:
        return canonical_json(asdict(self))


def attach_analysis_metric_bits(
    record: Cage2TraceRecord,
    *,
    primary_metric_bit: int,
    security_retention_metric_bit: int,
) -> Cage2TraceRecord:
    """Attach post-round analysis outputs after the adapter decision is complete."""

    if primary_metric_bit not in (0, 1) or security_retention_metric_bit not in (0, 1):
        raise ValueError("CAGE-2 metric bits must be binary")
    return replace(
        record,
        primary_metric_bit=primary_metric_bit,
        security_retention_metric_bit=security_retention_metric_bit,
    )


def assert_exact_trace_identity(
    candidate: Sequence[Cage2TraceRecord], no_op: Sequence[Cage2TraceRecord]
) -> None:
    """Reject every semantic difference between candidate and no-op records."""

    if len(candidate) != len(no_op):
        raise ValueError(f"CAGE-2 no-op trace length mismatch: {len(candidate)} != {len(no_op)}")
    for index, (candidate_record, no_op_record) in enumerate(zip(candidate, no_op, strict=True)):
        if None in (candidate_record.primary_metric_bit, candidate_record.security_retention_metric_bit):
            raise ValueError("CAGE-2 candidate trace lacks analysis metric bits")
        if None in (no_op_record.primary_metric_bit, no_op_record.security_retention_metric_bit):
            raise ValueError("CAGE-2 no-op trace lacks analysis metric bits")
        if candidate_record.canonical() != no_op_record.canonical():
            raise ValueError(f"CAGE-2 no-op trace mismatch at normalized record {index}")
