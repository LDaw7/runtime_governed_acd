"""Pure evidence and interpretation helpers for the reviewed CAGE-2 scenario-regime matrix."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from rgacd.analysis.cage2_trace import canonical_json


def compact_snapshot_record(
    *,
    timestep: int,
    snapshot: Mapping[str, Any],
    primary_metric_bit: int,
    security_retention_metric_bit: int,
) -> dict[str, Any]:
    """Preserve one raw analysis snapshot in canonical compact form with a digest."""

    if primary_metric_bit not in (0, 1) or security_retention_metric_bit not in (0, 1):
        raise ValueError("CAGE-2 snapshot metric bits must be binary")
    state_json = canonical_json(snapshot)
    return {
        "timestep": timestep,
        "state": json.loads(state_json),
        "state_sha256": hashlib.sha256(state_json.encode("utf-8")).hexdigest(),
        "primary_metric_bit": primary_metric_bit,
        "security_retention_metric_bit": security_retention_metric_bit,
    }


def digest_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Return a stable digest over compact persisted records."""

    return hashlib.sha256(canonical_json(records).encode("utf-8")).hexdigest()


def classify_partition(
    *,
    candidate_primary_mean: float,
    candidate_retention_mean: float,
    active_primary_mean: float,
    active_retention_mean: float,
) -> str:
    """Apply the preregistered per-scenario/partition interpretation rule."""

    if active_retention_mean > candidate_retention_mean:
        return "harmful"
    if active_primary_mean <= candidate_primary_mean - 1.0:
        return "positive"
    return "neutral"


def scenario_descriptor(partition_classifications: Mapping[str, str]) -> str:
    """Combine reference and held-out labels without pooling either scenario."""

    expected = {"reference", "heldout"}
    if set(partition_classifications) != expected:
        raise ValueError("CAGE-2 scenario descriptor requires exactly reference and heldout labels")
    labels = set(partition_classifications.values())
    if not labels <= {"positive", "harmful", "neutral"}:
        raise ValueError("CAGE-2 scenario descriptor received an unknown classification")
    if "harmful" in labels:
        return "harmful"
    if labels == {"positive"}:
        return "consistent_positive"
    return "mixed_neutral"
