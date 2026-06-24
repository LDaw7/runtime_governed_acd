"""Fixed witness inventory validation for the Pico shadow v2 observability branch.

No-device only. This module validates a *reviewed, fixed* role/node/port witness
inventory and (optionally) checks an observed identity record against that fixed
mapping. It never discovers serial devices, scans ports, opens hardware, or
infers roles from arbitrary ports.

A future identity preflight (readiness stage I1) would compare this reviewed
inventory to the device identity actually reported by attached witnesses. This
module only fixes the contract that comparison uses; it performs no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from rgacd.hil.pico_shadow_witness import CORE_ROLES


# Roles that are allowed to appear in a reviewed inventory. Core roles plus the
# established optional witness used by the existing dry-run/shadow evidence.
ALLOWED_ROLES: frozenset[str] = frozenset({*CORE_ROLES, "noisy_witness"})

# Keys that, if present and truthy at any depth, indicate an arbitrary discovery
# or port-scan path. A reviewed fixed inventory must not request discovery.
DISCOVERY_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "discover",
        "discovery",
        "auto_discover",
        "autodiscover",
        "scan",
        "scan_ports",
        "port_scan",
        "probe_ports",
        "enumerate_ports",
        "glob",
        "wildcard",
    }
)

# Characters that make a port path a pattern rather than a fixed device path.
_WILDCARD_CHARS: tuple[str, ...] = ("*", "?", "[", "]")


@dataclass(frozen=True, slots=True)
class FixedWitness:
    role: str
    node_id: str
    port: str

    def identity_key(self) -> tuple[str, str, str]:
        return (self.role, self.node_id, self.port)


@dataclass(slots=True)
class InventoryValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    witnesses: tuple[FixedWitness, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "errors": list(self.errors),
            "witness_count": len(self.witnesses),
            "witnesses": [
                {"role": w.role, "node_id": w.node_id, "port": w.port}
                for w in self.witnesses
            ],
        }


def validate_fixed_witness_inventory(
    inventory: dict[str, Any],
    *,
    reviewed: dict[str, Any] | None = None,
) -> InventoryValidationResult:
    """Validate a reviewed, fixed witness inventory.

    Fail-closed: any structural problem, discovery request, wildcard port, or
    (when ``reviewed`` is supplied) any missing/extra/mismatched record makes the
    result invalid. ``reviewed`` is the previously-reviewed mapping the observed
    inventory must match exactly.
    """

    errors: list[str] = []

    if not isinstance(inventory, dict):
        return InventoryValidationResult(ok=False, errors=["inventory is not a mapping"])

    if inventory.get("dry_run") is not True:
        errors.append("inventory must set dry_run: true")
    if inventory.get("shadow_only") is not True:
        errors.append("inventory must set shadow_only: true")
    if inventory.get("discovery_allowed") is not False:
        errors.append("inventory must explicitly set discovery_allowed: false")

    discovery_hits = _discovery_violations(inventory)
    errors.extend(discovery_hits)

    witnesses, witness_errors = _parse_witnesses(inventory.get("witnesses"))
    errors.extend(witness_errors)

    if reviewed is not None:
        errors.extend(_compare_to_reviewed(witnesses, reviewed))

    return InventoryValidationResult(
        ok=not errors,
        errors=errors,
        witnesses=tuple(witnesses),
    )


def _parse_witnesses(raw: Any) -> tuple[list[FixedWitness], list[str]]:
    errors: list[str] = []
    if not isinstance(raw, list) or not raw:
        return [], ["inventory must list at least one witness under 'witnesses'"]

    witnesses: list[FixedWitness] = []
    seen_roles: set[str] = set()
    seen_nodes: set[str] = set()
    seen_ports: set[str] = set()

    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            errors.append(f"witness[{index}] is not a mapping")
            continue
        role = str(entry.get("role", "")).strip()
        node_id = str(entry.get("node_id", "")).strip()
        port = str(entry.get("port", "")).strip()

        if not role:
            errors.append(f"witness[{index}] is missing role")
        elif role not in ALLOWED_ROLES:
            errors.append(f"witness[{index}] has unreviewed role {role!r}")
        elif role in seen_roles:
            errors.append(f"duplicate witness role {role!r}")
        seen_roles.add(role)

        if not node_id:
            errors.append(f"witness[{index}] ({role or '?'}) is missing node_id")
        elif node_id in seen_nodes:
            errors.append(f"duplicate witness node_id {node_id!r}")
        seen_nodes.add(node_id)

        if not port:
            errors.append(f"witness[{index}] ({role or '?'}) is missing port")
        else:
            if any(char in port for char in _WILDCARD_CHARS):
                errors.append(f"witness {role or '?'} port {port!r} is a wildcard/pattern, not a fixed path")
            if port in seen_ports:
                errors.append(f"duplicate witness port {port!r}")
        seen_ports.add(port)

        witnesses.append(FixedWitness(role=role, node_id=node_id, port=port))

    return witnesses, errors


def _compare_to_reviewed(
    observed: list[FixedWitness], reviewed: dict[str, Any]
) -> list[str]:
    reviewed_witnesses, reviewed_errors = _parse_witnesses(reviewed.get("witnesses"))
    if reviewed_errors:
        return [f"reviewed mapping invalid: {error}" for error in reviewed_errors]

    observed_keys = {w.identity_key() for w in observed}
    reviewed_keys = {w.identity_key() for w in reviewed_witnesses}

    errors: list[str] = []
    for key in sorted(reviewed_keys - observed_keys):
        errors.append(f"missing reviewed witness role/node/port {key}")
    for key in sorted(observed_keys - reviewed_keys):
        errors.append(f"extra/unreviewed witness role/node/port {key}")

    # Surface role-level mismatches explicitly (same role, different node/port).
    reviewed_by_role = {w.role: w for w in reviewed_witnesses}
    for witness in observed:
        match = reviewed_by_role.get(witness.role)
        if match is not None and match.identity_key() != witness.identity_key():
            errors.append(
                f"mismatched witness for role {witness.role!r}: "
                f"observed {(witness.node_id, witness.port)} != reviewed {(match.node_id, match.port)}"
            )
    return errors


def _discovery_violations(value: Any, *, path: str = "$") -> list[str]:
    violations: list[str] = []
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = str(key).lower()
            if normalized in DISCOVERY_FORBIDDEN_KEYS and _is_truthy(nested):
                violations.append(f"forbidden discovery/scan request at {path}.{key}")
            violations.extend(_discovery_violations(nested, path=f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            violations.extend(_discovery_violations(item, path=f"{path}[{index}]"))
    elif isinstance(value, str):
        if _looks_like_glob_port(value):
            violations.append(f"wildcard/glob port path at {path}: {value!r}")
    return violations


def _looks_like_glob_port(value: str) -> bool:
    lowered = value.lower()
    if not ("/dev/" in lowered or "com" in lowered or "tty" in lowered):
        return False
    return any(char in value for char in _WILDCARD_CHARS)


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "on"}
    return bool(value)


def is_pure_path_like(value: str) -> bool:
    """Best-effort check that a port string parses as a concrete path token.

    Used only for diagnostics; no filesystem access is performed.
    """

    if not value or any(char in value for char in _WILDCARD_CHARS):
        return False
    try:
        PurePosixPath(value)
        PureWindowsPath(value)
    except (TypeError, ValueError):
        return False
    return True
