"""Dry-run Pico USB serial witness discovery helpers.

This module talks only to Pico witness firmware using the dry-run text
commands ``ID?``, ``QUERY``, and optionally ``PING``. It does not integrate
votes with shield decisions and does not perform actuation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable


ALLOWED_PICO_COMMANDS: set[str] = {"ID?", "QUERY", "PING"}


@dataclass(slots=True)
class PicoWitness:
    port: str
    node_id: str = ""
    role: str = ""
    connected: bool = False
    dry_run: bool = True
    last_seen: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "node_id": self.node_id,
            "role": self.role,
            "connected": self.connected,
            "dry_run": self.dry_run,
            "last_seen": self.last_seen,
            "metadata": dict(self.metadata),
        }


def list_candidate_ports() -> list[str]:
    serial = _serial_module()
    return sorted(str(port.device) for port in serial.tools.list_ports.comports())


def query_identity(
    port: str,
    *,
    command: str = "ID?",
    timeout_ms: int = 1000,
    baudrate: int = 115200,
    serial_factory: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    _validate_command(command)
    started = time.monotonic()
    line = _query_line(
        port,
        command=command,
        timeout_ms=timeout_ms,
        baudrate=baudrate,
        serial_factory=serial_factory,
        parser=parse_hello,
    )
    if line is None:
        return None
    parsed = parse_hello(line)
    if parsed is None:
        return None
    parsed["latency_ms"] = _elapsed_ms(started)
    return parsed


def query_vote(
    port: str,
    *,
    command: str = "QUERY",
    timeout_ms: int = 1000,
    baudrate: int = 115200,
    serial_factory: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    _validate_command(command)
    started = time.monotonic()
    line = _query_line(
        port,
        command=command,
        timeout_ms=timeout_ms,
        baudrate=baudrate,
        serial_factory=serial_factory,
        parser=parse_vote,
    )
    if line is None:
        return None
    parsed = parse_vote(line)
    if parsed is None:
        return None
    parsed["latency_ms"] = _elapsed_ms(started)
    return parsed


def parse_hello(line: str) -> dict[str, Any] | None:
    data = _parse_line(line)
    if data is None:
        return None
    if data.get("type") not in {"HELLO", "ID"}:
        return None
    node_id = data.get("node") or data.get("node_id")
    role = data.get("role")
    if not node_id or not role:
        return None
    return {
        "node_id": str(node_id),
        "role": str(role),
        "dry_run": _as_bool(data.get("dry_run", True)),
        "raw_line": line.strip(),
        "metadata": {key: value for key, value in data.items() if key not in {"type", "node", "node_id", "role", "dry_run"}},
    }


def parse_vote(line: str) -> dict[str, Any] | None:
    data = _parse_line(line)
    if data is None or data.get("type") != "VOTE":
        return None
    status = str(data.get("status", "")).upper()
    if status not in {"SAFE", "UNSAFE"}:
        return None
    node_id = data.get("node") or data.get("node_id")
    role = data.get("role")
    if not node_id or not role:
        return None
    return {
        "node_id": str(node_id),
        "role": str(role),
        "status": status,
        "safe": status == "SAFE",
        "dry_run": _as_bool(data.get("dry_run", True)),
        "raw_line": line.strip(),
        "metadata": {key: value for key, value in data.items() if key not in {"type", "node", "node_id", "role", "status", "dry_run"}},
    }


def discover_witnesses(config: str | Path | dict[str, Any]) -> list[PicoWitness]:
    settings = _settings(config)
    witnesses: list[PicoWitness] = []
    for role in settings.get("expected_witnesses", []):
        port_info = settings.get("ports", {}).get(role, {})
        port = port_info.get("path")
        if not port:
            witnesses.append(PicoWitness(port="", role=role, connected=False, dry_run=True))
            continue
        identity = query_identity(
            str(port),
            command=str(settings.get("id_command", "ID?")),
            timeout_ms=int(settings.get("timeout_ms", 1000)),
            baudrate=int(settings.get("baudrate", 115200)),
        )
        if identity is None:
            witnesses.append(
                PicoWitness(port=str(port), role=role, connected=False, dry_run=True)
            )
            continue
        witnesses.append(
            PicoWitness(
                port=str(port),
                node_id=str(identity["node_id"]),
                role=str(identity["role"]),
                connected=True,
                dry_run=bool(identity.get("dry_run", True)),
                last_seen=now_iso(),
                metadata={"expected_role": role, "raw_line": identity.get("raw_line")},
            )
        )
    return witnesses


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _query_line(
    port: str,
    *,
    command: str,
    timeout_ms: int,
    baudrate: int,
    serial_factory: Callable[..., Any] | None,
    parser: Callable[[str], dict[str, Any] | None],
) -> str | None:
    factory = serial_factory or _serial_module().Serial
    timeout_seconds = max(timeout_ms, 1) / 1000.0
    deadline = time.monotonic() + timeout_seconds
    with factory(port=port, baudrate=baudrate, timeout=timeout_seconds) as connection:
        connection.write((command + "\n").encode("utf-8"))
        while time.monotonic() <= deadline:
            raw = connection.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if parser(line) is not None:
                return line
    return None


def _parse_line(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        if "type" not in data and "event" in data:
            data["type"] = data["event"]
        return data
    parts = stripped.split()
    data: dict[str, Any] = {"type": parts[0]}
    for part in parts[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        data[key.strip()] = value.strip()
    return data


def _settings(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, (str, Path)):
        import yaml

        with Path(config).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    else:
        data = dict(config)
    if "pico_witness_dry_run" in data:
        return dict(data["pico_witness_dry_run"])
    return data


def _validate_command(command: str) -> None:
    if command not in ALLOWED_PICO_COMMANDS:
        raise ValueError(f"Pico dry-run command {command!r} is not allowed")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _elapsed_ms(started: float) -> int:
    return int(round((time.monotonic() - started) * 1000))


def _serial_module() -> Any:
    try:
        import serial
        import serial.tools.list_ports
    except ImportError as exc:
        raise RuntimeError(
            "pyserial is required for Pico USB serial dry-run discovery. "
            "Install it only in the environment used for manual Pico dry-run tests."
        ) from exc
    return serial
