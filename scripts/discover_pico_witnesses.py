"""Discover Pico USB serial dry-run witnesses.

This script sends only the dry-run witness commands ID? and QUERY over serial.
It does not perform actuation and does not feed Pico votes into shield decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rgacd.hil import pico_serial
from rgacd.hil.pico_witness_logger import PicoWitnessLogger


QueryFn = Callable[..., dict[str, Any] | None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pico_witness_dry_run.yaml")
    parser.add_argument("--output-dir", default="results/hil_dry_run/pico_serial_discovery/manual_001")
    args = parser.parse_args()
    summary = run_discovery(args.config, args.output_dir)
    print(f"Wrote {summary['log_path']}")
    print(f"Wrote {Path(args.output_dir) / 'pico_discovery_summary.md'}")
    print("Pico witnesses were queried for dry-run logging only; no shield decision dependency was created.")


def run_discovery(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    query_identity_fn: QueryFn | None = None,
    query_vote_fn: QueryFn | None = None,
) -> dict[str, Any]:
    settings = _load_settings(config_path)
    _validate_settings(settings)
    query_identity_fn = query_identity_fn or pico_serial.query_identity
    query_vote_fn = query_vote_fn or pico_serial.query_vote

    target = Path(output_dir)
    logs_dir = target / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "pico_discovery.jsonl"
    run_id = "pico_discovery_manual"
    identity_received = 0
    identity_timeouts = 0
    vote_received = 0
    vote_timeouts = 0
    safe_count = 0
    unsafe_count = 0
    discovered: list[dict[str, Any]] = []

    expected_roles = list(settings.get("expected_witnesses", []))
    with PicoWitnessLogger(log_path, run_id=run_id) as logger:
        logger.log(
            "pico_discovery_started",
            step=0,
            payload={
                "expected_witnesses": expected_roles,
                "timeout_ms": int(settings.get("timeout_ms", 1000)),
                "id_command": settings.get("id_command", "ID?"),
                "query_command": settings.get("query_command", "QUERY"),
                "dry_run": True,
            },
        )
        step = 1
        for role in expected_roles:
            port_info = settings.get("ports", {}).get(role, {})
            port = str(port_info.get("path", ""))
            expected_node_id = port_info.get("node_id")
            logger.log(
                "pico_port_seen",
                step=step,
                payload={
                    "port": port,
                    "role": role,
                    "expected_node_id": expected_node_id,
                    "dry_run": True,
                },
            )
            identity, identity_latency = _timed_query(
                query_identity_fn,
                port,
                command=str(settings.get("id_command", "ID?")),
                timeout_ms=int(settings.get("timeout_ms", 1000)),
                baudrate=int(settings.get("baudrate", 115200)),
            )
            if identity is None:
                identity_timeouts += 1
                logger.log(
                    "pico_identity_timeout",
                    step=step,
                    payload={
                        "port": port,
                        "role": role,
                        "expected_node_id": expected_node_id,
                        "latency_ms": identity_latency,
                        "dry_run": True,
                    },
                )
            else:
                identity_received += 1
                discovered.append(identity)
                logger.log(
                    "pico_identity_received",
                    step=step,
                    payload={
                        "port": port,
                        "node_id": identity.get("node_id"),
                        "role": identity.get("role", role),
                        "expected_role": role,
                        "expected_node_id": expected_node_id,
                        "raw_line": identity.get("raw_line"),
                        "latency_ms": identity.get("latency_ms", identity_latency),
                        "dry_run": identity.get("dry_run", True),
                        "metadata": identity.get("metadata", {}),
                    },
                )

            query_id = f"{run_id}-{role}-{step:03d}"
            logger.log(
                "pico_query_sent",
                step=step,
                payload={
                    "query_id": query_id,
                    "port": port,
                    "role": role,
                    "node_id": identity.get("node_id") if identity else expected_node_id,
                    "command": settings.get("query_command", "QUERY"),
                    "dry_run": True,
                },
            )
            vote, vote_latency = _timed_query(
                query_vote_fn,
                port,
                command=str(settings.get("query_command", "QUERY")),
                timeout_ms=int(settings.get("timeout_ms", 1000)),
                baudrate=int(settings.get("baudrate", 115200)),
            )
            if vote is None:
                vote_timeouts += 1
                logger.log(
                    "pico_vote_timeout",
                    step=step,
                    payload={
                        "query_id": query_id,
                        "port": port,
                        "role": role,
                        "node_id": identity.get("node_id") if identity else expected_node_id,
                        "latency_ms": vote_latency,
                        "dry_run": True,
                    },
                )
            else:
                vote_received += 1
                if vote.get("status") == "SAFE":
                    safe_count += 1
                if vote.get("status") == "UNSAFE":
                    unsafe_count += 1
                logger.log(
                    "pico_vote_received",
                    step=step,
                    payload={
                        "query_id": query_id,
                        "port": port,
                        "node_id": vote.get("node_id"),
                        "role": vote.get("role", role),
                        "status": vote.get("status"),
                        "safe": vote.get("safe"),
                        "raw_line": vote.get("raw_line"),
                        "latency_ms": vote.get("latency_ms", vote_latency),
                        "dry_run": vote.get("dry_run", True),
                        "metadata": vote.get("metadata", {}),
                    },
                )
            step += 1
        logger.log(
            "pico_discovery_completed",
            step=step,
            payload={
                "expected_count": len(expected_roles),
                "identity_received": identity_received,
                "identity_timeouts": identity_timeouts,
                "vote_received": vote_received,
                "vote_timeouts": vote_timeouts,
                "safe_count": safe_count,
                "unsafe_count": unsafe_count,
                "dry_run": True,
            },
        )
        logger.log_episode_finished(step + 1)

    summary = {
        "dry_run_only": True,
        "no_real_actuation": True,
        "shield_decision_dependency": False,
        "expected_count": len(expected_roles),
        "identity_received": identity_received,
        "identity_timeouts": identity_timeouts,
        "vote_received": vote_received,
        "vote_timeouts": vote_timeouts,
        "safe_count": safe_count,
        "unsafe_count": unsafe_count,
        "discovered_witnesses": discovered,
        "log_path": str(log_path),
        "output_dir": str(target),
    }
    _write_summary(target, summary, "pico_discovery_summary")
    return summary


def _timed_query(query_fn: QueryFn, port: str, **kwargs: Any) -> tuple[dict[str, Any] | None, int]:
    started = time.monotonic()
    try:
        result = query_fn(port, **kwargs)
    except RuntimeError:
        raise
    except Exception as exc:
        result = {"parse_error": str(exc)}
    latency_ms = int(round((time.monotonic() - started) * 1000))
    if result and "parse_error" in result:
        return None, latency_ms
    return result, int(result.get("latency_ms", latency_ms)) if result else latency_ms


def _load_settings(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return dict(data.get("pico_witness_dry_run", data))


def _validate_settings(settings: dict[str, Any]) -> None:
    if settings.get("dry_run") is not True:
        raise RuntimeError("Pico witness dry-run requires dry_run=true")
    if settings.get("require_dry_run_votes") is not True:
        raise RuntimeError("Pico witness dry-run requires require_dry_run_votes=true")
    if settings.get("query_command") not in pico_serial.ALLOWED_PICO_COMMANDS:
        raise RuntimeError("Configured Pico query command is not allowed")
    if settings.get("id_command") not in pico_serial.ALLOWED_PICO_COMMANDS:
        raise RuntimeError("Configured Pico ID command is not allowed")


def _write_summary(output_dir: Path, summary: dict[str, Any], basename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{basename}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    lines = [
        "# Pico Witness Discovery Summary",
        "",
        "USB serial Pico witnesses were queried for dry-run logging only.",
        "",
        f"Dry-run only: {summary['dry_run_only']}",
        f"No real actuation: {summary['no_real_actuation']}",
        f"Shield decision dependency: {summary['shield_decision_dependency']}",
        f"Expected witnesses: {summary['expected_count']}",
        f"Identity received: {summary['identity_received']}",
        f"Identity timeouts: {summary['identity_timeouts']}",
        f"Votes received: {summary['vote_received']}",
        f"Vote timeouts: {summary['vote_timeouts']}",
        f"SAFE votes: {summary['safe_count']}",
        f"UNSAFE votes: {summary['unsafe_count']}",
        f"Log path: `{summary['log_path']}`",
        "",
    ]
    (output_dir / f"{basename}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
