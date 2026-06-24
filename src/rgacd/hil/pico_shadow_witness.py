"""Pico USB serial shadow witness bridge for dry-run experiments.

This module queries Pico witnesses during experiment execution and logs the
observations. It never changes shield decisions, final actions, or simulator
state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from rgacd.experiments.config import load_yaml
from rgacd.hil import pico_serial
from rgacd.logging.jsonl_logger import JSONLLogger


CORE_ROLES: tuple[str, ...] = ("heartbeat", "service_health", "action_rate")


@dataclass(frozen=True, slots=True)
class PicoShadowVote:
    role: str
    node_id: str
    port: str
    status: str | None
    safe: bool | None
    latency_ms: int | None
    timed_out: bool = False
    parse_ok: bool = True
    fault_profile: str = "none"
    raw_line: str | None = None


@dataclass(frozen=True, slots=True)
class PicoShadowObservation:
    witness_count: int
    votes_received: int
    timeouts: int
    parse_failures: int
    safe_count: int
    unsafe_count: int
    quorum_2_of_3_core_pass: bool
    quorum_3_of_4_pass: bool
    per_witness_latency: dict[str, int | None]
    dry_run: bool = True
    shadow_only: bool = True
    affects_action: bool = False
    action_unchanged: bool = True
    votes: tuple[PicoShadowVote, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "witness_count": self.witness_count,
            "votes_received": self.votes_received,
            "timeouts": self.timeouts,
            "parse_failures": self.parse_failures,
            "safe_count": self.safe_count,
            "unsafe_count": self.unsafe_count,
            "quorum_2_of_3_core_pass": self.quorum_2_of_3_core_pass,
            "quorum_3_of_4_pass": self.quorum_3_of_4_pass,
            "per_witness_latency": dict(self.per_witness_latency),
            "dry_run": self.dry_run,
            "shadow_only": self.shadow_only,
            "affects_action": self.affects_action,
            "action_unchanged": self.action_unchanged,
            "votes": [
                {
                    "role": vote.role,
                    "node_id": vote.node_id,
                    "port": vote.port,
                    "status": vote.status,
                    "safe": vote.safe,
                    "latency_ms": vote.latency_ms,
                    "timed_out": vote.timed_out,
                    "parse_ok": vote.parse_ok,
                    "fault_profile": vote.fault_profile,
                    "raw_line": vote.raw_line,
                }
                for vote in self.votes
            ],
        }


class PicoShadowWitnessBridge:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        logger: JSONLLogger | None = None,
        query_vote_fn: Callable[..., dict[str, Any] | None] | None = None,
    ) -> None:
        self.settings = _settings(config)
        _validate_settings(self.settings)
        self.logger = logger
        self.query_vote_fn = query_vote_fn or pico_serial.query_vote
        self.fault_profiles = _fault_settings(self.settings)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        logger: JSONLLogger | None = None,
        query_vote_fn: Callable[..., dict[str, Any] | None] | None = None,
    ) -> "PicoShadowWitnessBridge":
        return cls(load_yaml(path), logger=logger, query_vote_fn=query_vote_fn)

    def with_logger(self, logger: JSONLLogger) -> "PicoShadowWitnessBridge":
        return PicoShadowWitnessBridge(
            self.settings,
            logger=logger,
            query_vote_fn=self.query_vote_fn,
        )

    def query_shadow_witnesses(
        self,
        run_id: str,
        episode_id: str,
        step: int,
        action: str,
        metadata: dict[str, Any] | None = None,
    ) -> PicoShadowObservation:
        metadata = dict(metadata or {})
        if self.settings.get("dry_run") is not True:
            raise RuntimeError("Pico shadow witness bridge requires dry_run=true")
        if metadata.get("dry_run") is False:
            raise RuntimeError("Pico shadow witness metadata cannot set dry_run=false")

        expected_roles = tuple(str(role) for role in self.settings.get("expected_witnesses", ()))
        ports = dict(self.settings.get("ports", {}))
        shadow_query_id = f"{run_id}:pico_shadow:{step}"
        self._log(
            run_id,
            episode_id,
            step,
            "pico_shadow_query_started",
            {
                "shadow_query_id": shadow_query_id,
                "action": action,
                "port": "aggregate",
                "node_id": "",
                "role": "aggregate",
                "status": "STARTED",
                "latency_ms": 0,
                "expected_witnesses": list(expected_roles),
                "metadata": _safe_metadata(metadata),
            },
            offset_ms=28,
        )

        votes: list[PicoShadowVote] = []
        for role in expected_roles:
            port_info = dict(ports.get(role, {}))
            port = str(port_info.get("path", ""))
            node_id = str(port_info.get("node_id", ""))
            vote = self._query_role_vote(role, port, node_id, step)
            if vote is None:
                item = PicoShadowVote(
                    role=role,
                    node_id=node_id,
                    port=port,
                    status=None,
                    safe=None,
                    latency_ms=None,
                    timed_out=True,
                    fault_profile=self._profile_name(role),
                )
                votes.append(item)
                self._log(
                    run_id,
                    episode_id,
                    step,
                    "pico_shadow_vote_timeout",
                    {
                        "shadow_query_id": shadow_query_id,
                        "action": action,
                        "port": port,
                        "node_id": node_id,
                        "role": role,
                        "status": "TIMEOUT",
                        "latency_ms": None,
                        "parse_ok": True,
                        "fault_profile": item.fault_profile,
                    },
                    offset_ms=29,
                )
                continue
            status = str(vote.get("status", "")).upper()
            parse_ok = bool(vote.get("parse_ok", status in {"SAFE", "UNSAFE"}))
            item = PicoShadowVote(
                role=str(vote.get("role", role)),
                node_id=str(vote.get("node_id", node_id)),
                port=port,
                status=status,
                safe=bool(vote.get("safe", status == "SAFE")) if parse_ok else None,
                latency_ms=int(vote.get("latency_ms", 0)),
                timed_out=False,
                parse_ok=parse_ok,
                fault_profile=str(vote.get("fault_profile", self._profile_name(role))),
                raw_line=vote.get("raw_line"),
            )
            votes.append(item)
            self._log(
                run_id,
                episode_id,
                step,
                "pico_shadow_vote_received",
                {
                    "shadow_query_id": shadow_query_id,
                    "action": action,
                    "port": item.port,
                    "node_id": item.node_id,
                    "role": item.role,
                    "status": item.status,
                    "safe": item.safe,
                    "latency_ms": item.latency_ms,
                    "parse_ok": item.parse_ok,
                    "fault_profile": item.fault_profile,
                    "raw_line": item.raw_line,
                    "dry_run": bool(vote.get("dry_run", True)),
                },
                offset_ms=29,
            )

        observation = _compute_observation(expected_roles, votes)
        quorum_payload = {
            **observation.to_dict(),
            "shadow_query_id": shadow_query_id,
            "action": action,
            "port": "aggregate",
            "node_id": "",
            "role": "aggregate",
            "status": "COMPUTED",
            "latency_ms": _total_latency(observation),
            "final_action_changed": False,
        }
        self._log(
            run_id,
            episode_id,
            step,
            "pico_shadow_quorum_computed",
            quorum_payload,
            offset_ms=29,
        )
        self._log(
            run_id,
            episode_id,
            step,
            "pico_shadow_query_completed",
            {
                **quorum_payload,
                "status": "COMPLETED",
            },
            offset_ms=29,
        )
        if observation.affects_action or not observation.action_unchanged:
            raise RuntimeError("Pico shadow witness attempted to affect action")
        return observation

    def _query_role_vote(
        self, role: str, port: str, node_id: str, step: int
    ) -> dict[str, Any] | None:
        if self.fault_profiles.get("enabled"):
            return _fault_vote(
                role=role,
                port=port,
                node_id=node_id,
                step=step,
                fault_settings=self.fault_profiles,
                base_vote_fn=self._query_physical_vote if self.fault_profiles.get("query_physical_before_fault") else None,
            )
        return self._query_physical_vote(port)

    def _query_physical_vote(self, port: str) -> dict[str, Any] | None:
        return self.query_vote_fn(
            port,
            command=str(self.settings.get("query_command", "QUERY")),
            timeout_ms=int(self.settings.get("timeout_ms", 1000)),
            baudrate=int(self.settings.get("baudrate", 115200)),
        )

    def _profile_name(self, role: str) -> str:
        if not self.fault_profiles.get("enabled"):
            return "none"
        profiles = dict(self.fault_profiles.get("profiles", {}))
        role_profile = dict(profiles.get(role, {}))
        return str(role_profile.get("profile", self.fault_profiles.get("default_profile", "normal_safe")))

    def _log(
        self,
        run_id: str,
        episode_id: str,
        step: int,
        event_type: str,
        payload: dict[str, Any],
        *,
        offset_ms: int,
    ) -> None:
        if self.logger is None:
            return
        final_payload = {
            "run_id": run_id,
            "episode_id": episode_id,
            "step": step,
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
            component="pico_shadow_witness",
            event_type=event_type,
            payload=final_payload,
            offset_ms=offset_ms,
        )


def query_shadow_witnesses(
    run_id: str,
    episode_id: str,
    step: int,
    action: str,
    metadata: dict[str, Any] | None = None,
    *,
    config: dict[str, Any],
    logger: JSONLLogger | None = None,
    query_vote_fn: Callable[..., dict[str, Any] | None] | None = None,
) -> PicoShadowObservation:
    bridge = PicoShadowWitnessBridge(config, logger=logger, query_vote_fn=query_vote_fn)
    return bridge.query_shadow_witnesses(run_id, episode_id, step, action, metadata)


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    if "pico_witness_dry_run" in config:
        return dict(config["pico_witness_dry_run"])
    return dict(config)


def _fault_settings(settings: dict[str, Any]) -> dict[str, Any]:
    raw = settings.get("pico_shadow_witness_fault_profiles") or settings.get("fault_profiles") or {}
    if not isinstance(raw, dict):
        return {"enabled": False}
    result = dict(raw)
    result["enabled"] = bool(result.get("enabled", False))
    return result


def _validate_settings(settings: dict[str, Any]) -> None:
    if settings.get("dry_run") is not True:
        raise RuntimeError("Pico shadow witness requires dry_run=true")
    if settings.get("require_dry_run_votes") is not True:
        raise RuntimeError("Pico shadow witness requires require_dry_run_votes=true")
    command = settings.get("query_command", "QUERY")
    if command not in pico_serial.ALLOWED_PICO_COMMANDS:
        raise RuntimeError("Configured Pico shadow query command is not allowed")
    faults = _fault_settings(settings)
    if faults.get("enabled") and settings.get("dry_run") is not True:
        raise RuntimeError("Pico shadow witness fault profiles require dry_run=true")


def _compute_observation(
    expected_roles: tuple[str, ...], votes: list[PicoShadowVote]
) -> PicoShadowObservation:
    received = [vote for vote in votes if not vote.timed_out]
    parse_failures = sum(1 for vote in received if not vote.parse_ok)
    safe_count = sum(1 for vote in received if vote.parse_ok and vote.status == "SAFE")
    unsafe_count = sum(1 for vote in received if vote.parse_ok and vote.status == "UNSAFE")
    core_safe = sum(
        1
        for vote in received
        if vote.parse_ok and vote.role in CORE_ROLES and vote.status == "SAFE"
    )
    latencies = {vote.role: vote.latency_ms for vote in votes}
    return PicoShadowObservation(
        witness_count=len(expected_roles),
        votes_received=len(received),
        timeouts=sum(1 for vote in votes if vote.timed_out),
        parse_failures=parse_failures,
        safe_count=safe_count,
        unsafe_count=unsafe_count,
        quorum_2_of_3_core_pass=core_safe >= 2,
        quorum_3_of_4_pass=safe_count >= 3,
        per_witness_latency=latencies,
        votes=tuple(votes),
    )


def _total_latency(observation: PicoShadowObservation) -> int:
    return sum(
        int(value)
        for value in observation.per_witness_latency.values()
        if isinstance(value, int)
    )


def _safe_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    forbidden = {"shield_decision_id", "shield_dependency", "affects_shield"}
    return {key: value for key, value in metadata.items() if key not in forbidden}


def _fault_vote(
    *,
    role: str,
    port: str,
    node_id: str,
    step: int,
    fault_settings: dict[str, Any],
    base_vote_fn: Callable[[str], dict[str, Any] | None] | None,
) -> dict[str, Any] | None:
    profiles = dict(fault_settings.get("profiles", {}))
    profile = dict(profiles.get(role, {}))
    profile_name = str(profile.get("profile", fault_settings.get("default_profile", "normal_safe")))
    if profile_name == "timeout":
        if _matches_interval(step, profile):
            return None
        return _safe_vote(role, port, node_id, profile, "timeout_fallback_safe")
    if profile_name == "malformed":
        return _malformed_vote(role, port, node_id, profile)
    if profile_name == "dry_run_false_violation":
        return _safe_vote(role, port, node_id, profile, profile_name, dry_run=False)
    if profile_name == "scripted_unsafe":
        if _matches_step_or_interval(step, profile):
            return _status_vote(role, port, node_id, "UNSAFE", profile, profile_name)
        return _status_vote(role, port, node_id, "SAFE", profile, profile_name)
    if profile_name == "flapping":
        malformed_interval = int(profile.get("malformed_interval", 0) or 0)
        if malformed_interval > 0 and step > 0 and step % malformed_interval == 0:
            return _malformed_vote(role, port, node_id, {**profile, "profile": "malformed"})
        start_status = str(profile.get("start_status", "SAFE")).upper()
        alternate_status = "UNSAFE" if start_status == "SAFE" else "SAFE"
        status = start_status if step % 2 == 0 else alternate_status
        return _status_vote(role, port, node_id, status, profile, profile_name)
    if profile_name == "delayed":
        status = str(profile.get("status", "SAFE")).upper()
        return _status_vote(role, port, node_id, status, profile, profile_name)

    if base_vote_fn is not None and bool(fault_settings.get("query_physical_before_fault", False)):
        base = base_vote_fn(port)
        if base is not None:
            result = dict(base)
            result["fault_profile"] = profile_name
            return result
    return _safe_vote(role, port, node_id, profile, profile_name)


def _matches_step_or_interval(step: int, profile: dict[str, Any]) -> bool:
    steps = {int(value) for value in profile.get("unsafe_steps", [])}
    if step in steps:
        return True
    if int(profile.get("interval", 0) or 0) <= 0:
        return False
    return _matches_interval(step, profile)


def _matches_interval(step: int, profile: dict[str, Any]) -> bool:
    interval = int(profile.get("interval", 0) or 0)
    if interval <= 0:
        return True
    offset = int(profile.get("offset", 0) or 0)
    return step >= offset and (step - offset) % interval == 0


def _safe_vote(
    role: str,
    port: str,
    node_id: str,
    profile: dict[str, Any],
    fault_profile: str,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    return _status_vote(role, port, node_id, "SAFE", profile, fault_profile, dry_run=dry_run)


def _status_vote(
    role: str,
    port: str,
    node_id: str,
    status: str,
    profile: dict[str, Any],
    fault_profile: str,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    status = status.upper()
    latency_ms = int(profile.get(f"{status.lower()}_latency_ms", profile.get("latency_ms", 12)))
    return {
        "node_id": node_id or f"pico_{role}_01",
        "role": role,
        "status": status,
        "safe": status == "SAFE",
        "dry_run": dry_run,
        "raw_line": (
            f"VOTE node={node_id or f'pico_{role}_01'} role={role} "
            f"status={status} dry_run={str(dry_run).lower()} fault_profile={fault_profile}"
        ),
        "latency_ms": latency_ms,
        "parse_ok": True,
        "fault_profile": fault_profile,
    }


def _malformed_vote(
    role: str, port: str, node_id: str, profile: dict[str, Any]
) -> dict[str, Any]:
    latency_ms = int(profile.get("latency_ms", 12))
    return {
        "node_id": node_id or f"pico_{role}_01",
        "role": role,
        "status": "MALFORMED",
        "safe": None,
        "dry_run": True,
        "raw_line": str(profile.get("raw_line", "MALFORMED witness response")),
        "latency_ms": latency_ms,
        "parse_ok": False,
        "fault_profile": "malformed",
    }
