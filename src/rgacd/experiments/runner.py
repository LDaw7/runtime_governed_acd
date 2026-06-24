"""Experiment runner for clean, degraded, and hardware-stub MVP runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.agents.heuristic import HeuristicAdaptiveAgent
from rgacd.agents.no_defence import NoDefenceAgent
from rgacd.agents.rl_stub import RiskyAutonomousStubAgent
from rgacd.agents.static_rules import StaticRuleAgent
from rgacd.analysis.metrics import compute_metrics
from rgacd.analysis.plots import plot_summary
from rgacd.analysis.summarize import summarize_logs
from rgacd.envs.actions import ActionName
from rgacd.envs.base_env import BaseEnvConfig, CyberDefenceEnv
from rgacd.envs.degraded_wrapper import DegradationConfig, DegradedSimulationWrapper
from rgacd.envs.rewards import RewardConfig
from rgacd.experiments.config import deep_merge, load_yaml, resolve_config_path
from rgacd.experiments.seeding import make_run_id
from rgacd.hardware.actuator_base import ActuatorBase
from rgacd.hardware.hil_dry_run_actuator import (
    HILDryRunActuator,
    HILDryRunActuatorConfig,
)
from rgacd.hardware.simulated_actuator import SimulatedActuator
from rgacd.hil.pico_shadow_witness import PicoShadowWitnessBridge
from rgacd.hil.pico_shadow_v2_observability import HostMonotonicShadowBridge, dry_run_safe_vote
from rgacd.logging.jsonl_logger import JSONLLogger
from rgacd.logging.schema import deterministic_timestamp
from rgacd.shield.decision import DecisionType, ShieldDecision
from rgacd.shield.shield import RuntimeShield, ShieldConfig


def build_agent(name: str, config: dict[str, Any] | None = None) -> DefenderAgent:
    normalized = name.removeprefix("shielded_")
    config = dict(config or {})
    agent_type = str(config.get("agent_type", normalized))
    if agent_type in {"ppo", "ppo_agent"}:
        from rgacd.agents.ppo_agent import PPOAgent

        checkpoint_path = config.get("checkpoint_path")
        if not checkpoint_path:
            raise ValueError(
                "PPO agent requires an agent config with checkpoint_path"
            )
        return PPOAgent(
            checkpoint_path=checkpoint_path,
            deterministic=bool(config.get("deterministic", True)),
        )
    agents: dict[str, DefenderAgent] = {
        "no_defence": NoDefenceAgent(),
        "static_rules": StaticRuleAgent(),
        "heuristic_defender": HeuristicAdaptiveAgent(),
        "heuristic": HeuristicAdaptiveAgent(),
        "risky_autonomous_stub": RiskyAutonomousStubAgent(),
        "rl_stub": RiskyAutonomousStubAgent(),
    }
    if normalized not in agents:
        raise ValueError(f"Unknown agent {name!r}; valid agents: {sorted(agents)}")
    return agents[normalized]


def build_environment(
    config_path: str | Path, reward_config: RewardConfig | None = None
) -> tuple[Any, str]:
    data = load_yaml(config_path)
    condition_name = str(data.get("name", Path(config_path).stem))
    env_cfg = BaseEnvConfig.from_dict(data.get("environment", {}))
    env_reward_cfg = reward_config or RewardConfig.from_dict(data.get("reward"))
    env = CyberDefenceEnv(env_cfg, reward_config=env_reward_cfg)
    degradation_cfg = DegradationConfig.from_dict(data.get("degradation", {}))
    if degradation_cfg.enabled:
        return DegradedSimulationWrapper(env, degradation_cfg), condition_name
    return env, condition_name


def build_shield(
    config_path: str | Path | None, overrides: dict[str, Any] | None = None
) -> RuntimeShield | None:
    if config_path is None:
        return None
    data = load_yaml(config_path)
    shield_data = data.get("shield", data)
    if overrides:
        shield_data = deep_merge(shield_data, overrides)
    cfg = ShieldConfig.from_dict(shield_data)
    if not cfg.enabled:
        return None
    return RuntimeShield(cfg)


def pass_through_decision(action: ActionName) -> ShieldDecision:
    return ShieldDecision(
        original_action=action,
        final_action=action,
        decision_type=DecisionType.ALLOW,
        reason_codes=("unshielded",),
        shield_state_after={},
    )


def build_actuator(experiment: dict[str, Any], base_dir: Path) -> ActuatorBase:
    actuator_name = str(experiment.get("actuator", "simulated"))
    if actuator_name in {"simulated", "simulated_actuator"}:
        return SimulatedActuator()
    if actuator_name == "hil_dry_run":
        if experiment.get("dry_run") is not True:
            raise ValueError("actuator=hil_dry_run requires dry_run: true")
        cfg_path = experiment.get("hil_dry_run_config", "hil_dry_run.yaml")
        cfg = HILDryRunActuatorConfig.from_yaml(
            resolve_config_path(cfg_path, base_dir=base_dir)
        )
        return HILDryRunActuator(cfg)
    raise ValueError(f"Unknown actuator {actuator_name!r}")


def build_pico_shadow_witness(
    experiment: dict[str, Any], base_dir: Path
) -> PicoShadowWitnessBridge | None:
    if not bool(experiment.get("pico_shadow_witness_enabled", False)):
        return None
    if experiment.get("dry_run") is not True:
        raise ValueError("pico_shadow_witness_enabled requires dry_run: true")
    cfg_path = experiment.get("pico_witness_config", "pico_witness_dry_run.yaml")
    data = load_yaml(resolve_config_path(cfg_path, base_dir=base_dir))
    settings = data.get("pico_witness_dry_run", data)
    settings = dict(settings)
    if bool(experiment.get("pico_shadow_witness_fault_profiles_enabled", False)):
        if experiment.get("dry_run") is not True:
            raise ValueError("Pico shadow fault profiles require dry_run: true")
        fault_config = dict(experiment.get("pico_shadow_witness_fault_profiles", {}))
        fault_config["enabled"] = True
        settings["pico_shadow_witness_fault_profiles"] = fault_config
    return PicoShadowWitnessBridge({"pico_witness_dry_run": settings})


def build_pico_shadow_v2_bridge(
    experiment: dict[str, Any], config_dir: Path
) -> HostMonotonicShadowBridge | None:
    """Build the host-monotonic shadow v2 bridge if explicitly enabled.

    Off by default and fail-closed: returns None unless the experiment sets
    ``pico_shadow_v2_enabled: true`` together with ``dry_run: true`` and a
    reviewed fixed-inventory config. No committed experiment config enables this;
    a paired/physical run remains separately gated, and the reviewed inventory
    config is intentionally absent until that review.
    """

    if not experiment.get("pico_shadow_v2_enabled"):
        return None
    if experiment.get("dry_run") is not True:
        raise ValueError("pico_shadow_v2_enabled requires dry_run: true")
    inventory_config = experiment.get("pico_shadow_v2_inventory_config")
    if not inventory_config:
        raise ValueError(
            "pico_shadow_v2_enabled requires a reviewed pico_shadow_v2_inventory_config"
        )
    inventory_data = load_yaml(Path(config_dir) / str(inventory_config))
    inventory = inventory_data.get("pico_shadow_v2_witness_inventory", inventory_data)
    if experiment.get("pico_shadow_v2_allow_device_query") is True:
        # Explicit device authorization: query real witnesses over serial.
        return HostMonotonicShadowBridge(inventory)
    # Default no-device: synthetic SAFE votes, never opens a serial device.
    return HostMonotonicShadowBridge(inventory, query_vote_fn=dry_run_safe_vote)


def run_episode(
    *,
    env: Any,
    agent: DefenderAgent,
    shield: RuntimeShield | None,
    actuator: ActuatorBase,
    pico_shadow_witness: PicoShadowWitnessBridge | None = None,
    pico_shadow_v2: HostMonotonicShadowBridge | None = None,
    logger: JSONLLogger,
    run_id: str,
    episode_id: str,
    seed: int,
    max_steps: int,
    metadata: dict[str, Any],
) -> dict[str, float | None]:
    obs, _info = env.reset(seed=seed)
    agent.reset(seed=seed)
    if shield is not None:
        shield.reset()
    pico_shadow_bridge = (
        pico_shadow_witness.with_logger(logger) if pico_shadow_witness is not None else None
    )
    pico_shadow_v2_bridge = (
        pico_shadow_v2.with_logger(logger) if pico_shadow_v2 is not None else None
    )

    total_reward = 0.0
    episode_events: list[dict[str, Any]] = []
    terminated = False
    truncated = False
    step = 0
    while step < max_steps and not (terminated or truncated):
        proposal_id = f"{run_id}:proposal:{step}"
        shield_decision_id = f"{run_id}:shield:{step}"
        state_event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="environment",
            event_type="state_observed",
            payload={"state": obs.to_dict(), "metadata": metadata},
            offset_ms=0,
        )
        episode_events.append(state_event)

        agent_decision: AgentDecision = agent.propose_action(obs)
        pending_summary = (
            env.pending_action_summary() if hasattr(env, "pending_action_summary") else {}
        )
        proposal_event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="autonomous_defender",
            event_type="action_proposed",
            payload={
                "agent": agent.name,
                "proposal_id": proposal_id,
                "action": agent_decision.action.value,
                "metadata": agent_decision.metadata,
                "state": obs.to_dict(),
            },
            offset_ms=10,
        )
        episode_events.append(proposal_event)

        if shield is not None:
            shield_metadata = {
                **agent_decision.metadata,
                **pending_summary,
                "pending_action_summary": pending_summary,
            }
            decision = shield.evaluate(agent_decision.action, obs, shield_metadata)
        else:
            decision = pass_through_decision(agent_decision.action)

        if decision.witness_quorum_requested:
            witness_payload = decision.witness_details
            votes = tuple(bool(vote) for vote in witness_payload.get("votes", []))
            if hasattr(env, "set_witness_votes"):
                env.set_witness_votes(votes)
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="witness_quorum",
                event_type="witness_queried",
                payload={
                    "action": decision.final_action.value,
                    "proposal_id": proposal_id,
                    "shield_decision_id": shield_decision_id,
                    "approved": witness_payload.get("approved", True),
                    "threshold": witness_payload.get("threshold", 0),
                    "latency_ms": witness_payload.get("latency_ms", 0),
                },
                offset_ms=18,
            )
            episode_events.append(event)
            for witness_index, vote in enumerate(votes):
                event = logger.log(
                    run_id=run_id,
                    episode_id=episode_id,
                    step=step,
                    component="witness_quorum",
                    event_type="witness_vote_received",
                    payload={
                        "witness_id": f"sim_witness_{witness_index}",
                        "vote": vote,
                        "action": decision.final_action.value,
                        "proposal_id": proposal_id,
                        "shield_decision_id": shield_decision_id,
                    },
                    offset_ms=19,
                )
                episode_events.append(event)

        if decision.human_approval_requested:
            human = decision.human_details
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="hitl",
                event_type="human_escalation_requested",
                payload={
                    "action": decision.original_action.value,
                    "proposal_id": proposal_id,
                    "shield_decision_id": shield_decision_id,
                    "mode": human.get("mode"),
                    "delay_steps": human.get("delay_steps", 0),
                },
                offset_ms=21,
            )
            episode_events.append(event)
            burden_increment = float(human.get("burden_increment", 0.0))
            if hasattr(env, "set_operator_burden"):
                env.set_operator_burden(env.state.operator_burden + burden_increment)
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="hitl",
                event_type="human_escalation_resolved",
                payload={
                    "action": decision.original_action.value,
                    "proposal_id": proposal_id,
                    "shield_decision_id": shield_decision_id,
                    "approved": human.get("approved", True),
                    "delay_steps": human.get("delay_steps", 0),
                    "reason": human.get("reason"),
                    "burden_increment": burden_increment,
                },
                offset_ms=22,
            )
            episode_events.append(event)

        shield_event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="runtime_shield" if shield is not None else "unshielded_pass_through",
            event_type="shield_evaluated",
            payload={
                "proposal_id": proposal_id,
                "shield_decision_id": shield_decision_id,
                "decision": decision.to_dict(),
            },
            offset_ms=25,
        )
        episode_events.append(shield_event)
        if "safe_mode:already_queued_coalesced" in decision.reason_codes:
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="runtime_shield",
                event_type="pending_action_coalesced",
                payload={
                    "proposal_id": proposal_id,
                    "shield_decision_id": shield_decision_id,
                    "queued_action_id": None,
                    "original_action": decision.original_action.value,
                    "final_action": decision.final_action.value,
                    "reason_code": "safe_mode:already_queued_coalesced",
                    "safe_mode_active": bool(obs.safe_mode_active),
                    "pending_queue_length_before": pending_summary.get(
                        "pending_action_count", 0
                    ),
                    "pending_queue_length_after": pending_summary.get(
                        "pending_action_count", 0
                    ),
                    "pending_safe_mode_count": pending_summary.get(
                        "pending_safe_mode_count", 0
                    ),
                },
                offset_ms=26,
            )
            episode_events.append(event)

        state_before = env.state.to_dict()
        if hasattr(actuator, "prepare_command_context"):
            actuator.prepare_command_context(
                logger=logger,
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                issued_by="experiment_runner",
                metadata={
                    "experiment": metadata.get("experiment"),
                    "condition": metadata.get("condition"),
                    "agent": metadata.get("agent"),
                    "shield_variant": metadata.get("shield_variant"),
                },
        )
        actuator_result = actuator.execute(decision.final_action, env.state)
        action_context = {
            "proposal_id": proposal_id,
            "shield_decision_id": shield_decision_id,
            "original_action": decision.original_action.value,
            "final_action": decision.final_action.value,
            "decision_type": decision.decision_type.value,
            "cancel_pending_safe_mode_on_activation": bool(
                decision.shield_state_after.get(
                    "pending_safe_mode_awareness_enabled", False
                )
            ),
        }
        next_obs, reward, terminated, truncated, info = env.step(
            decision.final_action, action_context
        )
        attacker_inference = (
            info.get("dynamics_notes", {}).get("transparent_inference_attacker")
            if isinstance(info.get("dynamics_notes"), dict)
            else None
        )
        total_reward += reward
        measured_latency_ms = (
            int(info.get("controller_latency_ms", 0))
            + int(decision.witness_details.get("latency_ms", 0) or 0)
            + int(decision.human_details.get("delay_steps", 0) or 0) * 100
        )
        action_notes = info.get("action_notes", {})
        queued_action = info.get("queued_action")
        if queued_action is not None:
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="degraded_simulation",
                event_type="action_queued",
                payload={
                    **queued_action,
                    "current_proposal_id": proposal_id,
                    "current_shield_decision_id": shield_decision_id,
                    "current_final_action": decision.final_action.value,
                },
                offset_ms=27,
            )
            episode_events.append(event)

        if pico_shadow_bridge is not None:
            shadow_observation = pico_shadow_bridge.query_shadow_witnesses(
                run_id,
                episode_id,
                step,
                decision.final_action.value,
                {
                    "experiment": metadata.get("experiment"),
                    "condition": metadata.get("condition"),
                    "agent": metadata.get("agent"),
                    "shield_variant": metadata.get("shield_variant"),
                    "dry_run": True,
                },
            )
            if shadow_observation.affects_action or not shadow_observation.action_unchanged:
                raise RuntimeError("Pico shadow witness attempted to alter final action")

        if pico_shadow_v2_bridge is not None:
            shadow_v2_observation = pico_shadow_v2_bridge.query(
                run_id,
                episode_id,
                step,
                decision.final_action.value,
                {
                    "experiment": metadata.get("experiment"),
                    "condition": metadata.get("condition"),
                    "agent": metadata.get("agent"),
                    "shield_variant": metadata.get("shield_variant"),
                    "dry_run": True,
                },
            )
            if shadow_v2_observation.affects_action or not shadow_v2_observation.action_unchanged:
                raise RuntimeError("Pico shadow v2 witness attempted to alter final action")

        execution_id = f"{run_id}:execution:{step}"
        effective_context = dict(info.get("effective_action_context") or {})
        effective_action = info.get("effective_action", decision.final_action.value)
        action_event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component=actuator.name,
            event_type="action_executed",
            payload={
                "execution_id": execution_id,
                "proposal_id": effective_context.get("proposal_id"),
                "shield_decision_id": effective_context.get("shield_decision_id"),
                "queued_action_id": effective_context.get("queued_action_id"),
                "current_proposal_id": proposal_id,
                "current_shield_decision_id": shield_decision_id,
                "action_source": effective_context.get("action_source", "current_or_queued"),
                "action": effective_action,
                "commanded_action": decision.final_action.value,
                "current_final_action": decision.final_action.value,
                "proposed_action": agent_decision.action.value,
                "action_success": bool(info.get("action_success", actuator_result.success)),
                "applied_from_queue": bool(info.get("applied_from_queue", False)),
                "effective_due_step": info.get("effective_due_step"),
                "effective_delay_steps": info.get("effective_delay_steps"),
                "canceled_pending_actions": info.get("canceled_pending_actions", []),
                "actuator": actuator_result.to_dict(),
                "false_isolation": bool(action_notes.get("false_isolation", False)),
                "state_before": state_before,
                "observation_timestamp": deterministic_timestamp(step, 0),
                "decision_timestamp": deterministic_timestamp(step, 25),
                "shield_timestamp": deterministic_timestamp(step, 25),
                "actuation_command_timestamp": deterministic_timestamp(step, 30),
                "actuation_effect_timestamp": deterministic_timestamp(step, 30 + measured_latency_ms),
                "witness_response_timestamp": deterministic_timestamp(
                    step, 18 + int(decision.witness_details.get("latency_ms", 0) or 0)
                ),
                "measured_action_latency_ms": measured_latency_ms,
            },
            offset_ms=30,
        )
        episode_events.append(action_event)

        if info.get("action_failed", False):
            failed_context = dict(info.get("failed_action_context") or effective_context)
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="degraded_simulation",
                event_type="action_failed",
                payload={
                    "execution_id": execution_id,
                    "proposal_id": failed_context.get("proposal_id"),
                    "shield_decision_id": failed_context.get("shield_decision_id"),
                    "queued_action_id": failed_context.get("queued_action_id"),
                    "failed_action": info.get("failed_action"),
                    "effective_action": info.get("effective_action"),
                },
                offset_ms=31,
            )
            episode_events.append(event)

        for cancellation in info.get("pending_action_cancellations", []):
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="degraded_simulation",
                event_type="pending_action_cancelled",
                payload={
                    "original_proposal_id": cancellation.get("proposal_id"),
                    "proposal_id": effective_context.get("proposal_id"),
                    "shield_decision_id": cancellation.get("shield_decision_id"),
                    "queued_action_id": cancellation.get("queued_action_id"),
                    "original_action": cancellation.get("action"),
                    "final_action": ActionName.NO_OP.value,
                    "reason_code": cancellation.get("reason_code"),
                    "safe_mode_active": bool(env.state.safe_mode_active),
                    "pending_queue_length_before": cancellation.get(
                        "pending_queue_length_before"
                    ),
                    "pending_queue_length_after": cancellation.get(
                        "pending_queue_length_after"
                    ),
                    "due_step": cancellation.get("due_step"),
                    "delay_steps": cancellation.get("delay_steps"),
                },
                offset_ms=33,
            )
            episode_events.append(event)

        state_after = env.state.to_dict()
        effect_status = _action_effect_status(
            action=ActionName.from_value(effective_action),
            state_before=state_before,
            state_after=state_after,
            action_success=bool(info.get("action_success", actuator_result.success)),
        )
        effect_event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="environment",
            event_type="action_effect_applied",
            payload={
                "execution_id": execution_id,
                "proposal_id": effective_context.get("proposal_id"),
                "shield_decision_id": effective_context.get("shield_decision_id"),
                "queued_action_id": effective_context.get("queued_action_id"),
                "action": effective_action,
                "effect_status": effect_status,
                "action_success": bool(info.get("action_success", actuator_result.success)),
                "applied_from_queue": bool(info.get("applied_from_queue", False)),
                "safe_mode_before": bool(state_before.get("safe_mode_active", False)),
                "safe_mode_after": bool(state_after.get("safe_mode_active", False)),
            },
            offset_ms=35,
        )
        episode_events.append(effect_event)

        if _service_changed(state_before, state_after):
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="environment",
                event_type="service_state_changed",
                payload={
                    "execution_id": execution_id,
                    "proposal_id": effective_context.get("proposal_id"),
                    "shield_decision_id": effective_context.get("shield_decision_id"),
                    "queued_action_id": effective_context.get("queued_action_id"),
                    "action": effective_action,
                    "effect_status": effect_status,
                    "before": state_before,
                    "after": state_after,
                },
                offset_ms=40,
            )
            episode_events.append(event)

        if isinstance(attacker_inference, dict):
            # The attacker event contains only its declared public observation and
            # belief. The following audit event is emitted separately for offline
            # evaluation; it is never passed back to the attacker.
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="transparent_inference_attacker",
                event_type="public_belief_evaluated",
                payload={"belief": attacker_inference},
                offset_ms=42,
            )
            episode_events.append(event)
            event = logger.log(
                run_id=run_id,
                episode_id=episode_id,
                step=step,
                component="attacker_inference_audit",
                event_type="belief_ground_truth_recorded",
                payload={
                    "audit_only_private_truth": True,
                    "actual_coverage_active": bool(
                        env.state.source_blocked
                        or env.state.current_rate_limit > 0.0
                        or env.state.safe_mode_active
                    ),
                    "actual_refresh_credits_remaining": decision.shield_state_after.get(
                        "coverage_continuity_refreshes_remaining"
                    ),
                },
                offset_ms=43,
            )
            episode_events.append(event)

        event = logger.log(
            run_id=run_id,
            episode_id=episode_id,
            step=step,
            component="environment",
            event_type="reward_computed",
            payload={
                "reward": reward,
                "reward_breakdown": info.get("reward_breakdown", {}),
            },
            offset_ms=45,
        )
        episode_events.append(event)

        obs = next_obs
        step += 1

    finished = logger.log(
        run_id=run_id,
        episode_id=episode_id,
        step=step,
        component="experiment_runner",
        event_type="episode_finished",
        payload={
            "total_reward": round(total_reward, 6),
            "terminated": terminated,
            "truncated": truncated or step >= max_steps,
            "steps": step,
            "metadata": metadata,
        },
        offset_ms=90,
    )
    episode_events.append(finished)
    summary = compute_metrics(episode_events)
    logger.log(
        run_id=run_id,
        episode_id=episode_id,
        step=step,
        component="analysis",
        event_type="metric_summary",
        payload={"metrics": summary.metrics},
        offset_ms=95,
    )
    return summary.metrics


def run_experiment(
    config_path: str | Path, output_dir: str | Path | None = None
) -> list[dict[str, float | None]]:
    config_path = Path(config_path)
    data = load_yaml(config_path)
    experiment = data.get("experiment", data)
    base_dir = config_path.parent
    output = Path(output_dir or experiment.get("output_dir", "results"))
    log_dir = output / "logs"
    seeds = [int(seed) for seed in experiment.get("seeds", [1])]
    episodes_per_seed = int(experiment.get("episodes_per_seed", 1))
    max_steps = int(experiment.get("max_steps", 60))
    agent_names = [str(agent) for agent in experiment.get("agents", ["no_defence"])]
    agent_configs = {
        str(key): value
        for key, value in dict(experiment.get("agent_configs", {})).items()
        if isinstance(value, dict)
    }
    env_paths = [
        resolve_config_path(path, base_dir=base_dir) for path in experiment.get("environments", [])
    ]
    if not env_paths:
        env_paths = [base_dir / "env_clean.yaml"]
    shield_variants = _shield_variants(experiment, base_dir)
    reward_config = _reward_config(experiment, base_dir)
    actuator = build_actuator(experiment, base_dir)
    pico_shadow_witness = build_pico_shadow_witness(experiment, base_dir)
    pico_shadow_v2 = build_pico_shadow_v2_bridge(experiment, base_dir)

    rows: list[dict[str, float | None]] = []
    for env_path in env_paths:
        for agent_name in agent_names:
            for variant in shield_variants:
                included_agents = variant.get("agents", set())
                if included_agents and agent_name not in included_agents:
                    continue
                for seed in seeds:
                    for episode_index in range(episodes_per_seed):
                        env, condition = build_environment(env_path, reward_config)
                        normalized_agent = agent_name.removeprefix("shielded_")
                        agent_config = agent_configs.get(agent_name) or agent_configs.get(
                            normalized_agent, {}
                        )
                        agent = build_agent(agent_name, agent_config)
                        shield = (
                            build_shield(variant["shield_config"], variant["shield_overrides"])
                            if variant["shield_enabled"]
                            or agent_name in variant["shielded_agents"]
                            or agent_name.startswith("shielded_")
                            else None
                        )
                        shield_status = "shielded" if shield is not None else "unshielded"
                        run_id_parts = [
                            experiment.get("name", "experiment"),
                            condition,
                            agent_name,
                        ]
                        if variant["name"] != "default":
                            run_id_parts.append(variant["name"])
                        run_id_parts.extend([shield_status, seed, episode_index])
                        run_id = make_run_id(*run_id_parts)
                        episode_id = f"episode_{episode_index:03d}"
                        log_path = log_dir / f"{run_id}.jsonl"
                        metadata = {
                            "experiment": experiment.get("name", "experiment"),
                            "condition": condition,
                            "environment": condition,
                            "environment_tier": condition,
                            "agent": agent_name,
                            "base_agent": agent_name.removeprefix("shielded_"),
                            "shielded": shield is not None,
                            "shield_enabled": shield is not None,
                            "shield_status": shield_status,
                            "shield_variant": variant["name"],
                            "eval_shield_variant": variant["name"],
                            "seed": seed,
                            "episode": episode_index,
                            "reward_version": reward_config.name,
                            "reward_config": reward_config.name,
                        }
                        for key in (
                            "training_seed",
                            "ppo_training_mode",
                            "training_shield_variant",
                            "eval_shield_variant",
                            "ppo_checkpoint",
                            "checkpoint_path",
                            "checkpoint_id",
                            "checkpoint_family",
                            "checkpoint_sha256",
                            "training_provenance",
                            "ppo_training_timesteps",
                            "ppo_retraining",
                        ):
                            value = agent_config.get(key)
                            if isinstance(value, (str, int, bool)):
                                metadata[key] = value
                        with JSONLLogger(log_path) as logger:
                            metrics = run_episode(
                                env=env,
                                agent=agent,
                                shield=shield,
                                actuator=actuator,
                                pico_shadow_witness=pico_shadow_witness,
                                pico_shadow_v2=pico_shadow_v2,
                                logger=logger,
                                run_id=run_id,
                                episode_id=episode_id,
                                seed=seed,
                                max_steps=max_steps,
                                metadata=metadata,
                            )
                        rows.append(metrics)

    metrics_csv = output / "metrics.csv"
    summarize_logs(log_dir, metrics_csv)
    plot_summary(metrics_csv, output / "plots")
    return rows


def _shield_variants(experiment: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    raw_variants = experiment.get("shield_variants")
    if raw_variants:
        variants: list[dict[str, Any]] = []
        for item in raw_variants:
            shield_path = item.get("shield_config", experiment.get("shield_config"))
            variants.append(
                {
                    "name": str(item.get("name", "variant")),
                    "shield_enabled": bool(item.get("shield_enabled", False)),
                    "shield_config": resolve_config_path(shield_path, base_dir=base_dir)
                    if shield_path
                    else None,
                    "shield_overrides": item.get("shield_overrides", {}),
                    "agents": set(str(agent) for agent in item.get("agents", [])),
                    "shielded_agents": set(str(agent) for agent in item.get("shielded_agents", [])),
                }
            )
        return variants

    shield_path = experiment.get("shield_config")
    shield_config = resolve_config_path(shield_path, base_dir=base_dir) if shield_path else None
    return [
        {
            "name": "default",
            "shield_enabled": bool(experiment.get("shield_enabled", False)),
            "shield_config": shield_config,
            "shield_overrides": experiment.get("shield_overrides", {}),
            "agents": set(str(agent) for agent in experiment.get("variant_agents", [])),
            "shielded_agents": set(str(agent) for agent in experiment.get("shielded_agents", [])),
        }
    ]


def _reward_config(experiment: dict[str, Any], base_dir: Path) -> RewardConfig:
    reward_path = experiment.get("reward_config")
    if reward_path:
        data = load_yaml(resolve_config_path(reward_path, base_dir=base_dir))
        return RewardConfig.from_dict(data)
    if isinstance(experiment.get("reward"), dict):
        return RewardConfig.from_dict(experiment["reward"])
    return RewardConfig()


def _service_changed(before: dict[str, Any], after: dict[str, Any]) -> bool:
    keys = (
        "service_health",
        "service_available",
        "service_restarting",
        "safe_mode_active",
        "source_blocked",
        "current_rate_limit",
    )
    return any(before.get(key) != after.get(key) for key in keys)


def _action_effect_status(
    *, action: ActionName, state_before: dict[str, Any], state_after: dict[str, Any], action_success: bool
) -> str:
    if not action_success:
        return "failed_no_effect"
    if action == ActionName.NO_OP:
        return "no_effect_no_op"
    if action == ActionName.SAFE_MODE:
        before = bool(state_before.get("safe_mode_active", False))
        after = bool(state_after.get("safe_mode_active", False))
        if not before and after:
            return "activated_safe_mode"
        if before and after:
            return "already_safe_mode_active"
        return "safe_mode_not_active_after_execution"
    if action == ActionName.RESTART_SERVICE:
        return "restart_started" if state_after.get("service_restarting") else "restart_not_active_after_execution"
    if action == ActionName.BLOCK_SOURCE_TEMP:
        return "source_blocked" if state_after.get("source_blocked") else "source_not_blocked_after_execution"
    if action == ActionName.RATE_LIMIT_SOURCE:
        return "rate_limit_active" if state_after.get("current_rate_limit", 0.0) > 0.0 else "rate_limit_not_active_after_execution"
    if action == ActionName.INCREASE_MONITORING:
        return "monitoring_increased"
    return "applied"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Experiment YAML config")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    rows = run_experiment(args.config, args.output_dir)
    print(f"Completed {len(rows)} episode runs")


if __name__ == "__main__":
    main()
