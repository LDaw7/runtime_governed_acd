"""Gymnasium-compatible wrapper for PPO training.

The wrapper exposes the existing synthetic simulator as a discrete-action
environment. Reward is provided for training only; analysis should continue to
use independent metrics from JSONL evaluation logs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from rgacd.envs.actions import ActionName
from rgacd.envs.rewards import RewardConfig
from rgacd.experiments.runner import build_environment, build_shield
from rgacd.shield.decision import DecisionType, ShieldDecision
from rgacd.shield.shield import RuntimeShield

try:  # pragma: no cover - exercised when optional dependency is present.
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover - fallback keeps non-RL tests importable.
    class _FallbackEnv:
        metadata: dict[str, Any] = {}

    class _Discrete:
        def __init__(self, n: int) -> None:
            self.n = int(n)
            self.shape = ()

    class _Box:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype: Any) -> None:
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    gym = SimpleNamespace(Env=_FallbackEnv)
    spaces = SimpleNamespace(Discrete=_Discrete, Box=_Box)


class CyberDefenceGymWrapper(gym.Env):
    """Adapt a clean or degraded rgacd environment to Gymnasium."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env: Any,
        *,
        max_steps: int | None = None,
        shield: RuntimeShield | None = None,
        shield_variant: str = "no_shield",
    ) -> None:
        self.env = env
        self.max_steps = max_steps
        self.shield = shield
        self.shield_variant = shield_variant
        self.action_names = tuple(ActionName)
        self.action_space = spaces.Discrete(len(self.action_names))
        shape = tuple(getattr(env, "observation_space_shape", (22,)))
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=shape,
            dtype=np.float32,
        )
        self._steps = 0
        self._last_observation: Any | None = None

    @classmethod
    def from_config_path(
        cls,
        config_path: str | Path,
        *,
        max_steps: int | None = None,
        reward_config: RewardConfig | None = None,
        shield_config: str | Path | None = None,
        shield_variant: str = "no_shield",
    ) -> "CyberDefenceGymWrapper":
        env, _condition = build_environment(config_path, reward_config=reward_config)
        shield = build_shield(shield_config) if shield_config is not None else None
        return cls(
            env,
            max_steps=max_steps,
            shield=shield,
            shield_variant=shield_variant if shield is not None else "no_shield",
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        self._steps = 0
        state, info = self.env.reset(seed=seed)
        if self.shield is not None:
            self.shield.reset()
        self._last_observation = state
        return self._obs(state), dict(info)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_index = int(action)
        if action_index < 0 or action_index >= len(self.action_names):
            raise ValueError(f"Invalid PPO action index {action_index}")
        proposed_action = self.action_names[action_index]
        observed_state = self._last_observation if self._last_observation is not None else self.env.state
        pending_summary = (
            self.env.pending_action_summary()
            if hasattr(self.env, "pending_action_summary")
            else {}
        )
        proposal_id = f"ppo_training:proposal:{self._steps}"
        shield_decision_id = f"ppo_training:shield:{self._steps}"
        if self.shield is not None:
            decision = self.shield.evaluate(
                proposed_action,
                observed_state,
                {
                    **pending_summary,
                    "pending_action_summary": pending_summary,
                    "training_mode": "shield_in_loop",
                },
            )
        else:
            decision = _pass_through_decision(proposed_action)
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
            "ppo_training_shield_variant": self.shield_variant,
        }
        state, reward, terminated, truncated, info = self.env.step(
            decision.final_action, action_context
        )
        self._steps += 1
        if self.max_steps is not None and self._steps >= self.max_steps and not terminated:
            truncated = True
        info = dict(info)
        info["action_name"] = decision.final_action.value
        info["proposed_action_name"] = proposed_action.value
        info["final_action_name"] = decision.final_action.value
        info["shield_variant"] = self.shield_variant
        info["shield_in_loop"] = self.shield is not None
        info["shield_decision"] = decision.to_dict()
        info["reward_is_training_only"] = True
        self._last_observation = state
        return self._obs(state), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None

    @staticmethod
    def _obs(state: Any) -> np.ndarray:
        return np.asarray(state.to_vector(), dtype=np.float32)


def _pass_through_decision(action: ActionName) -> ShieldDecision:
    return ShieldDecision(
        original_action=action,
        final_action=action,
        decision_type=DecisionType.ALLOW,
        reason_codes=("unshielded_training",),
        shield_state_after={},
    )
