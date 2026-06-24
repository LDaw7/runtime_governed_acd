"""Stable-Baselines3 PPO policy adapter.

This module keeps PPO behind the existing DefenderAgent interface. PPO is a
policy-evaluation extension only; it does not change the action space, shield
logic, simulator dynamics, or reward interpretation.
"""

from __future__ import annotations

from importlib import import_module, util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rgacd.agents.base import AgentDecision, DefenderAgent
from rgacd.envs.actions import ActionName
from rgacd.envs.state import DefenceState


PPOClassLoader = Callable[[], Any]


def stable_baselines3_available() -> bool:
    """Return whether Stable-Baselines3 is importable in this environment."""

    return util.find_spec("stable_baselines3") is not None


def _load_ppo_class() -> Any:
    if not stable_baselines3_available():
        raise RuntimeError(
            "Stable-Baselines3 is required for PPOAgent but is not installed. "
            "Install the optional RL dependencies, for example `python -m pip install -e .[rl]`."
        )
    module = import_module("stable_baselines3")
    return module.PPO


class PPOAgent(DefenderAgent):
    """Adapter for a trained Stable-Baselines3 PPO checkpoint."""

    name = "ppo_agent"

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        deterministic: bool = True,
        model_loader: PPOClassLoader | None = None,
    ) -> None:
        self.checkpoint_path = _resolve_checkpoint(checkpoint_path)
        self.deterministic = bool(deterministic)
        loader = model_loader or _load_ppo_class
        try:
            ppo_class = loader()
        except RuntimeError:
            raise
        except Exception as exc:  # pragma: no cover - defensive import guard.
            raise RuntimeError(
                "Stable-Baselines3 PPO could not be loaded for PPOAgent."
            ) from exc
        self._model = ppo_class.load(str(self.checkpoint_path), device="cpu")
        self._last_seed: int | None = None

    def reset(self, seed: int | None = None) -> None:
        self._last_seed = seed

    def propose_action(self, state: DefenceState) -> AgentDecision:
        observation = np.asarray(state.to_vector(), dtype=np.float32)
        action_index, _state = self._model.predict(
            observation, deterministic=self.deterministic
        )
        index = int(np.asarray(action_index).item())
        actions = tuple(ActionName)
        if index < 0 or index >= len(actions):
            raise ValueError(f"PPO model emitted invalid action index {index}")
        action = actions[index]
        return AgentDecision(
            action=action,
            metadata={
                "policy": "stable_baselines3_ppo",
                "checkpoint_path": str(self.checkpoint_path),
                "deterministic": self.deterministic,
                "action_index": index,
                "training_seed": self._last_seed,
                "warning": "ppo_policy_probability_not_used_as_calibrated_confidence",
            },
        )


def _resolve_checkpoint(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if candidate.suffix != ".zip":
        zipped = candidate.with_suffix(".zip")
        if zipped.exists():
            return zipped
    raise FileNotFoundError(
        f"PPO checkpoint not found at {candidate}. Train or copy a checkpoint before evaluation."
    )
