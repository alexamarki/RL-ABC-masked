"""Gymnasium adapter using the original ACCElegantEnvironment.

The wrapper exposes normalized [-1,1] policy actions (critical for PPO's
continuous Gaussian) and appends the current 4-bit magnet mask to observations.
The original RL-ABC environment still receives correctly scaled *physical*
actions in the original four-channel order.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .Agents.masking_common import ACTION_DIM, validate_mask


class MaskedBeamlineEnv(gym.Wrapper):
    """Provide normalized masked actions and state-dependent mask observations.

    Observation: [existing RL-ABC observation, K1, HKICK, VKICK, FSE mask].
    Action: four [-1, 1] values; inactive values are forced to exactly zero.

    The additional mask is included in replay/rollout observations so it is
    available during minibatch updates when the live environment has advanced.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if not isinstance(env.action_space, spaces.Box) or env.action_space.shape != (ACTION_DIM,):
            raise ValueError("RL-ABC requires a Box(4,) action space [K1, HKICK, VKICK, FSE]")
        if not isinstance(env.observation_space, spaces.Box) or len(env.observation_space.shape) != 1:
            raise ValueError("RL-ABC requires a flat Box observation space")

        self._physical_low = np.asarray(env.action_space.low, dtype=np.float32).copy()
        self._physical_high = np.asarray(env.action_space.high, dtype=np.float32).copy()
        self._center = (self._physical_low + self._physical_high) / 2.0
        self._half_range = (self._physical_high - self._physical_low) / 2.0
        if (self._half_range <= 0).any():
            raise ValueError("All physical action ranges must be strictly positive")
        if not np.allclose(self._center, 0.0):
            raise ValueError("Masked policy assumes symmetric RL-ABC physical action bounds")

        # SB3 now learns in normalized action coordinates, unlike the native
        # environment's physical K1/kick coordinates.
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.concatenate([env.observation_space.low, np.zeros(ACTION_DIM)]).astype(np.float32),
            high=np.concatenate([env.observation_space.high, np.ones(ACTION_DIM)]).astype(np.float32),
            dtype=np.float32,
        )
        self._current_mask = np.zeros(ACTION_DIM, dtype=np.float32)

    @property
    def eval_mode(self):
        """Forward the upstream evaluation logging flag to the real environment."""
        return self.env.unwrapped.eval_mode

    @eval_mode.setter
    def eval_mode(self, value):
        self.env.unwrapped.eval_mode = bool(value)

    def _mask_at_current_element(self) -> np.ndarray:
        """Ask the unmodified environment's occurrence-aware magnet registry."""
        original = self.env.unwrapped
        if getattr(original, "done", False):
            return np.zeros(ACTION_DIM, dtype=np.float32)
        count, _ = original._check_number_of_variables_to_be_set_at_this_iteration()
        return validate_mask(original._get_returned_action_mask(count, offset=0))

    def _append_mask(self, observation: Any, mask: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [np.asarray(observation, dtype=np.float32).reshape(-1), mask]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._current_mask = self._mask_at_current_element()
        info = dict(info)
        info["action_mask"] = self._current_mask.copy()
        return self._append_mask(obs, self._current_mask), info

    def step(self, action):
        candidate = np.asarray(action, dtype=np.float32).reshape(-1)
        if candidate.shape != (ACTION_DIM,):
            raise ValueError(f"Expected four policy actions, got {candidate.shape}")

        mask = self._current_mask.copy()
        # Invalid components are zero in normalized and physical coordinates.
        normalized = np.clip(candidate, -1.0, 1.0) * mask
        physical = self._center + self._half_range * normalized
        physical *= mask
        next_obs, reward, terminated, truncated, info = self.env.step(physical)

        next_mask = (np.zeros(ACTION_DIM, dtype=np.float32) if terminated or truncated
                     else self._mask_at_current_element())
        self._current_mask = next_mask

        info = dict(info)
        info["policy_action_mask"] = mask
        info["applied_normalized_action"] = normalized.copy()
        info["applied_physical_action"] = physical.copy()
        info["next_policy_action_mask"] = next_mask.copy()
        if not np.all(physical[mask == 0.0] == 0.0):
            raise AssertionError("Mask safety invariant violated")
        return self._append_mask(next_obs, next_mask), reward, terminated, truncated, info
