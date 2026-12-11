"""Small masking utilities shared by the training and policy components.

All algorithms use the fixed RL-ABC action-channel order:
    [K1, HKICK, VKICK, FSE]

The four mask bits are the last four components of every wrapped observation.
This is important: an off-policy replay buffer must retain the *historical*
mask used when the transition was generated, not the environment's current mask.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_CHANNELS = ("K1", "HKICK", "VKICK", "FSE")
ACTION_DIM = len(ACTION_CHANNELS)


def validate_mask(mask: Any) -> np.ndarray:
    """Validate an RL-ABC mask and return it as a float32 0/1 vector."""
    arr = np.asarray(mask, dtype=np.float32).reshape(-1)
    if arr.shape != (ACTION_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected a finite {ACTION_DIM}-dimensional action mask, got {arr}")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError(f"Action mask must have binary elements, got {arr}")
    return arr


def mask_from_obs_numpy(obs: np.ndarray) -> np.ndarray:
    """Read masks from one observation or a batch of observations."""
    arr = np.asarray(obs)
    if arr.shape[-1] < ACTION_DIM:
        raise ValueError("Masked observation must end with four mask bits")
    return arr[..., -ACTION_DIM:]


def mask_from_obs_torch(obs):
    """Torch version: never detach so masked policy gradients remain correct."""
    if obs.shape[-1] < ACTION_DIM:
        raise ValueError("Masked observation must end with four mask bits")
    return obs[..., -ACTION_DIM:]
