"""Masked continuous-action PPO trainer using Stable-Baselines3 2.7.1.

Continuous magnet actions require a Gaussian distribution with per-channel
masking; SB3-Contrib's MaskablePPO is for discrete action spaces.
"""

from .masked_sb3 import MaskedPPO


class PPOAgent(MaskedPPO):
    """PPO with masked actions, log-probabilities, and policy entropy."""
