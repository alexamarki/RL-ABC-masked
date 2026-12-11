"""Masked Soft Actor-Critic trainer using Stable-Baselines3 2.7.1.

This class lives beside the original custom DDPG.py but deliberately reuses
SB3's replay buffer, optimizers and network lifecycle. Dynamic action masks
are applied to actor outputs, Gaussian log-probabilities and Q-function inputs.
"""

from .masked_sb3 import MaskedSAC


class SACAgent(MaskedSAC):
    """SAC with magnet-specific masks and active-channel entropy target."""
