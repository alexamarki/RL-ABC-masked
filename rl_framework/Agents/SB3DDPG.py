"""Masked SB3 DDPG and TD3 trainers, separate from the original custom DDPG.

The existing DDPG.py remains unchanged and usable via the original train.py.
"""

from .masked_sb3 import MaskedDDPG, MaskedTD3


class DDPGAgentSB3(MaskedDDPG):
    """DDPG actor, critic, exploration and replay actions obey dynamic masks."""


class TD3AgentSB3(MaskedTD3):
    """Keep the existing optional TD3 algorithm masked as well."""
