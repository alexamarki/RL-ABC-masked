"""Masked continuous-action policies for SB3 2.7.1.

All policies share a *state-dependent* four-bit mask contained in the trailing
observation values.  Masking only env.step() is insufficient: inactive channels
must also be excluded from policy loss terms, entropy, and critic Q inputs.

The existing custom DDPG implementation is preserved.
"""

from __future__ import annotations

import torch as th

from stable_baselines3.common.distributions import (
    DiagGaussianDistribution,
    SquashedDiagGaussianDistribution,
    TanhBijector,
)
from stable_baselines3.common.policies import ActorCriticPolicy, ContinuousCritic
from stable_baselines3.sac.policies import Actor as SACActor
from stable_baselines3.sac.policies import SACPolicy
from stable_baselines3.td3.policies import Actor as TD3Actor
from stable_baselines3.td3.policies import TD3Policy

from .masking_common import ACTION_DIM, mask_from_obs_torch


class MaskedContinuousCritic(ContinuousCritic):
    """Ignore invalid action components when calculating Q(s,a).

    Masking happens inside the critic so it also applies to replayed actions,
    target Q computations, and actor gradients.  The mask comes from the stored
    observation, not from an external mutable global state.
    """

    def forward(self, obs: th.Tensor, actions: th.Tensor):
        mask = mask_from_obs_torch(obs)
        return super().forward(obs, actions * mask)


class MaskedTD3Actor(TD3Actor):
    """Deterministic actor with exactly zero actions on unavailable channels."""

    def forward(self, obs: th.Tensor) -> th.Tensor:
        return super().forward(obs) * mask_from_obs_torch(obs)


class MaskedDDPGPolicy(TD3Policy):
    """SB3 DDPG policy backed by a masked TD3 actor and masked critic.

    DDPG in SB3 internally reuses TD3Policy and TD3's update code.  Its
    single-critic configuration is selected by the DDPG algorithm itself.
    """

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return MaskedTD3Actor(**kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return MaskedContinuousCritic(**kwargs).to(self.device)


class MaskedDiagGaussianDistribution(DiagGaussianDistribution):
    """PPO Normal distribution with per-action log-probability and entropy masks."""

    def __init__(self, action_dim: int):
        super().__init__(action_dim)
        self.mask = None

    def _get_mask(self, data: th.Tensor) -> th.Tensor:
        if self.mask is None:
            raise RuntimeError("Set the per-observation mask before computing a PPO distribution")
        return self.mask.to(dtype=data.dtype, device=data.device)

    def sample(self) -> th.Tensor:
        actions = super().sample()
        return actions * self._get_mask(actions)

    def mode(self) -> th.Tensor:
        actions = super().mode()
        return actions * self._get_mask(actions)

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        # An inactive dimension has neither log-probability nor a gradient.
        individual_log_probs = self.distribution.log_prob(actions)
        return (individual_log_probs * self._get_mask(individual_log_probs)).sum(dim=-1)

    def entropy(self) -> th.Tensor:
        individual_entropies = self.distribution.entropy()
        return (individual_entropies * self._get_mask(individual_entropies)).sum(dim=-1)


class MaskedPPOPolicy(ActorCriticPolicy):
    """PPO actor-critic whose Gaussian probability density is mask-aware.

    We use PPO's native Gaussian and rollout buffer.  By attaching the mask to
    observations, the *same* active dimensions are used at collection time and
    when evaluate_actions() later recomputes the policy ratio from minibatches.
    """

    def __init__(self, *args, **kwargs):
        if kwargs.get("use_sde", False):
            raise ValueError("MaskedPPOPolicy does not support gSDE")
        super().__init__(*args, **kwargs)
        if self.action_space.shape != (ACTION_DIM,):
            raise ValueError("Masked PPO requires a four-channel Box action space")
        # The original network's action_net and log_std parameters are retained.
        self.action_dist = MaskedDiagGaussianDistribution(ACTION_DIM)

    def _set_mask(self, obs: th.Tensor):
        self.action_dist.mask = mask_from_obs_torch(obs)

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        self._set_mask(obs)
        return super().forward(obs, deterministic=deterministic)

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        self._set_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs: th.Tensor):
        self._set_mask(obs)
        return super().get_distribution(obs)


class MaskedSquashedDiagGaussianDistribution(SquashedDiagGaussianDistribution):
    """SAC tanh-squashed Gaussian with entropy only on available dimensions.

    The standard SAC squashing correction is applied per dimension *before*
    summation, so masked components contribute neither entropy nor gradients.
    """

    def __init__(self, action_dim: int, epsilon: float = 1e-6):
        super().__init__(action_dim, epsilon=epsilon)
        self.mask = None

    def _get_mask(self, x: th.Tensor) -> th.Tensor:
        if self.mask is None:
            raise RuntimeError("Set SAC action mask before sampling/log_prob")
        return self.mask.to(device=x.device, dtype=x.dtype)

    def sample(self):
        unmasked = super().sample()  # Saves raw Gaussian sample for log_prob_from_params
        return unmasked * self._get_mask(unmasked)

    def mode(self):
        unmasked = super().mode()
        return unmasked * self._get_mask(unmasked)

    def log_prob(self, actions: th.Tensor, gaussian_actions=None) -> th.Tensor:
        # SAC passes its pre-tanh sample here.  If provided only squashed
        # actions, use the numerically safe inverse, just as upstream does.
        if gaussian_actions is None:
            gaussian_actions = TanhBijector.inverse(actions)
        gaussian_per_dim = self.distribution.log_prob(gaussian_actions)
        correction_per_dim = th.log(1 - actions.square() + self.epsilon)
        per_dim = gaussian_per_dim - correction_per_dim
        return (per_dim * self._get_mask(per_dim)).sum(dim=-1)


class MaskedSACActor(SACActor):
    """SAC actor with state-dependent masked squashed-Gaussian actions."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("use_sde", False):
            raise ValueError("Masked SAC does not support gSDE")
        super().__init__(*args, **kwargs)
        self.action_dist = MaskedSquashedDiagGaussianDistribution(ACTION_DIM)

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        self.action_dist.mask = mask_from_obs_torch(obs)
        return super().forward(obs, deterministic=deterministic)

    def action_log_prob(self, obs: th.Tensor):
        self.action_dist.mask = mask_from_obs_torch(obs)
        return super().action_log_prob(obs)


class MaskedSACPolicy(SACPolicy):
    """SAC policy with masked actor, Q critic, and target critic."""

    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return MaskedSACActor(**kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return MaskedContinuousCritic(**kwargs).to(self.device)
