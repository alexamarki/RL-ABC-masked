"""SB3 algorithm subclasses that select mask-aware policies and replay buffers.

SAC's temperature adaptation must use the number of *currently active*
action dimensions, not the fixed maximum of four.  We therefore override
only its training-update routine while preserving SB3's replay, target critics,
logging, checkpointing, and optimization conventions (SB3 v2.7.1).
"""

from __future__ import annotations

import numpy as np
import torch as th
from torch.nn import functional as F

from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update

from .masking_common import mask_from_obs_numpy, mask_from_obs_torch
from .masked_policies import MaskedDDPGPolicy, MaskedPPOPolicy, MaskedSACPolicy


class MaskedReplayBuffer(ReplayBuffer):
    """Store already-masked normalized actions in the experience buffer.

    In particular this removes DDPG's externally added exploration noise on
    inactive channels.  The mask is stored in observation vectors as well,
    making historical and next-state masks available for learning.
    """

    def add(self, obs, next_obs, action, reward, done, infos):
        actions = np.asarray(action).copy()
        actions *= mask_from_obs_numpy(np.asarray(obs))
        return super().add(obs, next_obs, actions, reward, done, infos)


class MaskedDDPG(DDPG):
    """Stable-Baselines3 DDPG with dynamic magnet masks."""

    def __init__(self, policy=MaskedDDPGPolicy, env=None, **kwargs):
        if policy not in ("MlpPolicy", MaskedDDPGPolicy):
            raise ValueError("MaskedDDPG requires MaskedDDPGPolicy")
        kwargs.setdefault("replay_buffer_class", MaskedReplayBuffer)
        if kwargs["replay_buffer_class"] is not MaskedReplayBuffer:
            raise ValueError("MaskedDDPG requires MaskedReplayBuffer")
        super().__init__(MaskedDDPGPolicy, env, **kwargs)


class MaskedPPO(PPO):
    """Stable-Baselines3 PPO with masked Gaussian policy and entropy."""

    def __init__(self, policy=MaskedPPOPolicy, env=None, **kwargs):
        if policy not in ("MlpPolicy", MaskedPPOPolicy):
            raise ValueError("MaskedPPO requires MaskedPPOPolicy")
        if kwargs.get("use_sde", False):
            raise ValueError("MaskedPPO does not support gSDE")
        super().__init__(MaskedPPOPolicy, env, **kwargs)


class MaskedSAC(SAC):
    """Stable-Baselines3 SAC with masked Gaussian and adaptive active entropy."""

    def __init__(self, policy=MaskedSACPolicy, env=None, **kwargs):
        if policy not in ("MlpPolicy", MaskedSACPolicy):
            raise ValueError("MaskedSAC requires MaskedSACPolicy")
        if kwargs.get("use_sde", False):
            raise ValueError("MaskedSAC does not support gSDE")
        kwargs.setdefault("replay_buffer_class", MaskedReplayBuffer)
        if kwargs["replay_buffer_class"] is not MaskedReplayBuffer:
            raise ValueError("MaskedSAC requires MaskedReplayBuffer")
        # Dynamic target entropy (-number of active dimensions) is used only
        # with SB3's auto temperature. Explicit target_entropy remains valid.
        self.dynamic_target_entropy = kwargs.get("target_entropy", "auto") == "auto"
        super().__init__(MaskedSACPolicy, env, **kwargs)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """SAC update adapted from SB3 2.7.1 to use an active-dimension target.

        All other actor/critic losses and Polyak updates match upstream SAC.
        Action and next-action masks are read from replayed observations.
        """
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers.append(self.ent_coef_optimizer)
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs, actor_losses, critic_losses = [], [], [], []
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                if self.dynamic_target_entropy:
                    # One active continuous dimension means target entropy -1,
                    # three active dimensions means -3, etc. This is per *sample*.
                    target = -mask_from_obs_torch(replay_data.observations).sum(dim=-1, keepdim=True)
                else:
                    target = float(self.target_entropy)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + target).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q, _ = th.min(next_q, dim=1, keepdim=True)
                next_q = next_q - ent_coef * next_log_prob.reshape(-1, 1)
                target_q = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q

            current_q = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_q_pi, _ = th.min(q_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_q_pi).mean()
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))


class MaskedTD3(TD3):
    """Also preserve dynamic masks in the existing SB3 TD3 entry point."""

    def __init__(self, policy=MaskedDDPGPolicy, env=None, **kwargs):
        if policy not in ("MlpPolicy", MaskedDDPGPolicy):
            raise ValueError("MaskedTD3 requires MaskedDDPGPolicy")
        kwargs.setdefault("replay_buffer_class", MaskedReplayBuffer)
        if kwargs["replay_buffer_class"] is not MaskedReplayBuffer:
            raise ValueError("MaskedTD3 requires MaskedReplayBuffer")
        super().__init__(MaskedDDPGPolicy, env, **kwargs)
