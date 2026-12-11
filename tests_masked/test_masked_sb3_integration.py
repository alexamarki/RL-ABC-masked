"""Validate Gaussian, critic, replay, and environment masks without Elegant.

Run with pytest after installing SB3 2.7.1. A tiny fake beamline makes these
checks fast and independent of the physical simulator.
"""

import numpy as np
import pytest
pytest.importorskip('stable_baselines3')
import gymnasium as gym
import torch as th
from gymnasium import spaces

from rl_framework.MaskedEnv import MaskedBeamlineEnv
from rl_framework.Agents.masked_policies import (
    MaskedDiagGaussianDistribution, MaskedSquashedDiagGaussianDistribution
)
from rl_framework.Agents.SAC import SACAgent
from rl_framework.Agents.PPO import PPOAgent
from rl_framework.Agents.SB3DDPG import DDPGAgentSB3


class FakeBeamline(gym.Env):
    def __init__(self):
        self.action_space = spaces.Box(np.array([-20,-.005,-.005,-.005],dtype=np.float32),
                                       np.array([20,.005,.005,.005],dtype=np.float32))
        self.observation_space = spaces.Box(-10,10,(3,),dtype=np.float32)
        self.iteration=0
        self.done=False
        self.eval_mode=False

    def _check_number_of_variables_to_be_set_at_this_iteration(self):
        return (3,1) if self.iteration==0 else (1,0)

    def _get_returned_action_mask(self,count,offset=0):
        index=self.iteration+offset
        return np.array([1,1,1,0] if index==0 else [0,0,0,1] if index==1 else [0,0,0,0])

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.iteration=0
        self.done=False
        return np.zeros(3,dtype=np.float32),{}

    def step(self,action):
        mask=self._get_returned_action_mask(None)
        assert np.all(np.asarray(action)[mask==0]==0)
        self.iteration+=1
        self.done=self.iteration>=2
        return np.ones(3,dtype=np.float32),1.,self.done,False,{
            'number_of_particles':100,'initial_number_of_particles':1000,
            'output_file':'final_WP' if self.done else 'WQ', 'reward':.1,
            'done':self.done,
        }


def test_masked_gaussian_zero_inactive_gradients():
    mask=th.tensor([[1.,0.,1.,0.]])
    for cls in (MaskedDiagGaussianDistribution,MaskedSquashedDiagGaussianDistribution):
        dist=cls(4)
        dist.mask=mask
        mean=th.zeros((1,4),requires_grad=True)
        if cls is MaskedDiagGaussianDistribution:
            dist.proba_distribution(mean,th.zeros(4))
            action=dist.sample()
            logprob=dist.log_prob(action)
        else:
            action,logprob=dist.log_prob_from_params(mean,th.zeros((1,4)))
        assert th.all(action[:,[1,3]]==0)
        logprob.sum().backward()
        assert th.all(mean.grad[:,[1,3]]==0)


@pytest.mark.parametrize('algo,extra',[
    (DDPGAgentSB3,{'learning_starts':2,'batch_size':8,'buffer_size':100}),
    (PPOAgent,{'n_steps':16,'batch_size':8,'n_epochs':1}),
    (SACAgent,{'learning_starts':2,'batch_size':8,'buffer_size':100}),
])
def test_train_save_reload(algo,extra,tmp_path):
    env=MaskedBeamlineEnv(FakeBeamline())
    model=algo(policy='MlpPolicy',env=env,seed=42,device='cpu',verbose=0,
               policy_kwargs={'net_arch':[16,16]},**extra)
    model.learn(total_timesteps=64)
    save=tmp_path/'model.zip'
    model.save(save)
    again=algo.load(save,env=env,device='cpu')
    obs,_=env.reset()
    action,_=again.predict(obs,deterministic=True)
    assert np.all(action[obs[-4:]==0]==0)
    env.close()
