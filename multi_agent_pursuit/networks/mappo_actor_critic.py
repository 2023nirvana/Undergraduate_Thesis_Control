"""
MAPPO Actor + Centralized Critic
================================

- Actor: 每个 agent 共享同一份参数 (parameter sharing)。
  输入: 单 agent 的 ego-centric obs (obs_dim)。
  输出: 2D 子目标位移的 squashed Gaussian (tanh)。

- Critic: 集中式 V(s)，输入是全局 state (state_dim)，输出标量。

参考: Yu et al., "The Surprising Effectiveness of PPO in Cooperative
Multi-Agent Games" (MAPPO).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _mlp(sizes, activation=nn.ReLU, last_activation=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
        elif last_activation is not None:
            layers.append(last_activation())
    return nn.Sequential(*layers)


class MAPPOActor(nn.Module):
    """共享参数的 actor。前向输入 (B, obs_dim)。"""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int = 2, hidden=(256, 128)):
        super().__init__()
        self.body = _mlp([obs_dim, *hidden], activation=nn.Tanh)
        self.mu_head = nn.Linear(hidden[-1], act_dim)
        # state-independent log_std (PPO 通用做法)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def _dist(self, obs: torch.Tensor):
        h = self.body(obs)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp().expand_as(mu)
        return torch.distributions.Normal(mu, std), mu

    def forward(self, obs: torch.Tensor):
        return self._dist(obs)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """返回 action ∈ [-1, 1] (tanh squashed) 与 logp(原 Gaussian)."""
        dist, mu = self._dist(obs)
        if deterministic:
            raw = mu
        else:
            raw = dist.rsample()
        logp = dist.log_prob(raw).sum(dim=-1)
        # tanh squash + log-prob 修正
        action = torch.tanh(raw)
        logp = logp - torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        return action, logp, raw

    def evaluate(self, obs: torch.Tensor, raw_action: torch.Tensor):
        """对已采样的 raw_action 评估 log prob 与 entropy."""
        dist, _ = self._dist(obs)
        logp = dist.log_prob(raw_action).sum(dim=-1)
        action = torch.tanh(raw_action)
        logp = logp - torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return logp, entropy


class CentralCritic(nn.Module):
    """集中式 V(s_global)."""

    def __init__(self, state_dim: int, hidden=(256, 128)):
        super().__init__()
        self.net = _mlp([state_dim, *hidden, 1], activation=nn.Tanh)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
