# Author: Rajib Dash
"""Reinforcement-learning policy that picks an action for each flow.

One flow is one decision and does not change the next, so this is a contextual
bandit: a Q-network with no bootstrapped future value. The state is the flow's
statistics plus the current link load. Missing an attack costs more when the
link is loaded, so the policy can be stricter under congestion.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..features.extraction import FLOW_FEATURES, Dataset

ACTIONS = ("allow", "rate_limit", "drop")


def reward(malicious: torch.Tensor, action: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
    """Benign: allow +1, rate-limit -1, drop -3. Malicious: allow -1..-3, +0.5, +1."""
    benign_r = torch.tensor([1., -1., -3.])[action]
    attack_r = torch.where(action == 0, -(1 + 2 * load), torch.tensor([0., .5, 1.])[action])
    return torch.where(malicious, attack_r, benign_r)


class RLPolicy:
    def __init__(self, epochs: int = 20, lr: float = 2e-3, batch_size: int = 256, seed: int = 0):
        self.epochs, self.lr, self.batch_size, self.seed = epochs, lr, batch_size, seed

    def fit(self, data: Dataset) -> "RLPolicy":
        torch.manual_seed(self.seed)
        x, bad = torch.from_numpy(data.stats), torch.from_numpy(data.malicious)
        self.mean, self.std = x.mean(0), x.std(0).clamp_min(1e-3)
        self.q = nn.Sequential(nn.Linear(len(FLOW_FEATURES) + 1, 96), nn.ReLU(),
                               nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))
        opt = torch.optim.Adam(self.q.parameters(), self.lr)
        for epoch in range(self.epochs):
            epsilon = max(.05, 1 - epoch / (self.epochs * .6))
            for idx in torch.randperm(len(x)).split(self.batch_size):
                load = torch.rand(len(idx))
                q = self.q(self._state(x[idx], load))
                explore = torch.rand(len(idx)) < epsilon
                action = torch.where(explore, torch.randint(len(ACTIONS), (len(idx),)), q.argmax(1))
                # Only the reward of the chosen action is observed.
                target = reward(bad[idx], action, load)
                loss = nn.functional.smooth_l1_loss(q.gather(1, action[:, None])[:, 0], target)
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    def _state(self, x: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        return torch.cat([((x - self.mean) / self.std).clamp(-8, 8), load[:, None]], 1)

    @torch.no_grad()
    def q_values(self, data: Dataset, load: float = .5) -> np.ndarray:
        x = torch.from_numpy(data.stats)
        return self.q(self._state(x, torch.full((len(x),), float(load)))).numpy()

    def act(self, data: Dataset, load: float = .5) -> list[str]:
        return [ACTIONS[i] for i in self.q_values(data, load).argmax(1)]

    def score(self, data: Dataset) -> np.ndarray:
        """Advantage of intervening over allowing, so it can be thresholded like the others."""
        q = self.q_values(data)
        return q[:, 1:].max(1) - q[:, 0]
