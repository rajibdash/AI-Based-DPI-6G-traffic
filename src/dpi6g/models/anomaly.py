# Author: Rajib Dash
"""Unsupervised detectors for unseen attacks, trained on benign flows only.

``autoencoder`` scores a flow by its reconstruction error. ``gan`` adds a
discriminator, and also scores how far the reconstruction lands from the
original in the discriminator's feature space.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..features.extraction import FLOW_FEATURES, Dataset

F = len(FLOW_FEATURES)


class AnomalyDetector:
    def __init__(self, kind: str = "autoencoder", epochs: int = 30, lr: float = 2e-3,
                 batch_size: int = 256, seed: int = 0):
        if kind not in ("autoencoder", "gan"):
            raise ValueError("kind must be 'autoencoder' or 'gan'")
        self.kind, self.epochs, self.lr, self.batch_size, self.seed = kind, epochs, lr, batch_size, seed

    def fit(self, data: Dataset) -> "AnomalyDetector":
        torch.manual_seed(self.seed)
        x = torch.from_numpy(data.stats[~data.malicious])
        self.mean, self.std = x.mean(0), x.std(0).clamp_min(1e-3)
        self.ae = nn.Sequential(nn.Linear(F, 32), nn.ReLU(), nn.Linear(32, 6), nn.ReLU(),
                                nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, F))
        self.feat = nn.Sequential(nn.Linear(F, 32), nn.LeakyReLU(.2), nn.Linear(32, 16), nn.LeakyReLU(.2))
        self.disc = nn.Linear(16, 1)
        opt = torch.optim.Adam(self.ae.parameters(), self.lr)
        opt_d = torch.optim.Adam([*self.feat.parameters(), *self.disc.parameters()], self.lr / 4)
        bce = nn.BCEWithLogitsLoss()
        x = self._scale(x)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(x)).split(self.batch_size):
                real = x[idx]
                fake = self.ae(real)
                loss = ((fake - real) ** 2).mean()
                if self.kind == "gan":
                    d_real, d_fake = self.disc(self.feat(real)), self.disc(self.feat(fake.detach()))
                    d_loss = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))
                    opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                    loss = loss + ((self.feat(fake) - self.feat(real).detach()) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    def _scale(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-8, 8)

    @torch.no_grad()
    def score(self, data: Dataset) -> np.ndarray:
        """Higher = less like the benign training traffic."""
        x = self._scale(torch.from_numpy(data.stats))
        rec = self.ae(x)
        score = ((rec - x) ** 2).mean(1)
        if self.kind == "gan":
            score = score + ((self.feat(rec) - self.feat(x)) ** 2).mean(1)
        return score.numpy()
