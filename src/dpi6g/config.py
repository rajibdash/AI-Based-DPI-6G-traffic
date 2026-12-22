# Author: Rajib Dash
"""Configuration dataclasses, loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    n_flows: int = 12000
    hard_fraction: float = 0.12
    holdout_class: str = "c2_beacon"


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 2e-3
    target_fpr: float = 0.02


@dataclass
class FederatedConfig:
    clients: int = 5
    rounds: int = 8
    local_epochs: int = 1
    alpha: float = 0.5


@dataclass
class Config:
    seed: int = 7
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)


def load_config(path: str | Path | None = None) -> Config:
    """Read a YAML config. Unknown keys raise, so typos do not pass silently."""
    raw = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    return Config(
        seed=raw.pop("seed", 7),
        data=DataConfig(**raw.pop("data", {})),
        train=TrainConfig(**raw.pop("train", {})),
        federated=FederatedConfig(**raw.pop("federated", {})),
        **raw,
    )
