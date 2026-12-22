# Author: Rajib Dash
"""Supervised classifiers. Each maps (packet sequence, flow statistics) to class logits."""

from __future__ import annotations

import torch
from torch import nn

from ..data.synthetic import CLASSES
from ..features.extraction import FLOW_FEATURES, PACKET_CHANNELS, SEQ_LEN

C, F, K = len(PACKET_CHANNELS), len(FLOW_FEATURES), len(CLASSES)
PRESENT = PACKET_CHANNELS.index("present")


class FlowClassifier(nn.Module):
    """Shared shell: a sequence encoder plus normalised flow statistics."""

    def __init__(self, encoder: nn.Module | None, width: int):
        super().__init__()
        self.encoder = encoder
        # Set from training data with fit_scaler and saved with the weights.
        self.register_buffer("mean", torch.zeros(F))
        self.register_buffer("std", torch.ones(F))
        self.stats = nn.Sequential(nn.Linear(F, 48), nn.ReLU(), nn.LayerNorm(48))
        self.head = nn.Sequential(nn.Linear(48 + width, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, K))

    def fit_scaler(self, stats: torch.Tensor) -> None:
        self.mean.copy_(stats.mean(0))
        self.std.copy_(stats.std(0).clamp_min(1e-3))

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        h = self.stats(((stats - self.mean) / self.std).clamp(-8, 8))
        if self.encoder is not None:
            h = torch.cat([h, self.encoder(seq)], 1)
        return self.head(h)


class CNNEncoder(nn.Module):
    """Local patterns across neighbouring packets."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(C, 48, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(48, width, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(1))

    def forward(self, seq):
        return self.net(seq.transpose(1, 2)).squeeze(-1)


def _last_step(out: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
    last = (seq[..., PRESENT].sum(1).long() - 1).clamp_min(0)
    return out[torch.arange(len(out), device=out.device), last]


class LSTMEncoder(nn.Module):
    """Timing and order: reads the state at the last real packet."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(C, width, batch_first=True)

    def forward(self, seq):
        return _last_step(self.lstm(seq)[0], seq)


class CNNLSTMEncoder(nn.Module):
    """Convolution for local shape, then an LSTM over the result."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(C, 48, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(48, width, batch_first=True)

    def forward(self, seq):
        return _last_step(self.lstm(self.conv(seq.transpose(1, 2)).transpose(1, 2))[0], seq)


class TransformerEncoder(nn.Module):
    """Self-attention over the packets; padding is masked out."""

    def __init__(self, width: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(C, width)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, width) * .02)
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout=.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, seq):
        present = seq[..., PRESENT] > 0
        h = self.encoder(self.embed(seq) + self.pos, src_key_padding_mask=~present)
        w = present.unsqueeze(-1).float()
        return (h * w).sum(1) / w.sum(1).clamp_min(1)


NETWORKS = {
    "dnn": lambda: FlowClassifier(None, 0),
    "cnn": lambda: FlowClassifier(CNNEncoder(), 64),
    "lstm": lambda: FlowClassifier(LSTMEncoder(), 64),
    "cnn_lstm": lambda: FlowClassifier(CNNLSTMEncoder(), 64),
    "transformer": lambda: FlowClassifier(TransformerEncoder(), 64),
}


def build_network(name: str) -> FlowClassifier:
    if name not in NETWORKS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(NETWORKS)}")
    return NETWORKS[name]()
